"""Apply the frozen 20-step FID up projections to the same SVD basis with GPTQ residual codes."""
from collections import Counter
from contextlib import nullcontext
import fcntl
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from safetensors.torch import load_file
import torch

from native_up_adapter import hash_dict, load_layer, native_layer_hash, sha_file
from search_gains import record


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/pixart/gptq_transfer400_v1"
STATES = ROOT / "artifacts/calibration/pixart"
BUNDLE = ROOT / "adapters/pixart-full-fid"
SVD, FULL = STATES / "svd_iter_r32", STATES / "fid_kv_full"
GPTQ, TRANSFER = STATES / "svd_iter_r32+gptq", STATES / "gptq_fid_kv_full"
SCOPE = ("down", "up", "smooth", "scales", "global_scale")


def read(path):
    return json.loads(path.read_text())


def encoded_difference(left, right):
    if left.dtype != torch.uint8 or right.dtype != torch.uint8 or left.shape != right.shape:
        raise ValueError("Expected equally shaped packed E2M1 code pairs")
    diff = torch.bitwise_xor(left, right)
    return dict(codes=2 * diff.numel(), changed_codes=int((diff & 15).count_nonzero() + (diff >> 4).count_nonzero()),
                packed_bytes=diff.numel(), changed_bytes=int(diff.count_nonzero()))


def source_state(path, expected, names):
    files = sorted(path.glob("*.pt"))
    if {f.stem for f in files} != names:
        raise ValueError(f"Unexpected layer set in {path}")
    signature = hash_dict({f.name: sha_file(f) for f in files})
    if expected is not None and signature != expected:
        raise ValueError(f"Different calibration archive in {path}")
    return dict(path=str(path.relative_to(ROOT)), state_fingerprint=signature)


@torch.inference_mode()
def export():
    spec = read(BUNDLE / "manifest.json")
    frozen = read(FULL / "export.json")
    searched = ROOT / frozen["selection_path"]
    gptq_config = ROOT / "results/pixart/search1024/svd_iter_r32+gptq/config.json"
    payload = BUNDLE / "up.safetensors"
    if sha_file(payload) != spec["adapter_sha256"] or sha_file(searched) != frozen["selection_sha256"]:
        raise ValueError("Changed FID adapter or FID100 step selection")
    weights = load_file(str(payload), device="cpu")
    names = {p.stem for p in SVD.glob("*.pt")}
    kv = {name for name in names if name.endswith((".attn2.to_k", ".attn2.to_v"))}
    if set(weights) != kv or len(kv) != 56 or len(names) != 280:
        raise ValueError("Expected 56 text K/V up projections in the 280-layer PixArt state")
    states = dict(svd=source_state(SVD, spec["baseline"]["state_fingerprint"], names),
                  full=source_state(FULL, spec["result"]["state_fingerprint"], names),
                  gptq=source_state(GPTQ, read(gptq_config)["state_fingerprint"], names))
    groups = {family: Counter() for family in ("text_k", "text_v", "other")}
    total = {}
    fresh = not TRANSFER.exists()
    with TemporaryDirectory(dir=STATES) if fresh else nullcontext(None) as tmp:
        destination = Path(tmp) / "checkpoint" if fresh else TRANSFER
        if fresh:
            destination.mkdir()
        for name in sorted(names):
            filename = name + ".pt"
            svd, gptq = (load_layer(folder / filename) for folder in (SVD, GPTQ))
            if (svd["permutation"] is not None or gptq["permutation"] is not None
                    or svd["residual_storage"] != gptq["residual_storage"] or not gptq["gptq"]
                    or any(svd[key].dtype != gptq[key].dtype or svd[key].shape != gptq[key].shape
                           or not torch.equal(svd[key].reshape(-1).view(torch.uint8), gptq[key].reshape(-1).view(torch.uint8))
                           for key in SCOPE)):
                raise ValueError(f"Incompatible GPTQ rank basis, smoothing or scale at {name}")
            group = ("text_k" if name.endswith("to_k") else "text_v") if name in kv else "other"
            differences = encoded_difference(svd["residual_nibbles"], gptq["residual_nibbles"])
            total[name] = differences
            groups[group].update(differences)
            target = destination / filename
            if name in kv:
                up = weights[name]
                if (up.dtype != torch.bfloat16 or up.shape != svd["up"].shape
                        or not torch.equal(up, load_layer(FULL / filename)["up"])
                        or torch.equal(up, svd["up"].bfloat16())):
                    raise ValueError(f"Different or inactive frozen FID update at {name}")
                gptq["up"] = up
                if fresh:
                    torch.save(gptq, target)
                if native_layer_hash(load_layer(target)) != native_layer_hash(gptq):
                    raise ValueError(f"Deployed parameters differ at {name}")
            else:
                if fresh:
                    shutil.copyfile(GPTQ / filename, target)
                if sha_file(target) != sha_file(GPTQ / filename):
                    raise ValueError(f"Non-K/V GPTQ layer changed at {name}")
        if fresh:
            destination.rename(TRANSFER)
    states["gptq_full"] = source_state(TRANSFER, None, names)
    result = dict(states=states, layers=len(names), transferred_layers=sorted(kv), rank=32,
                  matching_SVD_and_GPTQ_fields=list(SCOPE), residual_codes_by_family=groups,
                  residual_codes_by_layer=total, adapter_sha256=sha_file(payload), fit_gains=frozen["gains"],
                  source_selection_sha256=sha_file(searched), gptq_config_sha256=sha_file(gptq_config),
                  source_sha256=sha_file(Path(__file__)),
                  method="Transfer all 56 frozen text K/V up factors into the pre-existing GPTQ residual "
                         "checkpoint. The earlier FID fit and FID100 line search used the original SVD residual. "
                         "This transfer introduces no additional parameter fitting or FID queries.")
    record(OUT / "weights.json", result, immutable=True)
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".weights.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        export()
