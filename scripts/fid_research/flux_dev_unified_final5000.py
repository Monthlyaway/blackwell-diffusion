"""Publish the predeclared official dev baseline on the common final5000 panel."""
import argparse
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import flux_dev_final5000 as old
import flux_dev_pooled_final5000 as pooled
from pixart_poll_winner import store_result

OUT = old.SEARCH.parent / "unified_native_final5000_v1"
COMMON = old.ROOT / "results/fid_protocol/unified_native_final5000/protocol.json"
PLAN = "b179f1c6282c430397318ffa5f65333f42a19b3de7db7587bf1aed5d3a0ddcce"
read, digest = old.read, old.digest


def source(path):
    return dict(path=str(path.relative_to(old.ROOT)), sha256=digest(path))


def array_hash(matrix):
    if matrix.dtype != np.float32 or matrix.ndim != 2 or matrix.shape[1] != 2048 or not np.isfinite(matrix).all():
        raise ValueError("Incomplete native final Inception feature matrix")
    return hashlib.sha256(np.ascontiguousarray(matrix).tobytes()).hexdigest()


def frozen(path, content, *, immutable=False):
    if not path.is_file() or read(path) != content:
        raise ValueError(f"Missing or changed frozen upstream receipt at {path}")


def register():
    p = read(COMMON)
    if digest(COMMON) != PLAN or p["required"]["flux_dev"] != ["official Nunchaku NVFP4"]:
        raise ValueError("Changed common terminal baseline policy")
    for key in ("final_manifest", "corpus", "flux_dev", "dev_pooled"):
        entry = p["files"][key]
        if digest(old.ROOT/entry["path"]) != entry["sha256"]:
            raise ValueError("Changed terminal protocol input: "+key)
    design = read(old.SEARCH/"design.json")
    if (design["model"] != "dev" or design["steps"] != 50 or design["guidance"] != 3.5
            or design["resolution"] != 1024 or design["text_length"] != 512 or design["batch_size"] != 1
            or design["controls"] != ["official"] or design["source"] != old.source_metadata("dev", None)
            or any(digest(old.ROOT/p) != h for p,h in design["source_sha256"].items())):
        raise ValueError("Changed native FLUX.1-dev source")
    files = [Path(__file__).resolve(), Path(old.__file__), Path(pooled.__file__),
             Path(old.__file__).with_name("search_flux_gains.py"), old.ROOT/"scripts/single_image_io.py",
             old.ROOT/"scripts/search_fid_features.py"]
    path = OUT/"implementation.json"
    content = dict(protocol=PLAN, source_design=source(old.SEARCH/"design.json"),
                   files={str(p.relative_to(old.ROOT)):digest(p) for p in files},
                   controls={"official":list(old.BASE)}, native_source=design["source"]["official"])
    if path.exists():
        frozen(path, content)
    else:
        old.save(path,content,immutable=True)
    return digest(path)


def upstream_state(root, decision):
    end = read(root/"completion.json")
    if (decision != read(root/"selection.json") or decision["protocol_sha256"] != digest(root/"protocol.json")
            or end["selection_sha256"] != digest(root/"selection.json") or end["protocol_sha256"] != decision["protocol_sha256"]):
        raise ValueError("Final receipt and verified development gate disagree")
    if decision["advance"]:
        if (end["status"]!="measured" or end["n"]!=5000
                or (root == pooled.OUT and end["new_images"] != 2*end["n"])
                or end["confirmation_sha256"] != digest(root/"confirmation.json")
                or end["latency_sha256"] != digest(root/"latency.json")):
            raise ValueError("Incomplete promoted final study")
        return "measured"
    status = decision["status"] if root == pooled.OUT else "not_advanced"
    if (end["status"] != status or status not in ("not_advanced","inherited") or end["n"] != 0
            or end.get("new_images",0) != 0 or any((root/p).exists() for p in
            ("design.json","confirmation.json","latency.json","official","timings","final5000"))):
        raise ValueError("A closed dev final gate contains measured or partial final artifacts")
    return "closed"


def route(gates):
    if set(gates) != {old.OUT, pooled.OUT} or any(s not in ("closed","measured") for s in gates.values()):
        raise ValueError("Require both authenticated terminal gates")
    for root in (pooled.OUT,old.OUT):
        if gates[root] == "measured":
            return root
    return None


def gates():
    for p in (old.OUT, pooled.OUT):
        for name in ("protocol.json","selection.json","completion.json"):
            if not (p/name).is_file():
                raise FileNotFoundError(f"Awaiting registered terminal gate {p/name}")
    study, rows, search, confirm = old.prepare()
    with patch.object(old,"save",frozen):
        orig = old.freeze(study, search, confirm)
    pooled.register()
    decisions = {old.OUT:orig, pooled.OUT:pooled.read_decision()}
    selected = route({p:upstream_state(p,d) for p,d in decisions.items()})
    proofs = {p.name:{k:source(p/(k+".json")) for k in ("protocol","selection","completion")} for p in decisions}
    return study, rows, search, selected, decisions.get(selected), proofs


def check_runtime(study):
    old.exclusive()
    device = dict(gpu=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
                  torch_cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
    if (device != read(old.SEARCH/"device.json") or device["capability"] != [12,0] or "5090" not in device["gpu"]
            or any(version(p)!=v for p,v in study["package_versions"].items())
            or any(os.environ.get(k)!=v for k,v in study["feature_policy"]["blas_thread_environment"].items())
            or study["generator_tf32"] != dict(matmul=torch.backends.cuda.matmul.allow_tf32,cudnn=torch.backends.cudnn.allow_tf32)
            or any(digest(old.flux_dev.BASE/p) != h for p,h in study["base_component_hashes"].items())
            or digest(old.DEFAULT_ASSETS/"inception-2015-12-05.pt") != study["feature_policy"]["extractor_sha256"]):
        raise ValueError("Native hardware, base components, numerical settings or scorer changed")
    torch.set_num_threads(4)
    return device


def own_design(study, rows, search, inputs):
    spec = dict(source=study["source"],steps=50,resolution=1024,guidance=3.5,text_length=512,
                feature_policy=study["feature_policy"], device=read(old.SEARCH/"device.json"), inputs=inputs,
                protocol_sha256=PLAN, implementation_sha256=digest(OUT/"implementation.json"),
                common_manifest_sha256=digest(old.MANIFEST), ordered_ids_sha256=old.row_hash([r["id"] for r in rows]),
                ordered_embedding_sha256=old.row_hash([digest(old.flux_dev.embedding_path(r)) for r in rows+search[:13]]),
                reference_archive_sha256=read(old.ROOT/"artifacts/data/image_assets.json")["files"][0]["sha256"])
    return spec


def generate(study, rows, search, inputs):
    device = check_runtime(study)
    archive = old.complete_references(rows)
    old.flux_dev.encode_rows(rows+search[:13])
    design = own_design(study,rows,search,inputs)
    if design["device"] != device or design["reference_archive_sha256"] != archive:
        raise ValueError("Common reference archive or native device changed during preparation")
    old.save(OUT/"design.json",design,immutable=True)
    session = old.Campaign(SimpleNamespace(output=OUT,model="dev"), design, study["source"], "official")
    session.score("final5000", rows, old.BASE)  # Existing valid PNGs resume through the original receipt registry.
    clock = OUT/"timings/native.json"
    if not clock.is_file():
        # Campaign.benchmark collapses unit-gain aliases and runs exactly one arm.
        raw = session.benchmark(search, old.BASE)
        if set(raw) != {"baseline"}:
            raise ValueError("Unexpected additional final timing arm")
        old.timing_value(raw["baseline"],old.BASE,search)
        old.save(clock,dict(design_sha256=digest(OUT/"design.json"),raw=raw),immutable=True)


def role_data(root, study, rows, search, gains, real, ref_sha, timing_file, timing_arm, clock, *, verify_fid=True):
    directory = root/"official/final5000"/old.label(gains)
    score = read(directory/"fid.json")
    matrix = old.verified_features(root,study,"final5000",gains,rows,score,real,ref_sha,check_score=verify_fid)
    seconds = old.timing_value(clock,gains,search)
    quality = directory/"samples.jsonl"
    records = [json.loads(x) for x in quality.read_text().splitlines() if x.strip()]
    if (len(records)!=len(rows) or {r["filename"]:r["seed"] for r in records} != {r["filename"]:r["seed"] for r in rows}
            or any(r["includes_capture_hooks"] is not False or not math.isfinite(r["seconds"]) or r["seconds"]<=0 for r in records)):
        raise ValueError("Invalid native generation receipts")
    group_map = root/"official/group_map.json"
    groups = read(group_map)
    if groups != read(old.SEARCH/"official/group_map.json") or len(groups)!=304:
        raise ValueError("Different native compensation-layer groups")
    return dict(label="Official NVFP4" if tuple(gains)==old.BASE else "FID-selected NVFP4",gains=list(gains),
                fid=score["fid"], feature_path=str((directory/"features.npz").relative_to(old.ROOT)),
                feature_sha256=score["features_sha256"],feature_array_sha256=array_hash(matrix),
                config=source(directory/"config.json"),native_groups=source(group_map),source=source(directory/"fid.json"),
                physical=dict(checkpoint_sha256=study["source"]["official"]["native_checkpoint_sha256"],gains=list(gains)),
                quality_receipts=source(quality),median_seconds=seconds,samples=clock["samples"],warmup=3,repeats=10,
                timing_source=str(timing_file.relative_to(old.ROOT)),timing_sha256=digest(timing_file),timing_arm=timing_arm)


def observed(study, rows, search, origin, decision, proofs):
    fresh = origin is None
    root = OUT if fresh else origin
    clock_file = root/"timings/native.json"
    if fresh:
        frozen(root/"design.json",own_design(study,rows,search,proofs))
        raw = read(clock_file)
        if raw["design_sha256"] != digest(root/"design.json") or set(raw["raw"]) != {"baseline"}:
            raise ValueError("Native timing did not measure the single frozen official dev arm")
        arms = {"official":(old.BASE,"baseline")}
    else:
        # The two dev studies use the same native dual-arm measurement writer and layout.
        with patch.object(pooled,"OUT",origin):
            pooled.verify_measurement(study,rows,search,decision)
        raw = read(clock_file)
        arms = {"official":(old.BASE,"baseline"), "selected":(decision["chosen"],"chosen")}
    real, ref_sha = old.reference(root,study,"final5000",rows)
    roles = {k:role_data(root,study,rows,search,g,real,ref_sha,clock_file,a,raw["raw"][a],verify_fid=fresh)
             for k,(g,a) in arms.items()}
    ref = root/"final5000/real.npz"
    return dict(status="measured" if fresh else "inherited",model="flux_dev",n=len(rows),new_images=len(rows) if fresh else 0,
                steps=50,resolution=1024,source_study=str(root.relative_to(old.ROOT)),protocol_sha256=PLAN,
                implementation_sha256=digest(OUT/"implementation.json"),gate_sources=proofs,design=source(root/"design.json"),
                common_manifest_sha256=digest(old.MANIFEST),ordered_ids_sha256=old.row_hash([r["id"] for r in rows]),
                reference_feature_path=str(ref.relative_to(old.ROOT)),reference_archive_sha256=ref_sha,
                reference_array_sha256=array_hash(real),reference_images_sha256=old.row_hash([digest(Path(r["reference_image"])) for r in rows]),
                roles=roles)


def run(evaluate=True):
    marker = OUT/"completion.json"
    if not evaluate and not marker.is_file():
        raise FileNotFoundError("No published common dev terminal measurement")
    if not (OUT/"implementation.json").is_file():
        raise FileNotFoundError("Register the dev common-native implementation")
    register()
    study, rows, search, origin, decision, proofs = gates()
    if origin is not None and any((OUT/p).exists() for p in ("design.json","official","final5000","timings")):
        raise ValueError("Inherited data conflict with a partial fallback generation")
    ready = (OUT/"timings/native.json").is_file() and (OUT/"official/final5000"/old.label(old.BASE)/"fid.json").is_file()
    if origin is None and not marker.is_file() and not ready:
        generate(study,rows,search,proofs)
    result = observed(study,rows,search,origin,decision,proofs)
    store_result(marker,result)
    return read(marker)


def verify():
    return run(evaluate=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("register","evaluate","verify"))
    stage = parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if stage == "register":
            print(register(),flush=True)
        else:
            result = run(evaluate=stage=="evaluate")
            print(result["status"],result["n"],{k:v["fid"] for k,v in result["roles"].items()},flush=True)
