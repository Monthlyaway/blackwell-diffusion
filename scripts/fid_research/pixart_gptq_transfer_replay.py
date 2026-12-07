"""Replay the frozen FID adapter with both residuals on 60 masked text inputs."""
from pathlib import Path

from safetensors import safe_open
import torch

from blackwell_quant.artifacts import load_state
from pixart_gptq_transfer_weights import OUT, ROOT, read, sha_file, source_state
from pixart_text_kv_calibrate import OUT as FIT
from pixart_text_kv_learning_curve import captions, increments
from pixart_text_kv_mask import projected, evaluate_up
from search_gains import record


ARMS = ("svd", "full", "gptq", "gptq_full")
TERMS = (*ARMS, "update_svd_sq", "update_gptq_sq", "update_dot", "interaction_sq", "residual_change_sq")


def terms(y, target):
    svd_update = y[1] - y[0]
    gptq_update = y[3] - y[2]
    return torch.stack([
        *((v - target).square().mean(-1) for v in y),
        svd_update.square().mean(-1), gptq_update.square().mean(-1),
        (svd_update * gptq_update).mean(-1), (gptq_update - svd_update).square().mean(-1),
        (y[2] - y[0]).square().mean(-1),
    ], dim=1).double()


@torch.inference_mode()
def run():
    plan = read(FIT / "protocol.json")
    teacher = ROOT / "artifacts/models/pixart/transformer/diffusion_pytorch_model.safetensors"
    manifest = FIT / "diagnostic_manifest.json"
    checkpoint = OUT / "weights.json"
    weights = read(checkpoint)
    if sha_file(teacher) != plan["teacher_sha256"] or sha_file(manifest) != plan["diagnostic_manifest_sha256"]:
        raise ValueError("Changed diagnostic teacher or 60-prompt panel")
    states = {k: ROOT / weights["states"][k]["path"] for k in ARMS}
    names = {p.stem for p in states["svd"].glob("*.pt")}
    for arm in ARMS:
        source_state(states[arm], weights["states"][arm]["state_fingerprint"], names)
    rows = read(manifest)
    x, mass, _, counts = captions(rows, teacher, plan)
    if len(rows) != 60 or not torch.allclose(mass.sum(0), torch.full((2,), 30., dtype=torch.float64)):
        raise ValueError("Expected equal prompt and CFG-branch mass")
    layers = {}
    family = {key: torch.zeros((2, len(TERMS)), dtype=torch.float64) for key in ("k", "v")}
    with safe_open(teacher, framework="pt", device="cpu") as package:
        for name in weights["transferred_layers"]:
            base, gptq = (load_state(states[k] / (name + ".pt")) for k in ("svd", "gptq"))
            up = [torch.load(states[k] / (name + ".pt"), map_location="cpu", weights_only=True)["up"].bfloat16().float()
                  for k in ARMS]
            reference = {k: package.get_tensor(name + "." + k).bfloat16() for k in ("weight", "bias")}
            total = torch.zeros((2, len(TERMS)), dtype=torch.float64)
            for sl in increments(0, len(x)):
                pair = [projected(x[sl], reference, quant) for quant in (base, gptq)]
                generated = [evaluate_up(pair[i // 2], u) for i, u in enumerate(up)]
                total += (2. / len(rows)) * mass[sl].T @ terms(generated, pair[0][2])
            family[name[-1]] += total / 28
            layers[name] = dict(zip(TERMS, total.T.tolist(), strict=True))
    summary = {key: dict(zip(TERMS, value.T.tolist(), strict=True)) for key, value in family.items()}
    report = dict(weights_sha256=sha_file(checkpoint), manifest_sha256=sha_file(manifest),
                  teacher_sha256=sha_file(teacher), source_sha256=sha_file(Path(__file__)),
                  branches=["negative", "positive"], prompts=len(rows), valid_tokens=counts,
                  mean_by_family=summary, layers=layers,
                  scope="Decoded CPU projection replay. Per-prompt and per-layer equal weighting, valid tokens only. "
                        "The first four terms are MSE relative to the same BF16 local teacher. "
                        "Update terms measure changes caused by the same FID-trained BF16 up factors. "
                        "These local diagnostics do not select an arm or estimate a rendered FID.")
    record(OUT / "projection_replay.json", report, immutable=True)
    for key, values in summary.items():
        print(key, {arm: values[arm] for arm in ARMS}, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
