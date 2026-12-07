"""Compare terminal FID bias gradients across native PixArt prompts and against the local output-MSE direction."""
from pathlib import Path
import json

import numpy as np
import torch
from torch.nn.functional import cosine_similarity

from pixart_terminal_gradient import BANK, LAYER, ROOT, digest, load_tensors, record


def main():
    root = ROOT / "results/pixart/terminal_gradient_cpu_scorer"
    design = json.loads((root / "design.json").read_text())
    run = digest(root / "design.json")
    report = json.loads((root / "gradient.json").read_text())
    data, sources = [], {}
    for ref in design["train_ids"]:
        p = root / "vjp" / (ref.removeprefix("mjhq:") + ".pt")
        x = load_tensors(p)
        if x["run"] != run:
            raise ValueError("Wrong run for row gradient")
        data.append(x["gradient"].double())
        sources[ref] = digest(p)
    gradients = torch.stack(data)
    total = gradients.sum(0)
    localpath = BANK / "channel_directions.npz"
    with np.load(localpath, allow_pickle=False) as f:
        local = torch.from_numpy(f[LAYER]).double()
    cos = lambda a, b: float(cosine_similarity(a, b, dim=0))
    full_gpu = ROOT / "results/pixart/terminal_gradient_pilot/vjp"
    comparison = []
    for p in sorted(full_gpu.glob("*.pt")):
        raw = load_tensors(p)
        cpu = load_tensors(root / "vjp" / p.name)
        if any(raw[key] != cpu[key] for key in ("run", "capture_sha256", "feature_cotangent_sha256")):
            raise ValueError("Different capture or cotangent for the two scorer backward paths")
        a, b = raw["gradient"].double(), cpu["gradient"].double()
        comparison.append({"id": "mjhq:" + p.stem, "full_gpu_vjp_sha256": digest(p), "relative_l2": float((a-b).norm()/a.norm()),
                           "cosine": cos(a, b)})
    norms = gradients.norm(dim=1)
    diag = {"version": 1, "run": run, "gradient_report_sha256": digest(root / "gradient.json"),
            "calibration_direction_sha256": digest(localpath), "row_vjp_sha256": sources,
            "local_calibration_direction": "per-channel mean(teacher output - native output) under archived layer inputs",
            "local_direction_rms": float(local.square().mean().sqrt()),
            "cosine_local_direction_vs_terminal_FID_descent": cos(local, -total),
            "sum_gradient_norm_over_sum_row_norms": float(total.norm() / norms.sum()),
            "row_cosine_with_sum_of_other_rows": {k: cos(v, total-v) for k, v in zip(design["train_ids"], gradients, strict=True)},
            "full_GPU_vs_CPU_Inception_VJP_at_physical_bias": comparison,
            "max_CPU_GPU_forward_feature_relative_l2": max(r["cpu_gpu_feature_relative_l2"] for r in report["rows"]),
            "max_CUDA_peak_allocated_GiB": max(r["peak_allocated_gib"] for r in report["rows"])}
    record(root / "direction_diagnostics.json", diag, immutable=True)
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
