"""Estimate agreement of disjoint prompt gradients and the predicted FID response to actual packed updates."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch

from atomic_metadata import atomic_write_text
from search_fid_features import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    a = p.parse_args()
    design = json.loads((a.run / "design.json").read_text())
    receipt = json.loads((a.run / "gradient.json").read_text())
    fit_ids = design["train_ids"]
    if len(fit_ids) % 2 or not 4 <= len(fit_ids) <= 16:
        raise ValueError("The registered split-half diagnostic uses 4–16 gradient rows with even count")
    grads, gates = [], []
    for ident in fit_ids:
        name = ident.removeprefix("mjhq:") + ".pt"
        item = torch.load(a.run / "vjp" / name, weights_only=True, map_location="cpu")
        if item["run"] != digest(a.run / "design.json") or item["capture_sha256"] != digest(a.run / "capture" / name):
            raise ValueError(f"Stale row gradient {ident}")
        grads.append(item["gradient"].numpy().astype(np.float64))
        cap = torch.load(a.run / "capture" / name, mmap=True, weights_only=True, map_location="cpu")
        gates.append(cap["gate"].double().numpy())
    grads = np.stack(grads)
    full = grads.sum(0)
    if not np.isclose(np.sqrt(np.mean(full**2)), receipt["gradient_rms"], rtol=1e-5):
        raise ValueError("Reconstructed gradient disagrees with the fitted checkpoint")
    # Row 0 belongs to the first half so each unordered pair is counted once.
    cosines = []
    channel_counts = (4, 16, 64)
    transfer = {k: [] for k in channel_counts}
    for others in itertools.combinations(range(1, len(grads)), len(grads)//2-1):
        left = grads[[0, *others]].sum(0)
        right = full - left
        cosines.append(float(left @ right / (np.linalg.norm(left)*np.linalg.norm(right))))
        for fit, held in ((left, right), (right, left)):
            order = np.argsort(np.abs(fit))
            held_order = np.argsort(np.abs(held))
            for k in channel_counts:
                idx = order[-k:]
                energy = np.sum(held[idx]**2) / np.sum(held**2)
                overlap = len(np.intersect1d(idx, held_order[-k:])) / k
                transfer[k].append([energy, overlap])
    biases = {}
    for key, item in receipt["checkpoints"].items():
        path = Path(item["path"])
        if digest(path) != item["sha256"]:
            raise ValueError(f"Unexpected physical checkpoint: {path}")
        biases[key] = torch.load(path, weights_only=True, map_location="cpu")["logical_bias"].double().numpy()
    response = {k:float(full @ (bias-biases["0.0"])) for k, bias in biases.items()}
    gate = np.stack(gates)
    if gate.shape != (len(grads), 2, 1, len(full)):
        raise ValueError("Unexpected PixArt conditional/unconditional gate geometry")
    rms = np.sqrt(np.mean(grads**2, axis=0))
    order = np.argsort(np.abs(full))
    channels = {k:{"full_gradient_energy_share":float(np.sum(full[order[-k:]]**2)/np.sum(full**2)),
                   "complementary_energy_median":float(np.median(transfer[k], axis=0)[0]),
                   "complementary_top_k_overlap_median":float(np.median(transfer[k], axis=0)[1])}
                for k in channel_counts}
    result = {"design_sha256": digest(a.run / "design.json"), "gradient_sha256": digest(a.run / "gradient.json"),
              "unique_half_splits": len(cosines), "cosine_min": min(cosines), "cosine_median": float(np.median(cosines)),
              "cosine_max": max(cosines), "cosine_positive_fraction": float(np.mean(np.array(cosines) > 0)),
              "fit_bank_first_order_delta_from_actual_folded_bias": response,
              "all_final_gates_identical": bool(np.all(gate == gate[0, 0])),
              "channel_gradient_rms_spearman_with_absolute_gate":float(spearmanr(rms, np.abs(gate).mean((0, 1, 2))).statistic),
              "channel_gradient_rms_spearman_with_absolute_bias":float(spearmanr(rms, np.abs(biases["0.0"])).statistic),
              "top_channels":channels,
              "scope": "All fit prompts share a common bank. This first-order calculation differentiates only the last step and predicts changes on the captured fit rows."}
    atomic_write_text(a.run / "gradient_alignment.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
