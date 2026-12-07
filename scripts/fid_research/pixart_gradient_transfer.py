"""Test transfer of the actual terminal FID bias gradient across disjoint prompt groups.

Run with PYTHONPATH=scripts:src and OPENBLAS_NUM_THREADS=1. This uses only cached
training VJPs, plus the prior ten-prompt training pilot at the original bias.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from atomic_metadata import atomic_write_text
from search_fid_features import digest


ROOT = Path(__file__).resolve().parents[2]
ANCHOR = ROOT / "results/fid_protocol/anchor1000.json"
PILOT = ROOT / "results/pixart/terminal_gradient_cpu_scorer"


def read(path):
    return json.loads(path.read_text())


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def cosine(left, right):
    return np.sum(left * right, axis=-1) / (
        np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1))


def summary(x):
    return dict(zip(("p10", "median", "p90"), np.quantile(x, [.1, .5, .9]).tolist())) | {
        "positive_fraction": float(np.mean(np.asarray(x) > 0))}


def split_masks(groups, count, seed):
    # Draw two of the four rows from every category per half.
    rng = np.random.default_rng(seed)
    masks = np.zeros((count, sum(map(len, groups))))
    for idx in groups:
        order = rng.random((count, len(idx))).argsort(axis=1)
        masks[np.arange(count)[:, None], idx[order[:, :len(idx)//2]]] = 1
    return masks


def diagnose(g, groups, labels, masks):
    mean = g.mean(0)
    # Conditional on the cotangent bank, regard prompts within each category as
    # independent draws. Between-category variation is excluded by stratification.
    trace = sum(g[idx].var(0, ddof=1).sum()/len(idx) for idx in groups) / len(groups)**2
    raw_power = float(mean @ mean)
    left = masks @ g
    right = g.sum(0) - left
    by_category = {}
    for c, idx in zip(labels, groups, strict=True):
        other = g.sum(0)-g[idx].sum(0)
        by_category[c] = float(cosine(g[idx].sum(0), other))
    unit = g / np.linalg.norm(g, axis=1)[:, None]
    same = np.eye(len(g), dtype=bool)
    for idx in groups:
        same[np.ix_(idx, idx)] = True
    upper = np.triu(np.ones_like(same), 1)
    pair_cos = unit @ unit.T
    loo = cosine(g, g.sum(0) - g)
    # Descriptive only: overlapping halves reuse the same 40 rows.
    return {
        "stratified_half_cosine": summary(cosine(left, right)),
        "leave_one_prompt_cosine": summary(loo),
        "leave_one_category_cosine": by_category,
        "same_category_mean_pair_cosine": float(pair_cos[same & upper].mean()),
        "different_category_mean_pair_cosine": float(pair_cos[~same & upper].mean()),
        "squared_mean_gradient": raw_power, "within_category_mean_noise_trace": float(trace),
        "noise_corrected_squared_mean": float(raw_power-trace),
        "signal_to_noise_power_estimate": float(raw_power/trace-1),
        "largest_row_fraction_of_sum_squared_norms": float(np.max(np.sum(g*g, axis=1))/np.sum(g*g))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=ROOT / "results/pixart/last_step_replay_v2")
    args = ap.parse_args()
    folder = args.run
    train = read(folder / "training.json")
    design = read(folder / "design.json")
    sha = digest(folder / "design.json")
    pilot = read(PILOT / "design.json")
    if (train["design_sha256"] != sha or design["anchor_manifest_sha256"] != digest(ANCHOR)
            or design["prior_pilot_design_sha256"] != digest(PILOT / "design.json")
            or design["source_sha256"] != pilot["source_sha256"]
            or design["base_bank_sha256"] != pilot["generated_bank_sha256"]
            or design["real_bank_sha256"] != pilot["reference_bank_sha256"]
            or set(design["fit_ids"]) & set(pilot["train_ids"])):
        raise ValueError("Incompatible training and pilot run identity")
    manifest = {r["id"]:r for r in read(ANCHOR)}
    ids = design["fit_ids"]
    categories = np.array([manifest[x]["category"] for x in ids])
    labels = sorted(set(categories))
    groups = [np.flatnonzero(categories == c) for c in labels]
    if len(set(ids)) != 40 or len(groups) != 10 or any(len(idx) != 4 for idx in groups):
        raise ValueError("Expected four unique fit rows in each of ten categories")
    seed, n = 20261207, 4096
    masks = split_masks(groups, n, seed)
    pilot_items = []
    pilot_receipt = read(PILOT / "direction_diagnostics.json")
    for ident in pilot["train_ids"]:
        p = PILOT / "vjp" / (manifest[ident]["filename"] + ".pt")
        item = load(p)
        if digest(p) != pilot_receipt["row_vjp_sha256"][ident] or item["run"] != digest(PILOT/"design.json"):
            raise ValueError("Pilot VJP provenance mismatch")
        pilot_items.append(item["gradient"].double().numpy())
    pilot_grad = np.stack(pilot_items)
    matrices, results = [], []
    parents = {}
    for it in train["iterations"]:
        bias = it["starting_bias_sha256"]
        rows = []
        for ident in ids:
            name = manifest[ident]["filename"] + ".pt"
            path = folder / "gradients" / bias / name
            baseline = load((folder / "capture" / name).with_suffix(".baseline.pt"))
            item = load(path)
            if (item["run"] != sha or item["bias_sha256"] != bias or baseline["id"] != ident
                    or baseline["run"] != sha or item["capture_sha256"] != baseline["capture_sha256"]):
                raise ValueError(f"Mismatched VJP input {ident}")
            parents[str(path.relative_to(folder))] = digest(path)
            rows.append(item["gradient"].double().numpy())
        g = np.stack(rows)
        if (g.shape != (40, 1152) or not np.isfinite(g).all() or not np.isclose(
                np.linalg.norm(g.sum(0)), it["gradient_norm"], rtol=1e-8, atol=0)):
            raise ValueError("Reassembled gradient disagrees with training")
        results.append({"iteration": it["iteration"], "starting_bias_sha256": bias, **diagnose(g, groups, labels, masks)})
        matrices.append(g)

    g = matrices[0]
    primary = {"pilot_ids": pilot["train_ids"], "cosine_of_10_and_40_summed_gradients": float(cosine(pilot_grad.sum(0), g.sum(0))),
               "pilot_row_cosine_against_40_sum": summary(cosine(pilot_grad, g.sum(0)))}
    changes = []
    for left, right in zip(matrices[:-1], matrices[1:], strict=True):
        changes.append({"summed_gradient_cosine": float(cosine(left.sum(0), right.sum(0))),
                        "same_prompt_gradient_cosine": summary(cosine(left, right))})
    report = {"design_sha256": sha, "training_sha256": digest(folder / "training.json"), "source_sha256": digest(Path(__file__)),
              "pilot_receipt_sha256": digest(PILOT / "direction_diagnostics.json"), "row_hashes": parents,
              "half_draws": n, "seed": seed, "iterations": results, "disjoint_pilot": primary, "consecutive_iterates": changes,
              "scope": "Disjoint rows share the anchor bank. Pilot and current fit substitute different subsets of that bank. "
              "Split quantiles describe overlapping partitions of the observed fit rows. Variance is conditional on fixed "
              "FID cotangents, excludes uncertainty in the bank and real references, and can exceed observed mean power."}
    atomic_write_text(folder / "gradient_transfer.json", json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k in ("iterations","disjoint_pilot","consecutive_iterates")},indent=2))


if __name__ == "__main__":
    main()
