"""Plot measured SANA trajectory divergence and its association with terminal-image features."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("results/sana/direct_fid_v1/trajectory_layers_search24"))
    args = parser.parse_args()
    report = json.loads((args.run / "report.json").read_text())
    rows = [json.loads(path.read_text()) for path in sorted((args.run / "rows").glob("*.json"))]
    if len(rows) != report["count"]:
        raise ValueError("Mismatch between report and stored trajectory records")
    settings = [
        ("bf16_to_svd", "BF16 to native SVD", "#276D85"),
        ("svd_to_svd_repeat", "Native SVD repeat", "#C84F32"),
        ("svd_to_gain", "Native SVD to fitted gain", "#71559C")]
    steps = np.arange(1, 21)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 4.7), layout="constrained")
    for key, label, color in settings:
        err = np.array([[t["latent_relative_l2"] for t in row["errors"][key]] for row in rows])
        lo, med, hi = np.quantile(err, [.25, .5, .75], axis=0)
        left.plot(steps, med, label=label, color=color, lw=2)
        left.fill_between(steps, lo, hi, alpha=.10, color=color, linewidth=0)
    left.set(xlabel="Denoising step", ylabel="Relative latent L2 distance", yscale="log",
             title="Free-running latent divergence")
    left.legend(frameon=False, fontsize=9, loc="upper left")
    ck = "svd_to_gain"
    for feature, label, color in [
        ("feature_drift_l2", "Inception feature distance", "#276D85"),
        ("one_prompt_replacement_fid_change", "Single-prompt replacement ΔFID", "#71559C")]:
        rho = [r["latent_relative_l2"]["spearman"][feature] for r in report["comparisons"][ck]["by_step"]]
        right.plot(steps, rho, label=label, color=color, lw=2)
    right.axhline(0, color="#777", lw=.7)
    right.set(xlabel="Denoising step", ylabel="Spearman ρ across prompts", ylim=(-1, 1),
              title="Latent distance vs terminal features")
    right.legend(frameon=False, fontsize=9, loc="lower left")
    for ax in (left, right):
        ax.set_xlim(1, 20)
        ax.set_xticks([1,5,10,15,20])
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", alpha=.13)
    fig.suptitle("SANA-1.6B  ·  24 matched search prompts  ·  1024 px", fontsize=15)
    fig.supxlabel("Left bands show prompt quartiles. Right panel compares native SVD with the fitted attention gain (0.9375).",
                  fontsize=9, color="#414141")
    for ext in ["png", "pdf"]:
        fig.savefig(args.run / ("trajectory_features." + ext),dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
