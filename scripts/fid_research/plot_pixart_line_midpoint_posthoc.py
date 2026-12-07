"""Plot measured PixArt FIDs and two retrospective estimates of the midpoint."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULT = ROOT / "results/pixart/trajectory_physical_line_midpoint_v1/result.json"
NATIVE = "#2c5277"
MIDPOINT = "#00766d"
ESTIMATE = "#a94d16"
INK = "#1c2832"
MUTED = "#53616d"


def draw(result, outdir):
    points = sorted((p["v"], p["terms"]["fid"]) for p in result["points"])
    midpoint = result["midpoint"]
    v = midpoint["v"]
    measured = dict(points)[v]
    scores = [measured, midpoint["scalar_interpolation"]["fid"], midpoint["feature_interpolation"]["fid"]]
    low, high = midpoint["endpoints"]
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        fig, (native, comparison) = plt.subplots(1, 2, figsize=(10.6, 5.1))
        fig.subplots_adjust(left=0.085, right=0.976, bottom=0.29, top=0.72, wspace=0.30)
        fig.text(0.04, 0.92, "PixArt-Σ native NVFP4", fontsize=20, weight="bold", color=INK)
        fig.text(
            0.04, 0.86,
            f"Single RTX 5090    ·    K gain = {result['fixed_k']:g}    ·    "
            f"{result['generated_n']} training prompts    ·    {result['real_n']:,} real reference images",
            fontsize=10.5, color=MUTED,
        )
        native.set_title("Measured FID across V gains", loc="left", pad=12, color=INK)
        comparison.set_title(f"Retrospective comparison at V = {v:g}", loc="left", pad=12, color=INK)
        for ax in (native, comparison):
            ax.set_ylabel("FID", color=INK)
            ax.spines[["top", "left", "right"]].set_visible(False)
            ax.spines["bottom"].set_color("#a4adb6")
            ax.tick_params(axis="both", length=0, pad=7, colors=MUTED)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce2e6", linewidth=0.8)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))

        native.set_xlabel("V gain", color=INK, labelpad=8)
        native.set_xticks([x for x, _ in points], [f"{x:g}" for x, _ in points])
        native.margins(x=0.11)
        native_fids = [fid for _, fid in points]
        native_span = max(native_fids) - min(native_fids)
        native.set_ylim(min(native_fids) - 0.10 * native_span, max(native_fids) + 0.24 * native_span)
        for x, fid in points:
            color = MIDPOINT if x == v else NATIVE
            native.scatter(x, fid, s=68 if x == v else 46, color=color, zorder=3)
            native.annotate(f"{fid:.3f}", (x, fid), xytext=(0, 9), textcoords="offset points",
                            ha="center", color=color, fontsize=10, weight="bold" if x == v else "normal")

        comparison.set_xticks([0, 1, 2], ["Native\nmidpoint", "Endpoint\nFID mean", "FID of paired\nfeature means"])
        comparison.set_xlim(-0.48, 2.48)
        span = max(scores) - min(scores)
        comparison.set_ylim(min(scores) - 0.10 * span, max(scores) + 0.24 * span)
        for x, (fid, marker) in enumerate(zip(scores, ["o", "s", "D"])):
            color = MIDPOINT if x == 0 else ESTIMATE
            comparison.scatter(x, fid, s=68, marker=marker, facecolor=color if x == 0 else "white",
                               edgecolor=color, linewidth=1.7, zorder=3)
            comparison.annotate(f"{fid:.3f}", (x, fid), xytext=(0, 9), textcoords="offset points",
                                ha="center", color=color, fontsize=10, weight="bold")

        fig.text(0.04, 0.10,
                 f"The two estimates use endpoints V = {low:g} and {high:g}. The paired estimate averages each prompt’s",
                 color=MUTED, fontsize=10)
        fig.text(0.04, 0.061, "endpoint Inception features before computing FID.", color=MUTED, fontsize=10)
        for extension in ("png", "pdf"):
            fig.savefig(outdir / f"midpoint_fid.{extension}", dpi=180, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--outdir", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.result.read_text()), args.outdir or args.result.parent)


if __name__ == "__main__":
    main()
