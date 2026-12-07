"""Reproduce native FID search trajectories from the verified first-visit receipts."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullLocator, StrMethodFormatter


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACE = ROOT / "results/reports/direct_fid_query_cost/trace.json"
STYLES = {
    "sana": ("#00796c", "o", "-"),
    "schnell": ("#b45016", "s", "--"),
    "dev": ("#385d87", "+", ":"),
}
INK = "#1d2933"
MUTED = "#4e5c69"


def draw(trace, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        fig, (counts, times) = plt.subplots(1, 2, sharey=True, figsize=(11, 5.6))
        fig.subplots_adjust(left=0.089, right=0.97, bottom=0.255, top=0.665, wspace=0.13)
        fig.text(0.035, 0.925, "Direct FID search on native NVFP4", fontsize=19, color=INK, weight="bold")
        fig.text(0.035, 0.871, "Best training FID relative to each model’s starting configuration",
                 fontsize=11, color=MUTED)
        handles = []
        labels = []
        image_budgets = set()
        query_sizes = set()
        for key, (color, marker, style) in STYLES.items():
            model = trace["models"][key]
            rows = model["trace"]
            images = [row["cumulative_images"] for row in rows]
            minutes = [row["cumulative_generator_seconds"] / 60 for row in rows]
            gains = [row["best_delta_vs_baseline"] for row in rows]
            query_sizes.add((model["search_generated_n"], model["search_real_n"]))
            image_budgets.update(images)
            for ax, x in ((counts, images), (times, minutes)):
                (line,) = ax.step(x, gains, where="post", color=color, linestyle=style, linewidth=1.7,
                                  marker=marker, markersize=7 if marker == "+" else 5.2,
                                  markerfacecolor="none", markeredgewidth=1.4)
            handles.append(line)
            labels.append(f"{model['name']}   ·   {model['steps']} steps\n{model['checkpoint']} checkpoint")
            counts.annotate(f"{gains[-1]:.2f}".replace("-", "−"), (images[-1], gains[-1]),
                            xytext=(7, -3), textcoords="offset points", color=color,
                            weight="bold", fontsize=9.5)
            offset, align = {"sana": ((0, -14), "right"), "schnell": ((7, -3), "left"),
                             "dev": ((0, 9), "right")}[key]
            times.annotate(f"{minutes[-1]:.1f} min", (minutes[-1], gains[-1]),
                           xytext=offset, textcoords="offset points", ha=align, color=color,
                           weight="bold", fontsize=9.5)

        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.028, 0.849),
                   ncols=3, columnspacing=3.0, handlelength=2.3, frameon=False,
                   labelcolor=INK, fontsize=9.4)
        counts.set_title("By image count", loc="left", color=INK, fontsize=12, pad=9)
        times.set_title("By generator time", loc="left", color=INK, fontsize=12, pad=9)
        counts.set_xlabel("Cumulative native images", labelpad=9)
        times.set_xlabel("Cumulative recorded generator minutes (log scale)", labelpad=9)
        counts.set_ylabel("Best-so-far training ΔFID", labelpad=7)
        counts.margins(x=0.09)
        budgets = sorted(image_budgets)
        labels_every = max(1, (len(budgets) + 4) // 6)
        counts.set_xticks(sorted(set(budgets[::labels_every] + [budgets[-1]])))
        counts.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        times.set_xscale("log")
        times.margins(x=0.04)
        times.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        times.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        times.xaxis.set_minor_locator(NullLocator())
        counts.margins(y=0.13)
        for ax in (counts, times):
            ax.spines[["top", "left", "right"]].set_visible(False)
            ax.spines["bottom"].set_color("#a7b0b8")
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dbe1e5", linewidth=0.8)
            ax.tick_params(axis="both", which="major", length=0, pad=6, colors=MUTED)
            ax.xaxis.label.set_color(INK)
            ax.yaxis.label.set_color(INK)

        (generated, real), = query_sizes
        fig.text(0.035, 0.105, f"Each marker evaluates a distinct gain setting on {generated} fixed prompts against "
                 f"{real} real images. The baseline counts as one evaluation.", color=MUTED, fontsize=9.5)
        fig.text(0.035, 0.060, "Times sum generator calls for the image banks used, including reused banks. "
                 "They exclude loading, image writing and FID scoring.", color=MUTED, fontsize=9.5)
        for extension in ("png", "pdf"):
            fig.savefig(outdir / f"search_cost.{extension}", dpi=180, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=DEFAULT_TRACE)
    parser.add_argument("--outdir", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.trace.read_text()), args.outdir or args.trace.parent)


if __name__ == "__main__":
    main()
