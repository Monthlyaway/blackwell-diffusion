"""Draw FID and latency for the measured four-arm PixArt group-gain confirmation."""

from math import isfinite
from numbers import Real
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter


CONTROLS = {
    "v_anchor": "Uniform V = 0.375",
    "grid_center": "Uniform V = 0.5",
    "svd32": "Original SVD32",
}
CANDIDATES = {
    "high_decrease": "Top blocks V ↓\nBottom blocks V ↑",
    "high_increase": "Top blocks V ↑\nBottom blocks V ↓",
}
SELECTED = "#00786e"
CONTROL = "#395b78"
INK = "#202d36"
MUTED = "#52616c"


def _rows(panel):
    if not isinstance(panel, dict) or any(
        panel.get(key) != value for key, value in (("stage", "confirm"), ("status", "measured"), ("n", 400))
    ):
        raise ValueError("Expected a measured 400-prompt confirmation panel")
    winner, arms = panel.get("winner"), panel.get("arms")
    if not isinstance(winner, str) or winner not in CANDIDATES or not isinstance(arms, list) or len(arms) != 4:
        raise ValueError("Expected one selected group-gain candidate and three controls")
    by_role = {}
    for arm in arms:
        if not isinstance(arm, dict):
            raise ValueError("Expected a confirmation arm with a role, FID and median latency")
        role = arm.get("role")
        if role not in (winner, *CONTROLS) or role in by_role:
            raise ValueError(f"Unexpected or duplicate confirmation role {role!r}")
        fid, seconds = arm.get("fid"), arm.get("median_seconds")
        if any(isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x) for x in (fid, seconds)):
            raise ValueError(f"{role} requires finite numeric FID and median_seconds")
        if fid < 0 or seconds <= 0:
            raise ValueError(f"{role} requires nonnegative FID and positive median_seconds")
        by_role[role] = arm
    return [by_role[role] for role in (winner, *CONTROLS)]


def _metric_panel(ax, values, title, minimum_span, decimals):
    lo, hi = min(values), max(values)
    span = max(minimum_span, hi - lo)
    midpoint = (lo + hi) / 2
    ax.set_xlim(max(0, midpoint - 0.65 * span), midpoint + 0.65 * span)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=13)
    for digits in range(decimals, 9):
        labels = [f"{value:.{digits}f}" for value in values]
        if len(set(labels)) == len(set(values)):
            break
    for row, (value, label) in enumerate(zip(values, labels)):
        color = CONTROL if row else SELECTED
        ax.axhline(row, color="#e3e8eb", linewidth=0.9, zorder=0)
        ax.scatter(value, row, s=58 if row == 0 else 40, marker="D" if row == 0 else "o",
                   color=color, zorder=2)
        left = value > midpoint
        ax.annotate(label, (value, row), xytext=(-8 if left else 8, 0), textcoords="offset points",
                    ha="right" if left else "left", va="center", color=color,
                    fontsize=10, weight="bold" if row == 0 else "normal",
                    bbox={"fc": "white", "ec": "none", "pad": 0.7})
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    formatter = ScalarFormatter(useOffset=False)
    formatter.set_scientific(False)
    ax.xaxis.set_major_formatter(formatter)
    ax.tick_params(axis="x", labelsize=9, length=3, color="#aab4ba", labelcolor=MUTED, pad=5)
    ax.tick_params(axis="y", length=0, pad=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b3bcc1")


def draw(panel, outdir):
    """Write a PNG and vector PDF and return their paths in that order."""
    arms = _rows(panel)
    winner = panel["winner"]
    outdir = Path(outdir)
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, (quality, latency) = plt.subplots(1, 2, sharey=True, figsize=(9.8, 4.3))
        fig.subplots_adjust(left=0.195, right=0.96, top=0.705, bottom=0.215, wspace=0.22)
        fig.text(0.04, 0.905, "PixArt-Σ native NVFP4 groupwise V gains", fontsize=17.5,
                 weight="bold", color=INK)
        fig.text(0.04, 0.83, f"Independent confirmation   ·   {panel['n']} prompts   ·   "
                 "1024 × 1024   ·   20 denoising steps   ·   RTX 5090", fontsize=10, color=MUTED)
        _metric_panel(quality, [arm["fid"] for arm in arms], "FID", minimum_span=1.0, decimals=3)
        seconds = [arm["median_seconds"] for arm in arms]
        _metric_panel(latency, seconds, "Median latency (seconds per image)",
                      minimum_span=max(0.001, max(seconds) * 0.01), decimals=4)
        quality.set_ylim(len(arms) - 0.52, -0.52)
        quality.set_yticks(range(len(arms)), [CANDIDATES[winner], *CONTROLS.values()])
        for row, label in enumerate(quality.get_yticklabels()):
            label.set_color(INK if row else SELECTED)
            label.set_fontsize(10)
            label.set_fontweight("normal" if row else "bold")
        fig.text(0.04, 0.095, "Blocks are ranked by their estimated V contributions. "
                 "The diamond marks the setting selected on the search split.", fontsize=9.5, color=MUTED)
        fig.text(0.04, 0.047, "Latency uses 10 timed calls per setting in the same session.",
                 fontsize=9.5, color=MUTED)
        outdir.mkdir(parents=True, exist_ok=True)
        paths = tuple(outdir / f"fid_latency_confirmation.{ext}" for ext in ("png", "pdf"))
        try:
            for path in paths:
                fig.savefig(path, dpi=180, facecolor="white")
        finally:
            plt.close(fig)
    return paths
