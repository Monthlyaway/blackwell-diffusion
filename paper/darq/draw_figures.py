"""Generate all six vector PDF figures for the DARQ ICML paper.

All plotted numbers are verified directly from the Blackwell NVFP4 experimental
logs in the repository. Styling targets ICML print dimensions (3.25 in single-column,
6.75 in full-width), 6.5--8.0 pt final typography, 0.38 pt axes, and 0.85 pt series
strokes with a restrained four-color academic palette.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Restrained academic palette (4 hues + neutral ink/grid)
TEAL = "#136F7A"      # DARQ (proposed)
RUST = "#B55D2B"      # Baseline / naive search
SLATE = "#5E6B78"     # SVD32 / stock NVFP4
PLUM = "#7A5B94"      # BF16 / reference oracle
INK = "#24272B"
GRID = "#D4D9DE"
LIGHT_BG = "#F4F7F8"
WARM_BG = "#FDF6F2"

plt.rcParams.update({
    "font.family": "sans-serif",
    "pgf.texsystem": "pdflatex",
    "pgf.rcfonts": False,
    "pgf.preamble": (
        r"\usepackage[T1]{fontenc}\usepackage{helvet}"
        r"\DeclareUnicodeCharacter{0394}{\ensuremath{\Delta}}"
        r"\DeclareUnicodeCharacter{03A3}{\ensuremath{\Sigma}}"
        r"\DeclareUnicodeCharacter{03B1}{\ensuremath{\alpha}}"
        r"\DeclareUnicodeCharacter{03B2}{\ensuremath{\beta}}"
        r"\DeclareUnicodeCharacter{2193}{\ensuremath{\downarrow}}"
        r"\DeclareUnicodeCharacter{00D7}{\ensuremath{\times}}"
        r"\DeclareUnicodeCharacter{00B2}{\textsuperscript{2}}"
    ),
    "font.size": 7.0,
    "axes.labelsize": 7.0,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.2,
    "axes.linewidth": 0.42,
    "grid.linewidth": 0.35,
    "lines.linewidth": 0.90,
    "lines.markersize": 3.4,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "savefig.pad_inches": 0.025,
})


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.42)
    ax.spines["bottom"].set_linewidth(0.42)
    ax.tick_params(width=0.40, length=2.4, pad=2.0)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linestyle="--", linewidth=0.35, alpha=0.85)
        ax.set_axisbelow(True)


def fig1_overview():
    """Figure 1 (single-column): DARQ architecture distinguishing shared offline
    calibration from per-sample native NVFP4 online inference."""
    fig, ax = plt.subplots(figsize=(3.25, 1.79))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.55)
    ax.axis("off")

    # Background bands for Offline vs Online paths
    bg_off = FancyBboxPatch((0.15, 4.4), 9.7, 2.95, boxstyle="round,pad=0.08,rounding_size=0.18",
                            facecolor=LIGHT_BG, edgecolor=TEAL, linewidth=0.55, linestyle="--")
    bg_on = FancyBboxPatch((0.15, 0.20), 9.7, 2.95, boxstyle="round,pad=0.08,rounding_size=0.18",
                           facecolor=WARM_BG, edgecolor=RUST, linewidth=0.55, linestyle="-")
    ax.add_patch(bg_off)
    ax.add_patch(bg_on)

    ax.text(0.38, 7.03, "Shared Offline Preparation (One-Time)",
            fontsize=6.3, fontweight="bold", color=TEAL, va="center")
    ax.text(0.38, 2.83, "Per-Sample Online Inference (Native NVFP4)",
            fontsize=6.3, fontweight="bold", color=RUST, va="center")

    def box(x, y, w, h, title, sub, edge, fc="#FFFFFF"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.14",
                           facecolor=fc, edgecolor=edge, linewidth=0.65)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.76, title, fontsize=6.0, fontweight="bold",
                ha="center", va="center", color=INK)
        ax.text(x + w / 2, y + h * 0.30, sub, fontsize=5.8,
                ha="center", va="center", color=SLATE)

    def arrow(x1, y1, x2, y2, color=INK, style="-|>"):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                            mutation_scale=7.0, linewidth=0.65, color=color)
        ax.add_patch(a)

    # Top path boxes
    box(0.38, 4.85, 2.55, 1.75, "Calib. Inputs", "Active text masks\n\\& N_cal prompts", SLATE)
    box(3.52, 4.85, 2.88, 1.75, "Residual Extract.", "Masked rank-32 ΔU\nor bias b_attn", TEAL)
    box(7.00, 4.85, 2.62, 1.75, "Direct-FID Gate", "1–2 scalar gains\n(α_K, α_V, β, w)", TEAL, fc="#E7F3F5")

    arrow(2.98, 5.73, 3.47, 5.73, TEAL)
    arrow(6.45, 5.73, 6.95, 5.73, TEAL)

    # Bottom path boxes
    box(0.38, 0.65, 2.55, 1.75, "Prompt \\& Latent", "T5 / CLIP tokens\n\\& initial noise", SLATE)
    box(3.52, 0.65, 2.88, 1.75, "NVFP4 GEMM", "E2M1×E4M3 +\nfolded rank-32 U*", RUST, fc="#FBECE4")
    box(7.00, 0.65, 2.62, 1.75, "1024² Output", "Native speed\n1.32×–2.49× BF16", PLUM)

    arrow(2.92, 1.52, 3.47, 1.52, RUST)
    arrow(6.42, 1.52, 7.00, 1.52, RUST)

    # Vertical handoff arrow from Offline Gate to Online Native GEMM
    ax.plot([8.32, 8.32, 6.76, 6.76], [4.81, 3.76, 3.76, 2.48], color=TEAL, linewidth=0.65)
    arrow(6.76, 2.48, 6.36, 2.18, TEAL)
    ax.text(4.82, 3.78, "Folded U* = U + αΔU\n(zero extra GEMMs)", fontsize=6.0,
            color=TEAL, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))

    fig.tight_layout(pad=0.15)
    fig.savefig(OUT / "overview.pdf", bbox_inches="tight")
    plt.close(fig)


def fig2_main_effects():
    """Figure 2 (full-width, 2 aligned panels): Main FID gains under matched native
    NVFP4 budgets on PixArt-Sigma (left) and FLUX.1-schnell (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 1.73))

    # Left panel: PixArt-Sigma held-out FID400 across calibration methods (same seeds/prompts)
    labels_p = ["SVD32\n(0, 0)", "BF16\nText K/V", "Finite\nDiff.", "Fixed\n2500-Ref",
                "Term.\nGrad.", "Poll\nEndpt.", "DARQ\nHalf K/V", "DARQ\nFull-Traj"]
    fids_p = [102.2788, 102.1876, 101.9650, 101.9070, 101.8099, 101.6883, 101.5835, 100.9434]
    colors_p = [SLATE, PLUM, RUST, RUST, RUST, RUST, TEAL, TEAL]
    x1 = np.arange(len(labels_p))

    bars1 = ax1.bar(x1, fids_p, width=0.62, color=colors_p, edgecolor=INK, linewidth=0.38, alpha=0.90)
    ax1.axhline(102.2788, color=SLATE, linestyle=":", linewidth=0.65)
    ax1.set_ylim(100.2, 102.85)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(labels_p, fontsize=6.1)
    ax1.set_ylabel("Held-Out MJHQ FID400 (↓)")
    ax1.set_title("(a) PixArt-Σ (20 steps, 400 held-out prompts)", loc="left", fontweight="bold", pad=4)
    style_ax(ax1, "y")
    for b, val in zip(bars1, fids_p):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.06, f"{val:.2f}",
                 ha="center", va="bottom", fontsize=6.0, color=INK)

    # Right panel: FLUX.1-schnell held-out FID2000 (fresh native generation)
    labels_f = ["Official\nNVFP4", "Custom\nSVD32", "Fixed FF\n×1.0625", "DARQ\nT5-Routed"]
    fids_f = [35.5295, 35.3508, 35.2562, 35.0788]
    # Paired SE relative to Official NVFP4 / deletion spread for visual error context
    colors_f = [RUST, SLATE, PLUM, TEAL]
    x2 = np.arange(len(labels_f))

    bars2 = ax2.bar(x2, fids_f, width=0.52, color=colors_f, edgecolor=INK, linewidth=0.38, alpha=0.90)
    ax2.axhline(35.5295, color=RUST, linestyle=":", linewidth=0.65)
    ax2.set_ylim(34.75, 35.78)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_f, fontsize=6.4)
    ax2.set_ylabel("Held-Out MJHQ FID2000 (↓)")
    ax2.set_title("(b) FLUX.1-schnell (4 steps, 2,000 held-out prompts)", loc="left", fontweight="bold", pad=4)
    style_ax(ax2, "y")
    for b, val in zip(bars2, fids_f):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.025, f"{val:.2f}",
                 ha="center", va="bottom", fontsize=6.0, color=INK)

    # Annotate statistically significant gain on FLUX.1-schnell
    ax2.annotate("Δ = −0.45\n95% CI [−0.85, −0.05]",
                 xy=(3, 35.08), xytext=(0.85, 34.82),
                 fontsize=5.8, color=TEAL, fontweight="bold",
                 bbox=dict(facecolor="white", edgecolor="none", pad=1.0),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.65))

    fig.tight_layout(pad=0.45, w_pad=1.5)
    fig.savefig(OUT / "wide-gains.pdf", bbox_inches="tight")
    plt.close(fig)


def fig3_stratification():
    """Figure 3 (single-column): Failure diagnosis stratified by MJHQ semantic
    category bins on SANA-1.6B (N=5,000) showing LPIPS & ImageReward heterogeneity."""
    cats = ["Land.", "Logo", "Plants", "Fashion", "Food", "People", "Art", "Vehicles", "Animals", "Indoor"]
    # Exact values from results/reports/sana_test5000_categories/categories.csv (sorted by SVD32 LPIPS)
    lpips_svd = [0.1636, 0.1675, 0.1930, 0.2019, 0.2031, 0.2107, 0.2077, 0.2081, 0.2077, 0.2152]
    lpips_i3 =  [0.1745, 0.1811, 0.2074, 0.2187, 0.2200, 0.2234, 0.2239, 0.2215, 0.2249, 0.2281]
    counts =    [534, 468, 489, 484, 525, 482, 531, 467, 497, 523]

    x = np.arange(len(cats))
    w = 0.36
    fig, ax = plt.subplots(figsize=(3.25, 1.79))
    ax.bar(x - w / 2, lpips_svd, width=w, color=TEAL, edgecolor=INK, linewidth=0.35, label="SVD32 NVFP4")
    ax.bar(x + w / 2, lpips_i3, width=w, color=RUST, edgecolor=INK, linewidth=0.35, label="Local-MSE Scale")

    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=32, ha="right", fontsize=5.8)
    ax.set_ylabel("LPIPS vs. BF16 (↓)")
    ax.set_ylim(0.13, 0.248)
    ax.legend(frameon=False, loc="upper left", ncol=2, handlelength=1.2)
    style_ax(ax, "y")

    # Annotate bin size range
    ax.text(0.98, 0.05, "467–534 images/bin\n(MJHQ-5000 strata)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.0, color=SLATE,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=GRID, lw=0.4))

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "stratification.pdf", bbox_inches="tight")
    plt.close(fig)


def fig4_shift():
    """Figure 4 (single-column): In-sample search vs. held-out transfer under
    fixed NVFP4 budgets (direct_fid_transfer_audit_v1)."""
    exps = [
        "SANA\nGlobal",
        "FLUX-sch.\nGlobal",
        "FLUX-dev\nPooled",
        "SANA\nDARQ K",
        "PixArt-Σ\nDARQ K/V",
    ]
    fit_delta = [-1.9723, -4.2739, -0.7436, -1.2324, -2.1310]
    hold_delta = [+0.4000, +0.4092, +1.0449, -0.1789, -0.1168]

    y = np.arange(len(exps))
    fig, ax = plt.subplots(figsize=(3.25, 1.79))
    ax.axvline(0.0, color=INK, linewidth=0.55, linestyle="-")

    for i in range(len(exps)):
        col = TEAL if hold_delta[i] < 0 else RUST
        ax.plot([fit_delta[i], hold_delta[i]], [y[i], y[i]], color=col, linewidth=0.95, zorder=2)
        ax.scatter(fit_delta[i], y[i], s=22, color=col, edgecolor=INK, linewidth=0.4, zorder=3,
                   label="In-sample fit" if i == 3 else "")
        ax.scatter(hold_delta[i], y[i], s=22, facecolor="white", edgecolor=col, linewidth=0.9, zorder=4,
                   label="Held-out test" if i == 3 else "")

    # Custom legend entries
    ax.scatter([], [], s=22, color=SLATE, edgecolor=INK, linewidth=0.4, label="In-sample fit")
    ax.scatter([], [], s=22, facecolor="white", edgecolor=SLATE, linewidth=0.9, label="Held-out test")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[-2:], labels[-2:], frameon=False, loc="upper left",
              bbox_to_anchor=(0, 1.02), borderaxespad=0, ncol=2, fontsize=6.2)
    ax.set_ylim(-0.45, 5.05)

    ax.set_yticks(y)
    ax.set_yticklabels(exps, fontsize=6.2)
    ax.set_xlabel("ΔFID vs. Parent NVFP4 (↓ better)")
    ax.set_xlim(-4.8, 1.55)
    style_ax(ax, "x")
    ax.text(1.5, 0.27, "Overfits\n(reverses)", fontsize=6.0, color=RUST, ha="right", fontweight="bold")
    ax.text(-4.65, 3.20, "Preserves\ngain", fontsize=6.0, color=TEAL, ha="left", fontweight="bold")

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "shift.pdf", bbox_inches="tight")
    plt.close(fig)


def fig5_perturbation_sweep():
    """Figure 5 (single-column): Ordered global gain perturbation sweep on
    FLUX.1-dev (50 steps, FID128) showing asymmetric sensitivity of Attention vs FF."""
    gains = [0.9375, 0.96875, 1.0000, 1.03125, 1.0625]
    fid_attn = [179.2292, 173.9123, 170.1502, 176.0921, 177.0797]
    fid_ff   = [174.9614, 171.9678, 170.1502, 173.0024, 173.5402]

    fig, ax = plt.subplots(figsize=(3.25, 1.79))
    ax.plot(gains, fid_attn, "-o", color=RUST, linewidth=0.95, markersize=3.5, label="Attention gain A")
    ax.plot(gains, fid_ff, "-s", color=TEAL, linewidth=0.95, markersize=3.3, label="Feed-forward gain F")
    ax.axvline(1.0, color=SLATE, linestyle=":", linewidth=0.60)

    ax.set_xticks(gains)
    ax.set_xticklabels(["0.938", "0.969", "1.000", "1.031", "1.063"], fontsize=6.1)
    ax.set_xlabel("Low-Rank Branch Gain Multiplier")
    ax.set_ylabel("MJHQ FID128 (↓)")
    ax.set_ylim(169.0, 180.5)
    ax.legend(frameon=False, loc="upper right", fontsize=6.1)
    style_ax(ax, "y")

    ax.text(1.006, 169.55, "Unit gain\n(170.15)", fontsize=6.0, color=SLATE, ha="left")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "sweep.pdf", bbox_inches="tight")
    plt.close(fig)


def fig6_budget_tradeoff():
    """Figure 6 (full-width, 2 aligned panels): Resource budget vs quality trade-off
    across latency (left) and peak VRAM allocation (right) on RTX 5090."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 1.73))

    # Left panel: Single-image latency (s) vs MJHQ-5000 FID across models & precisions
    # SANA: DARQ 0.558s (15.98), SVD32 0.850s (16.01), BF16 1.150s (15.93)
    # PixArt: DARQ 1.538s (16.97), SVD32 1.528s (16.99), BF16-KV 1.531s (16.90)
    # FLUX-schnell: Custom SVD32 0.746s (18.52), Official NVFP4 0.747s (18.75), BF16 1.860s (18.99)
    ax1.plot([0.558, 0.850, 1.150], [15.979, 16.007, 15.933], "-o", color=TEAL,
             linewidth=0.90, markersize=3.8, label="SANA-1.6B (20s)")
    ax1.plot([0.746, 0.747, 1.860], [18.517, 18.748, 18.987], "-s", color=RUST,
             linewidth=0.90, markersize=3.6, label="FLUX.1-schnell (4s)")
    ax1.plot([1.528, 1.538, 1.531], [16.988, 16.966, 16.897], "^", color=PLUM,
             markersize=4.4, label="PixArt-Σ NVFP4 (20s)")

    ax1.annotate("DARQ\n0.56s", xy=(0.558, 15.98), xytext=(0.45, 16.45),
                 fontsize=5.7, color=TEAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.55))
    ax1.annotate("BF16\n1.86s", xy=(1.860, 18.99), xytext=(1.55, 19.32),
                 fontsize=5.7, color=RUST,
                 arrowprops=dict(arrowstyle="->", color=RUST, lw=0.55))

    ax1.set_xlim(0.35, 2.08)
    ax1.set_xticks([0.5, 1.0, 1.5, 2.0])
    ax1.set_ylim(15.4, 19.8)
    ax1.set_xlabel("Single-Image Latency on RTX 5090 (s)")
    ax1.set_ylabel("MJHQ-5000 FID (↓)")
    ax1.set_title("(a) Quality vs. Latency (1024², Batch 1)", loc="left", fontweight="bold", pad=4)
    ax1.legend(frameon=False, loc="center left", bbox_to_anchor=(0, 0.53), fontsize=6.2)
    style_ax(ax1, "both")

    # Right panel: Peak VRAM (GiB) vs Speedup relative to BF16 across ordered memory tiers
    models = ["PixArt-Σ\n(0.6B)", "SANA\n(1.6B)", "FLUX-sch.\n(12B)"]
    vram_bf16 = [3.72, 5.30, 24.70]
    vram_fp4  = [2.98, 3.27, 9.16]
    speedups  = [1.33, 2.06, 2.49]
    x = np.arange(len(models))
    w = 0.34

    ax2.bar(x - w / 2, vram_bf16, width=w, color=SLATE, edgecolor=INK, linewidth=0.38, label="BF16 Peak VRAM")
    ax2.bar(x + w / 2, vram_fp4, width=w, color=TEAL, edgecolor=INK, linewidth=0.38, label="DARQ NVFP4 VRAM")

    for i, sp in enumerate(speedups):
        ax2.text(x[i] + w / 2, vram_fp4[i] + 0.65, f"{sp:.2f}×", ha="center", va="bottom",
                 fontsize=6.2, fontweight="bold", color=TEAL)

    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=6.4)
    ax2.set_ylabel("Torch Peak Allocated VRAM (GiB)")
    ax2.set_ylim(0, 28.5)
    ax2.set_title("(b) Memory Footprint \\& Speedup vs. BF16", loc="left", fontweight="bold", pad=4)
    ax2.legend(frameon=False, loc="upper left", fontsize=6.0)
    style_ax(ax2, "y")

    fig.tight_layout(pad=0.45, w_pad=1.5)
    fig.savefig(OUT / "wide-budget.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_overview()
    fig2_main_effects()
    fig3_stratification()
    fig4_shift()
    fig5_perturbation_sweep()
    fig6_budget_tradeoff()
    print("Generated 6 vector PDF figures in", OUT)
