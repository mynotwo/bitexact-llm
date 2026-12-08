#!/usr/bin/env python3
"""Generate publication-grade vector figures for BitExact LLM technical report."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

INK = "#1E293B"
SLATE = "#64748B"
LIGHT_SLATE = "#CBD5E1"
GRID = "#E2E8F0"
BG_SOFT = "#F8FAFC"
TEAL = "#0F766E"
TEAL_FILL = "#CCFBF1"
COBALT = "#2563EB"
COBALT_FILL = "#DBEAFE"
TERRA = "#D95F3B"
TERRA_FILL = "#FFEDD5"

MODEL_ROWS = [
    ("Llama-3.2-1B", 4.26e-5, 2.55e-2, 100.0, 92.3),
    ("Llama-3.1-8B", 3.70e-5, 2.06e-2, 100.0, 100.0),
    ("Qwen2.5-1.5B-Inst", 7.70e-5, 2.13e-1, 100.0, 96.2),
    ("Qwen2.5-7B-Inst", 8.52e-5, 4.27e-1, 100.0, 91.9),
    ("Qwen3-1.7B", 3.07e-4, 6.30e-2, 100.0, 96.2),
    ("Qwen3-4B-Inst-2507", 2.70e-4, 4.31e-2, 100.0, 100.0),
    ("Qwen3-8B", 3.52e-4, 4.82e-2, 100.0, 100.0),
]


def apply_editorial_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.0,
            "axes.titlesize": 9.5,
            "axes.titleweight": "regular",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            "axes.edgecolor": LIGHT_SLATE,
            "axes.linewidth": 0.8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": SLATE,
            "ytick.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def panel_letter(ax: plt.Axes, letter: str) -> None:
    ax.text(
        -0.14,
        1.06,
        letter,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        color=INK,
        va="bottom",
        ha="left",
    )


def check_text_overlaps(fig: plt.Figure, out_name: str) -> None:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fig_bbox = fig.get_window_extent(r)
    texts = [
        (t, t.get_window_extent(r))
        for t in fig.findobj(mpl.text.Text)
        if t.get_text().strip() and t.get_visible()
    ]
    overlaps = []
    for i, (t1, b1) in enumerate(texts):
        if b1.x0 < fig_bbox.x0 - 2 or b1.x1 > fig_bbox.x1 + 2 or b1.y0 < fig_bbox.y0 - 2 or b1.y1 > fig_bbox.y1 + 2:
            overlaps.append(f"CLIPPED: {t1.get_text()!r}")
        for t2, b2 in texts[i + 1 :]:
            if b1.overlaps(b2):
                overlaps.append(f"OVERLAP: {t1.get_text()!r} vs {t2.get_text()!r}")
    if overlaps:
        raise RuntimeError(f"[{out_name}] Layout defects:\n  " + "\n  ".join(overlaps))


def amdahls_ratio(p: np.ndarray, r0: float, f: float) -> np.ndarray:
    return r0 / (1.0 - f + f * (p / 9.0))


def build_fig2(pdf_path: Path, png_path: Path) -> None:
    apply_editorial_style()
    fig = plt.figure(figsize=(10.6, 4.15), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.0], wspace=0.28, left=0.14, right=0.97, top=0.84, bottom=0.15)

    # --- Panel a: Log-scale logit error dumbbell + Top-1 strip ---
    ax1 = fig.add_subplot(gs[0, 0])
    panel_letter(ax1, "a")
    ax1.set_title("BitExact cuts FP32 logit error by 2.5–3.5 orders of magnitude", loc="left", pad=16)

    y_pos = np.arange(len(MODEL_ROWS))[::-1]
    labels = [r[0] for r in MODEL_ROWS]
    be_err = np.array([r[1] for r in MODEL_ROWS])
    bf_err = np.array([r[2] for r in MODEL_ROWS])
    be_top1 = [r[3] for r in MODEL_ROWS]
    bf_top1 = [r[4] for r in MODEL_ROWS]

    # Subtle alternating guide bands
    for idx, y in enumerate(y_pos):
        if idx % 2 == 0:
            ax1.axhspan(y - 0.42, y + 0.42, color=BG_SOFT, zorder=0)
        ax1.plot([be_err[idx], bf_err[idx]], [y, y], color=LIGHT_SLATE, lw=2.2, solid_capstyle="round", zorder=2)

    ax1.scatter(be_err, y_pos, marker="D", s=44, color=TEAL, edgecolor="white", linewidth=0.7, zorder=4, label="BitExact INT8")
    ax1.scatter(bf_err, y_pos, marker="o", s=46, color=TERRA, edgecolor="white", linewidth=0.7, zorder=4, label="Standard BF16")

    # Right-hand clean Top-1 agreement table strip integrated past x=1.0
    ax1.axvline(1.0, color=GRID, lw=1.0, zorder=1)
    ax1.text(4.8, len(MODEL_ROWS) - 0.32, "Top-1 match", fontsize=7.0, color=SLATE, ha="center", va="bottom", fontweight="bold")
    for idx, y in enumerate(y_pos):
        ax1.text(2.1, y, f"{be_top1[idx]:.0f}%", fontsize=7.0, color=TEAL, fontweight="bold", ha="center", va="center")
        bf_str = f"{bf_top1[idx]:.0f}%" if bf_top1[idx] == 100.0 else f"{bf_top1[idx]:.1f}%"
        bf_col = SLATE if bf_top1[idx] == 100.0 else TERRA
        ax1.text(10.5, y, bf_str, fontsize=7.0, color=bf_col, fontweight=("normal" if bf_top1[idx] == 100.0 else "bold"), ha="center", va="center")

    # Column subheaders cleanly inside plot top margin
    ax1.text(2.1, len(MODEL_ROWS) - 0.56, "BE", fontsize=6.5, color=TEAL, ha="center", va="top")
    ax1.text(10.5, len(MODEL_ROWS) - 0.56, "BF16", fontsize=6.5, color=TERRA, ha="center", va="top")

    ax1.set_xscale("log")
    ax1.set_xlim(1.6e-5, 24.0)
    ax1.set_ylim(-0.6, len(MODEL_ROWS) - 0.1)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.set_xticks([1e-4, 1e-3, 1e-2, 1e-1])
    ax1.set_xticklabels([r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"])
    minor_ticks = [m * e for e in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1) for m in range(2, 10)]
    ax1.xaxis.set_minor_locator(mpl.ticker.FixedLocator([t for t in minor_ticks if t < 1.0]))
    ax1.set_xlabel(r"Mean $|\Delta|$ vs. FP32 logits (log scale)")
    ax1.xaxis.grid(True, which="major", color=GRID, lw=0.6, ls="-", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="y", length=0)

    # Direction cue & frameless legend
    ax1.text(0.01, 1.01, "← closer to FP32", transform=ax1.transAxes, fontsize=7.0, color=SLATE, ha="left", va="bottom")
    ax1.legend(loc="lower left", frameon=False, handletextpad=0.35, borderaxespad=0.2, ncol=2, bbox_to_anchor=(0.0, -0.22))

    # --- Panel b: Amdahl ceiling ribbon + P >= 3 counting bound ---
    ax2 = fig.add_subplot(gs[0, 1])
    panel_letter(ax2, "b")
    ax2.set_title("Amdahl ceiling blocks 1× parity before P = 3", loc="left", pad=16)

    p = np.linspace(1.5, 9.3, 400)
    l1_lo = amdahls_ratio(p, 0.410, 0.810)
    l1_hi = amdahls_ratio(p, 0.410, 0.729)
    l8_lo = amdahls_ratio(p, 0.353, 0.835)
    l8_hi = amdahls_ratio(p, 0.353, 0.813)

    # Impossible zone P < 3
    ax2.axvspan(1.5, 3.0, color=TERRA_FILL, alpha=0.55, zorder=0)
    ax2.axvspan(1.5, 3.0, facecolor="none", edgecolor=TERRA, hatch="///", alpha=0.22, lw=0.0, zorder=1)
    ax2.axvline(3.0, color=TERRA, lw=1.2, ls="--", zorder=3)
    ax2.text(2.25, 1.24, "Blocked\n(P < 3)", fontsize=7.2, color=TERRA, fontweight="bold", ha="center", va="center")

    # Parity line (label in open top-left whitespace well clear of curves & right zone)
    ax2.axhline(1.0, color=INK, lw=1.0, ls=":", zorder=2)
    ax2.text(9.18, 1.025, "1.0× BF16 parity", fontsize=7.0, color=INK, ha="left", va="bottom")

    # Shaded ribbons
    ax2.fill_between(p, l1_lo, l1_hi, color=COBALT_FILL, alpha=0.85, zorder=2)
    ax2.plot(p, 0.5 * (l1_lo + l1_hi), color=COBALT, lw=2.0, zorder=4, label="Llama-3.2-1B (r₀=0.410)")

    ax2.fill_between(p, l8_lo, l8_hi, color=TEAL_FILL, alpha=0.85, zorder=2)
    ax2.plot(p, 0.5 * (l8_lo + l8_hi), color=TEAL, lw=2.0, zorder=4, label="Llama-3.1-8B (r₀=0.353)")

    # Key operating points on midpoint curves
    pts = [
        (9.0, "Today\nP=9", (0, 16)),
        (6.63, "Per-block\nP=6.63", (12, -26)),
        (6.0, "2-limb\nP=6", (-26, 12)),
        (3.0, "Bound\nP=3", (-24, 16)),
    ]
    for pv, txt, offset in pts:
        y1 = 0.5 * (amdahls_ratio(np.array([pv]), 0.410, 0.729)[0] + amdahls_ratio(np.array([pv]), 0.410, 0.810)[0])
        y8 = 0.5 * (amdahls_ratio(np.array([pv]), 0.353, 0.813)[0] + amdahls_ratio(np.array([pv]), 0.353, 0.835)[0])
        ax2.scatter([pv, pv], [y1, y8], s=26, color=[COBALT, TEAL], edgecolor="white", lw=0.7, zorder=6)
        ax2.annotate(
            txt,
            xy=(pv, y1 if pv != 6.63 else y8),
            xytext=offset,
            textcoords="offset points",
            fontsize=6.8,
            color=INK,
            ha="center",
            va="center",
            arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.7, shrinkA=0, shrinkB=3),
            zorder=7,
        )

    ax2.set_xlim(9.45, 1.5)  # Inverted x-axis: improvement reads naturally left -> right!
    ax2.set_ylim(0.28, 1.38)
    ax2.set_xticks([9, 7, 6, 5, 3, 2])
    ax2.set_xlabel("Passes per layer P  (fewer kernel launches →)")
    ax2.set_ylabel(r"Throughput ceiling $\Theta(P)/\Theta_{\mathrm{BI}}$")
    ax2.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.text(0.99, 1.01, "higher = faster ↑", transform=ax2.transAxes, fontsize=7.0, color=SLATE, ha="right", va="bottom")

    ax2.legend(loc="lower left", frameon=False, handletextpad=0.4, borderaxespad=0.2, bbox_to_anchor=(0.0, -0.22), ncol=2)

    check_text_overlaps(fig, pdf_path.name)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, dpi=300)
    plt.close(fig)


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    build_fig2(
        repo / "paper" / "figures" / "fig2_fidelity_and_ceiling.pdf",
        Path("/tmp/fig-preview/bitexact/fig2_fidelity_and_ceiling.png"),
    )
    print("Generated bitexact fig2_fidelity_and_ceiling.{pdf,png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
