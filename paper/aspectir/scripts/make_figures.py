"""Build the paper's data figures from generated/stats.json (run compute_stats.py first).

Figures:
  figures/fig_forest.pdf  - two forest plots: (a) reranking gains per candidate pool,
                            (b) T1 - T2 across training conditions. Point = need-level
                            paired mean difference in test nDCG@10, bar = 95% bootstrap CI.
  figures/fig_lambda.pdf  - dev nDCG@10 vs fusion weight lambda on the BM25 pool:
                            zero-shot NLI (product) and fine-tuned NLI (mean).

Colour carries one meaning only, and every point is also labelled with its value:
blue = 95% CI above zero, red = CI below zero, gray = CI includes zero.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["axes.unicode_minus"] = True

HERE = Path(__file__).resolve().parents[1]
STATS = json.loads((HERE / "generated" / "stats.json").read_text(encoding="utf-8"))
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

BLUE, RED, GRAY = "#257de0", "#ec4647", "#8a8a8a"
INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.edgecolor": QUIET,
    "axes.labelcolor": INK,
    "xtick.color": QUIET,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COMP = {c["name"]: c for grp in STATS["comparisons"].values() for c in grp}


def colour(lo: float, hi: float) -> str:
    if lo > 0:
        return BLUE
    if hi < 0:
        return RED
    return GRAY


def forest(ax, rows, title, xlim):
    """rows: list of (label, comparison-name). Drawn top to bottom."""
    n = len(rows)
    for i, (label, key) in enumerate(rows):
        y = n - 1 - i
        c = COMP[key]
        lo, hi = c["ci"]
        col = colour(lo, hi)
        ax.plot([lo, hi], [y, y], color=col, lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot([c["diff"]], [y], "o", ms=5.2, color=col, mec="white", mew=1.0, zorder=3)
        ax.text(1.03, y, f"{c['diff']:+.3f}".replace("-", "\u2212"), va="center", ha="left",
                fontsize=8, color=INK, transform=ax.get_yaxis_transform())
    ax.axvline(0, color=QUIET, lw=0.8, zorder=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, n - 0.4)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left", fontsize=8.5, color=INK, pad=4)


def fig_forest():
    fig, (a, b) = plt.subplots(2, 1, figsize=(2.75, 4.55),
                               gridspec_kw={"height_ratios": [8, 7], "hspace": 0.5})
    forest(a, [
        ("NLI on BM25", "O3(BM25) - BM25"),
        ("NLI on Qwen3-0.6B", "O3(dense) - Qwen0.6B"),
        ("NLI on hybrid", "O3(hybrid) - hybrid"),
        ("NLI on T1 (T2R)", "T2R - T1(s42)"),
        ("Fine-tuned NLI on BM25", "NLI-FT(BM25) - BM25"),
        ("Fine-tuned NLI on hybrid", "NLI-FT(hybrid) - hybrid"),
        ("Fine-tuned NLI on T1", "NLI-FT(T1) - T1(s42)"),
        ("Qwen3-Reranker-4B on hybrid", "Reranker-4B - hybrid"),
    ], r"(a) Reranking gain over its own candidate pool", (-0.15, 0.34))
    forest(b, [
        ("seed 42", "T1 - T2 s42"),
        ("seed 123", "T1 - T2 s123"),
        ("seed 456", "T1 - T2 s456"),
        ("3-seed average", "T1 - T2 (3-seed avg)"),
        (r"4$\times$ steps (256)", "T1 - T2 (256 steps)"),
        ("Qwen3-Embedding-4B", "T1 - T2 (4B)"),
        ("rest16 (45 needs)", "T1 - T2 (rest16)"),
    ], r"(b) Topical (T1) minus typed (T2) negatives", (-0.06, 0.13))
    b.set_xlabel(r"$\Delta$ test nDCG@10 (paired over needs, 95% CI)")
    fig.savefig(FIG / "fig_forest.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_lambda():
    curves = [
        ("fine-tuned NLI (mean)", STATS["lambda_curve_dev_bm25_ft_mean"], "#1a5fb4"),
        ("zero-shot NLI (product)", STATS["lambda_curve_dev_bm25_product"], "#7fb2ee"),
    ]
    fig, ax = plt.subplots(figsize=(3.05, 1.95))
    for label, curve, col in curves:
        xs = [float(k) for k in curve]
        ys = [curve[k] for k in curve]
        ax.plot(xs, ys, color=col, lw=2, zorder=2)
        ax.plot(xs, ys, "o", color=col, ms=4.2, mec="white", mew=0.9, zorder=3)
        ax.annotate(f"{label} {ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(0, 7),
                    textcoords="offset points", fontsize=7.5, color=INK, ha="right")
    ys0 = curves[0][1][next(iter(curves[0][1]))]
    ax.annotate(f"BM25 alone {ys0:.3f}", (0.0, ys0), xytext=(7, -2),
                textcoords="offset points", fontsize=7.5, color=INK, va="center")
    ax.set_xlabel(r"fusion weight $\lambda$ on the NLI score")
    ax.set_ylabel("dev nDCG@10")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(0.14, 0.47)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(FIG / "fig_lambda.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    fig_forest()
    fig_lambda()
    print("wrote", sorted(p.name for p in FIG.glob("fig_*.pdf")))
