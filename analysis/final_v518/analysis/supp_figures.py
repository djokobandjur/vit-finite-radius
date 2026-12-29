"""Draw Figures S1, S3 and S4 of the supplement; figures.py draws S2.  Run midray.py and later18.py first, then: python supp_figures.py"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures  # noqa: E402
import midray  # noqa: E402

REGIME = [("same sign", "#9DBFE0"), ("opposite, smaller", "#4C72A8"), ("opposite, larger: reversal", "#C8443F")]


def cloud():
    P = midray.load()
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 2.15), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.995, top=.745, bottom=.185, wspace=.07)
    for ax, p in zip(axes, figures.PANELS):
        d = P[p]
        d = d[d.status == "PASS"]
        b = (d.D - d.P).to_numpy()
        q = d.P.to_numpy()
        g = np.where(b * q >= 0, 0, np.where(np.abs(b) < np.abs(q), 1, 2))
        for i, (_, c) in enumerate(REGIME):
            ax.scatter(q[g == i], b[g == i], s=1.3, color=c, alpha=.45, lw=0, rasterized=True)
        for f in (ax.set_xscale, ax.set_yscale):
            f("symlog", linthresh=1e-5, linscale=.6)
        ax.axhline(0, color="#3A3A3A", lw=.5)
        ax.axvline(0, color="#3A3A3A", lw=.5)
        ax.set_xlim(-30, 30)
        ax.set_ylim(-30, 30)
        x = np.r_[-np.geomspace(30, 1e-6, 200), np.geomspace(1e-6, 30, 200)]
        ax.plot(x, -x, color="#3A3A3A", lw=.7, ls="--")
        t = [-1, -1e-3, 0, 1e-3, 1]
        ax.set_xticks(t)
        ax.set_yticks(t)
        ax.set_xticklabels(["$-1$", "$-10^{-3}$", "0", "$10^{-3}$", "1"], fontsize=6.8)
        ax.set_yticklabels(["$-1$", "$-10^{-3}$", "0", "$10^{-3}$", "1"], fontsize=6.8)
        ax.minorticks_off()
        ax.set_title("%s\n%.1f%% reversed" % (figures.LABEL[p], 100 * (g == 2).mean()), fontsize=8)
        ax.set_xlabel("$P$ (CE)", labelpad=1)
    axes[0].set_ylabel("Residual contrast $B$ (CE)", labelpad=1)
    fig.legend([Line2D([], [], marker="o", ls="none", color=c, ms=4) for _, c in REGIME], ["$B$ and $P$: " + REGIME[0][0], REGIME[1][0], REGIME[2][0]], loc="upper center", ncol=3, bbox_to_anchor=(.53, 1.01), handletextpad=.1, columnspacing=1.2)
    return fig


def diagnosis():
    c = pd.read_csv(HERE.parent / "data/diagnosis/curves.csv")
    s = pd.read_csv(HERE.parent / "data/diagnosis/stats.csv")
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.2))
    fig.subplots_adjust(left=.085, right=.985, top=.88, bottom=.185, wspace=.2)
    style = [("Local", "margin", "Local GGN, by margin", "#7D7D7D", "-"), ("S4", "margin", "$Q_4$, by margin", "#B07A00", (0, (4, 1.5))),
             ("S4", "stability", "$Q_4$, by grid change", "#2B75B3", "-"), ("S8", "stability", "$Q_8$, by grid change", "#0B3C73", (0, (1, 1)))]
    for ax, p, n, title in zip(axes, (42, 43), (11231, 6144), ("11 checkpoints, E2", "6 checkpoints, E2")):
        for m, sc, lab, col, ls in style:
            q = c[(c.panel == p) & (c.method == m) & (c.score == sc)].sort_values("coverage_pct")
            ax.plot(q.coverage_pct, q.risk_pct, color=col, ls=ls, lw=1.5, label=lab)
        b = s[(s.panel == p) & (s.method == "B_P")].iloc[0]
        ax.plot(100 * b.accepted / n, b.risk_pct, "*", color="#C8443F", ms=9, clip_on=False, zorder=9, label="Adaptive rule")
        ax.set_xlim(80, 100.4)
        ax.set_ylim(-.02 * (3 if p == 42 else .8), 3 if p == 42 else .8)
        ax.set_xlabel("Coverage (%)", labelpad=2)
        ax.set_title(title)
    axes[0].set_ylabel("Wrong diagnoses (%)", labelpad=2)
    axes[1].legend(loc="upper left", bbox_to_anchor=(.33, .53), labelspacing=.15)
    for i, ax in enumerate(axes):
        figures.letter(ax, "ab"[i], dx=-22, dy=4)
    return fig


def equal_coverage():
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.3), sharey=True)
    fig.subplots_adjust(left=.085, right=.985, top=.88, bottom=.175, wspace=.12)
    for i, (ax, title) in enumerate(zip(axes, ("One cutoff for all", "The same coverage on every checkpoint"))):
        figures.frozen_selectors(ax, i == 1)
        ax.set_title(title)
        ax.set_xlim(50, 100)
        ax.set_ylim(0, 15.5)
        ax.set_yticks([0, 5, 10, 15])
        ax.set_xlabel("Coverage (%)", labelpad=2)
        figures.letter(ax, "ab"[i], dx=-22 if i == 0 else -10, dy=4)
    axes[0].set_ylabel("Wrong among kept (%)", labelpad=2)
    axes[0].legend(loc="upper left", handlelength=1.8, labelspacing=.25)
    axes[1].text(80.5, 9.0, "limit of\nrejecting only", color="#5A5A5A", fontsize=7.5, ha="right", va="center")
    axes[1].annotate("", xy=(91.3, 7.9), xytext=(81.0, 9.0), arrowprops={"arrowstyle": "-", "color": "#6B6B6B", "lw": .6})
    return fig


if __name__ == "__main__":
    mpl.rcParams.update(figures.STYLE)
    cloud().savefig(figures.OUT / "figS1_cloud.pdf", dpi=300)
    equal_coverage().savefig(figures.OUT / "figS3_coverage.pdf")
    diagnosis().savefig(figures.OUT / "figS4_diagnosis.pdf")
