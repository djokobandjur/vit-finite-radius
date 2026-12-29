"""Draw the five figures of the paper and Figure S2 of the supplement.  Run midray.py, later18.py and weights12.py first, then: python figures.py"""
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
import later18  # noqa: E402
import midray  # noqa: E402

OUT = HERE.parent / "figures"
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
         "legend.fontsize": 7.5, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
         "xtick.major.width": .7, "ytick.major.width": .7, "xtick.major.size": 3, "ytick.major.size": 3, "axes.titlelocation": "left", "axes.titleweight": "regular",
         "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "dejavusans", "savefig.dpi": 400}
PANELS = ["11/E2", "11/E3", "11/E4", "ext/E2", "new/E4"]
COLOR = {"11/E2": "#74B4E0", "11/E3": "#2F82C4", "11/E4": "#00467F", "ext/E2": "#D55E00", "new/E4": "#3A3A3A", "later/E5": "#9A2A83"}
MARK = {"11/E2": "s", "11/E3": "s", "11/E4": "^", "ext/E2": "o", "new/E4": "D", "later/E5": "v"}
RULE = {"measured": "#111111", "local_GGN": "#7D7D7D", "local_Hessian": "#B07A00", "slope": "#00816A"}
OPEN = ("11/E2", "ext/E2")          # panels drawn with open markers where the color names the rule
LABEL = {"11/E2": "11 checkpoints, E2", "11/E3": "11 checkpoints, E3", "11/E4": "11 checkpoints, E4", "ext/E2": "6 checkpoints, E2", "new/E4": "6 checkpoints, E4", "later/E5": "18 checkpoints, E5"}


def letter(ax, s, dx=-34, dy=8):
    ax.annotate(s, (0, 1), xytext=(dx, dy), xycoords="axes fraction", textcoords="offset points", fontsize=10, fontweight="bold", va="bottom", annotation_clip=False)


def figure1(N, L):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.16, 2.55), gridspec_kw={"width_ratios": [1, 1.12, 1.12]})
    fig.subplots_adjust(left=.058, right=.995, top=.875, bottom=.17, wspace=.34)
    e = pd.read_csv(HERE.parent / "data/example_rays.csv")
    t = e.t.to_numpy()
    d = 1e4 * ((e.CE_Full - e.CE_Full.iloc[0]) - (e.CE_S1 - e.CE_S1.iloc[0])).to_numpy()
    l0, g0 = 1e4 * (e.L_Full - e.L_S1).iloc[0], 1e4 * (e.G_Full - e.G_S1).iloc[0]
    k = int(np.flatnonzero(t == .5)[0])
    lm = 1e4 * (e.L_Full - e.L_S1).iloc[k]
    a.axhspan(0, 4, color="#F4EFF8", lw=0)
    a.axhspan(-4, 0, color="#F1F1F1", lw=0)
    a.axhline(0, color="#3A3A3A", lw=.6)
    a.plot(t, l0 * t + g0 * t ** 2 / 2, color=RULE["local_GGN"], lw=1.4, ls=(0, (3, 1.8)))
    a.plot(t, d, color=RULE["measured"], lw=1.7)
    w = np.array([.30, .70])
    a.plot(w, d[k] + lm * (w - .5), color=RULE["slope"], lw=3.4, alpha=.8, solid_capstyle="butt")
    a.plot(.5, d[k], "o", color=RULE["slope"], ms=4)
    a.plot([1, 1], [l0 + g0 / 2, d[-1]], "o", ms=0)
    a.text(.97, 2.35, "local GGN", color="#5E5E5E", ha="right", va="bottom", fontsize=7.5)
    a.text(.985, -2.15, "measured", color=RULE["measured"], ha="right", va="top", fontsize=7.5)
    a.text(.31, -.62, "slope at 1/2", color=RULE["slope"], ha="center", va="top", fontsize=7.5)
    a.text(.03, 2.78, "Full more damaging", color="#5B2A78", ha="left", va="top", fontsize=7)
    a.text(.03, -2.72, "S1 more damaging", color="#5A5A5A", ha="left", va="bottom", fontsize=7)
    a.set_xlim(0, 1.0)
    a.set_ylim(-2.9, 2.9)
    a.set_yticks([-2, 0, 2])
    a.set_xticks([0, .5, 1])
    a.set_xticklabels(["0", "1/2", "1"])
    a.set_xlabel("Position $t$ (0 clean, 1 endpoint)", labelpad=2)
    a.set_ylabel("Full $-$ S1 ($10^{-4}$ CE)", labelpad=1)
    a.set_title("One image, both rays")
    # b: position of the slope
    group = L["groups"]["all"]["errors"]
    later = {"0": group["clean slope"], "0.25": group["slope at 1/4"], "0.5": group["one slope"], "0.75": group["slope at 3/4"]}
    for p in PANELS + ["later/E5"]:
        s = later if p == "later/E5" else N["position"][p]
        x = np.array([float(k) for k in s])
        v = np.array(list(s.values()))
        i = np.argsort(x)
        if len(x) == 17:
            b.fill_between(x[i], v[i, 1], v[i, 2], color=COLOR[p], alpha=.16, lw=0)
        b.plot(x[i], v[i, 0], color=COLOR[p], marker=MARK[p], ms=2.7 if p != "later/E5" else 3.4, lw=1.3, ls="-" if len(x) == 17 else (0, (3, 1.5)))
    b.set_xlim(-.02, 1.02)
    b.set_ylim(0, 31.5)
    b.set_xticks([0, .25, .5, .75, 1])
    b.set_xticklabels(["0", "1/4", "1/2", "3/4", "1"])
    b.set_yticks([0, 10, 20, 30])
    b.set_xlabel("Position $t$ where the slope is read", labelpad=2)
    b.set_ylabel("Wrong ordering (%)", labelpad=2)
    b.set_title("Mid-ray beats the clean point")
    b.text(.13, 26.6, LABEL["later/E5"], color=COLOR["later/E5"], ha="left", fontsize=7.5)
    b.text(.42, 21.6, "11 checkpoints:", color="#3A3A3A", ha="left", fontsize=7.5)
    for x, p in ((.42, "11/E2"), (.53, "11/E3"), (.64, "11/E4")):
        b.text(x, 18.9, p[3:], color=COLOR[p], ha="left", fontsize=7.5, fontweight="bold")
    b.annotate("", xy=(.875, 13.7), xytext=(.76, 18.6), arrowprops={"arrowstyle": "-", "color": COLOR["11/E3"], "lw": .6})
    b.text(1.01, 1.2, LABEL["ext/E2"], color=COLOR["ext/E2"], ha="right", fontsize=7.5)
    b.annotate("", xy=(.815, 7.3), xytext=(.84, 3.4), arrowprops={"arrowstyle": "-", "color": COLOR["ext/E2"], "lw": .6})
    b.text(.015, 1.2, LABEL["new/E4"], color=COLOR["new/E4"], ha="left", fontsize=7.5)
    b.annotate("", xy=(.40, 5.6), xytext=(.28, 3.4), arrowprops={"arrowstyle": "-", "color": COLOR["new/E4"], "lw": .6})
    # c: rules
    rules = [("local_GGN", "Local\nGGN"), ("local_Hessian", "Local\nHessian"), ("integrated_GGN", "GGN over\nwhole ray"), ("slope", "Slope\nat 1/2")]
    new = {"local_GGN": group["local GGN"], "integrated_GGN": L["integration"]["error"], "slope": group["one slope"]}
    for j, p in enumerate(PANELS + ["later/E5"]):
        for i, (k, _) in enumerate(rules):
            if p == "later/E5" and k not in new:
                continue
            m, lo, hi = new[k] if p == "later/E5" else N["panels"][p]["rules"][k]["error"]
            x = i + (j - 2.5) * .135
            c.plot([x, x], [lo, hi], color=COLOR[p], lw=1.2)
            c.plot(x, m, MARK[p], color=COLOR[p], ms=3.7, mfc="white" if p == "later/E5" and k == "integrated_GGN" else COLOR[p])
    c.set_xticks(range(len(rules)))
    c.set_xticklabels([r[1] for r in rules])
    c.set_xlim(-.5, len(rules) - .5)
    c.set_ylim(0, 31.5)
    c.set_yticks([0, 10, 20, 30])
    c.set_ylabel("Wrong ordering (%)", labelpad=2)
    c.set_title("One slope beats integrating GGN")
    for ax, s in ((a, "a"), (b, "b"), (c, "c")):
        letter(ax, s, dx=-25, dy=4)
    return fig


def figure2():
    # development-set contrasts Full - S1 in 1e-3 CE (Supplement F): P = dL + dI_G, d = measured
    t = pd.read_csv(HERE.parent / "data/mechanism_paths.csv").set_index(["checkpoint", "calibration", "ray"])[["D", "L", "I_G"]] * 1e3
    P, D = {}, {}
    for k, name, cal, rays in (("cen", "Swin-T-RoPE", "centered", ["F%d" % i for i in range(5)]), ("raw", "Swin-T-RoPE", "raw", ["F%d" % i for i in range(5)]), ("aug", "AugReg ViT-B", "raw", ["Full"])):
        c = [t.loc[(name, cal, r)] - t.loc[(name, cal, "S1")] for r in rays]
        P[k], D[k] = [v.L + v.I_G for v in c], [v.D for v in c]
    x0 = {"cen": 0, "raw": 6, "aug": 12}
    fig, ax = plt.subplots(figsize=(3.45, 2.25))
    fig.subplots_adjust(left=.135, right=.99, top=.90, bottom=.175)
    for k in P:
        al = .45 if k == "raw" else 1
        for i, (p, d) in enumerate(zip(P[k], D[k])):
            x = x0[k] + i
            ax.annotate("", xy=(x, d - .75), xytext=(x, p + .6), arrowprops={"arrowstyle": "-|>", "color": "#C77700", "lw": 1.5, "alpha": al, "mutation_scale": 7, "shrinkA": 0, "shrinkB": 0})
            ax.plot(x, p, "D", mfc="white", mec="#3A3A3A", ms=4.6, alpha=al, mew=1)
            ax.plot(x, d, "o", color=RULE["measured"], ms=4.8, alpha=al)
    ax.axhline(0, color="#3A3A3A", lw=.7)
    ax.set_xlim(-.8, 13)
    ax.set_ylim(-11.5, 28.5)
    ax.set_yticks([-10, 0, 10, 20])
    ax.set_xticks([2, 8, 12])
    ax.set_xticklabels(["Swin-T-RoPE\ncentered, F0–F4", "Swin-T-RoPE\nraw, F0–F4", "AugReg\nViT-B"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Full $-$ S1 ($10^{-3}$ CE)", labelpad=1)
    ax.set_title("The omitted residual reverses the ordering")
    h = [Line2D([], [], marker="D", mfc="white", mec="#3A3A3A", ls="none", ms=4.6), Line2D([], [], color="#C77700", lw=1.5), Line2D([], [], marker="o", color=RULE["measured"], ls="none", ms=4.8)]
    ax.legend(h, ["slope + integrated GGN", "residual", "measured"], loc="upper left", ncol=3, handletextpad=.35, columnspacing=.9, borderaxespad=0, bbox_to_anchor=(-.01, 1.0), handlelength=1.4)
    return fig


def figure3(N):
    R, FR = N["radius"], [.125, .25, .5, 1]
    key = lambda f: str(f) if f < 1 else "1"
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.45, 2.35), gridspec_kw={"width_ratios": [1.12, 1]})
    fig.subplots_adjust(left=.152, right=.985, top=.885, bottom=.18, wspace=.40)
    for k, lab in (("local_GGN", "GGN at 0"), ("local_Hessian", "Hessian at 0"), ("slope", "slope at $\\lambda/2$")):
        a.plot(FR, [R["11/E3"][key(f)][k]["median_abs_error"] for f in FR], color=RULE[k], marker="s", ms=3.2, lw=1.4, label=lab)
    x = np.array([.125, 1])
    a.plot(x, 1.35e-5 * (x / .125) ** 2, color="#3A3A3A", lw=.7, ls=":")
    a.plot(x, 1.1e-7 * (x / .125) ** 3, color="#3A3A3A", lw=.7, ls=":")
    a.text(.29, 1.15e-4, "$\\lambda^2$", fontsize=7.5, ha="center", color="#3A3A3A")
    a.text(.80, 1.05e-5, "$\\lambda^3$", fontsize=7.5, ha="center", color="#3A3A3A")
    a.legend(loc="lower right", bbox_to_anchor=(1.05, -.02), handlelength=.9, handletextpad=.35, labelspacing=.15, borderaxespad=0, fontsize=7)
    a.set_yscale("log")
    a.set_ylim(5e-8, 1.3e-3)
    a.set_ylabel("Median error (CE)", labelpad=2)
    a.set_title("Size of the error")
    for p in PANELS:
        f = [v for v in FR if key(v) in R[p]]
        for k in ("local_GGN", "slope"):
            b.plot(f, [R[p][key(v)][k]["wrong"] for v in f], color=RULE[k], marker=MARK[p], ms=3.4, lw=1.1, mfc="white" if p in OPEN else RULE[k])
    b.set_ylim(0, 16.8)
    b.set_yticks([0, 5, 10, 15])
    b.set_ylabel("Wrong ordering (%)", labelpad=1)
    b.set_title("Its consequence")
    b.text(.205, 7.3, "GGN\nat 0", fontsize=7, ha="center", color="#5E5E5E")
    b.text(1.08, .6, "slope", fontsize=7, ha="right", color=RULE["slope"])
    b.legend([Line2D([], [], marker=MARK[p], ls="none", color="#3A3A3A", mfc="white" if p in OPEN else "#3A3A3A", ms=3.4) for p in PANELS],
             ["11 ckpt., E2", "11 ckpt., E3", "11 ckpt., E4", "6 ckpt., E2", "6 ckpt., E4"], loc="upper left", handletextpad=.1, labelspacing=.12, borderaxespad=0, bbox_to_anchor=(-.03, 1.005), fontsize=7)
    for ax, s, dx in ((a, "a", -32), (b, "b", -22)):
        ax.set_xscale("log", base=2)
        ax.set_xlim(.11, 1.13)
        ax.set_xticks(FR)
        ax.set_xticklabels(["1/8", "1/4", "1/2", "1"])
        ax.minorticks_off()
        ax.set_xlabel("Fraction $\\lambda$ of the ray", labelpad=2)
        letter(ax, s, dx=dx, dy=4)
    return fig


def figure4():
    t = pd.read_csv(HERE / "by_checkpoint.csv").rename(columns={"slope": "one"})
    c = pd.read_csv(HERE / "check_by_checkpoint.csv")
    t = t.merge(c[c.check == "two"][["panel", "checkpoint", "wrong_all"]].rename(columns={"wrong_all": "two"}), on=["panel", "checkpoint"], validate="1:1")
    u = pd.read_csv(HERE / "later18_by_checkpoint.csv").rename(columns={"slope": "one", "two_slopes": "two"})
    u["panel"] = np.where(u.checkpoint.str.startswith("Own DeiT"), "D", np.where(u.checkpoint.str.startswith("Own Swin"), "S", "P"))
    u["checkpoint"] = u.checkpoint.str.replace("Own ", "")
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9), gridspec_kw={"width_ratios": [51, 76]})
    fig.subplots_adjust(left=.135, right=.99, top=.925, bottom=.115, wspace=.40)
    sides = [(t, [("new/E4", "new/E4", LABEL["new/E4"]), ("ext/E2", "ext/E2", LABEL["ext/E2"]), ("11/E3", "11/E3", LABEL["11/E3"])]), (u, [("P", "later/E5", "6 by Heo et al."), ("S", "later/E5", "our Swin-B, 6 seeds"), ("D", "later/E5", "our DeiT-B, 6 seeds")])]
    for ax, (table, groups), right, title in zip(axes, sides, (51, 76), ("Panels on E2, E3 and E4: 22 of 23 improve", "18 checkpoints, E5 (locked test): all improve")):
        y, yt, yl = 0, [], []
        for key, p, name in groups:
            g = table[table.panel == key].copy()
            g["a"], g["b"], g["c"] = (100 * g[k] / g.comparisons for k in ("local_GGN", "one", "two"))
            y0 = y
            for _, r in g.sort_values("a").iterrows():
                ax.plot([r.a, r.b], [y, y], color=COLOR[p], lw=1, alpha=.45, zorder=1)
                ax.plot(r.a, y, MARK[p], mfc="white", mec=COLOR[p], ms=4.1, zorder=2)
                ax.plot(r.b, y, MARK[p], color=COLOR[p], ms=4.1, zorder=3)
                ax.plot([r.c, r.c], [y - .42, y + .42], color="#111111", lw=1.1, zorder=4)
                yt.append(y)
                yl.append(r.checkpoint)
                y += 1
            ax.text(right - .5, {"new/E4": 1.9, "ext/E2": 9.3, "11/E3": 17.6, "P": 4.1, "S": 8.2, "D": 14.9}[key], name.replace(", ", ",\n"), color=COLOR[p], ha="right", va="center", fontsize=7.5)
            y += .8
        ax.set_yticks(yt)
        ax.set_yticklabels(yl, fontsize=6.6)
        ax.tick_params(axis="y", length=0, pad=1)
        ax.set_ylim(-.8, y - .5)
        ax.set_xlim(-1.5, right)
        ax.set_xlabel("Wrong ordering (%)", labelpad=2)
        ax.set_title(title, x=0)
    axes[1].legend([Line2D([], [], marker="v", mfc="white", mec="#666666", ls="none", ms=4.1), Line2D([], [], marker="v", color="#666666", ls="none", ms=4.1), Line2D([], [], marker="|", color="#111111", ls="none", ms=6, mew=1.1)], ["Local GGN", "Slope at 1/2", "Two slopes"],
                   loc="lower right", bbox_to_anchor=(1.01, -.01), handletextpad=.2)
    return fig


FRAC = np.arange(500, 1001) / 1000


def frozen_selectors(ax, per_checkpoint):
    """Risk against coverage on the six checkpoints on E4: the frozen selectors for the local ordering and the check for the slope rule."""
    d = midray.load()["new/E4"]
    cand = json.loads((HERE.parent / "E4/candidate.json").read_text())["p6"]
    F = midray.features(d)
    y = midray.wrong(d.P0, d)
    r = [midray.risk(F, cand["P0_D%d" % i]) for i in range(4)]
    es, check = midray.wrong(d.L3, d), midray.CHECKS["one"][1](d).to_numpy()
    gr = [np.flatnonzero((d.model == m).to_numpy()) for m in d.model.unique()] if per_checkpoint else [np.arange(len(d))]
    n = [np.floor(FRAC * len(g)).astype(int) for g in gr]
    tot = np.sum(n, axis=0)
    floor = 100 * np.sum([np.maximum(0, k - len(g) + y[g].sum()) for k, g in zip(n, gr)], axis=0) / tot
    ax.fill_between(100 * FRAC, 0, floor, color="#E3E3E3", lw=0)
    ax.plot(100 * FRAC, floor, color="#6B6B6B", lw=1, ls="--")
    for j, (col, lab) in enumerate(zip(["#9CC7E6", "#5FA2D3", "#2B75B3", "#0B3C73"], ["Sel-0", "Sel-1/8", "Sel-1/4", "Sel-1/2"])):
        e = np.sum([np.cumsum(y[g][np.argsort(r[j][g], kind="stable")])[k - 1] for k, g in zip(n, gr)], axis=0)
        ax.plot(100 * FRAC, 100 * e / tot, color=col, lw=1.7, label=lab)
    e = np.sum([np.cumsum(es[g][np.argsort(check[g], kind="stable")])[k - 1] for k, g in zip(n, gr)], axis=0)
    ax.plot(100 * FRAC, 100 * e / tot, color=RULE["slope"], lw=1.9, label="Slope rule with check")
    if not per_checkpoint:
        ax.plot(100 * (check < 1).mean(), 100 * es[check < 1].mean(), "o", color=RULE["slope"], mfc="white", mew=1.4, ms=5, zorder=8)
    ax.plot(100, 100 * es.mean(), marker="*", color=RULE["slope"], ms=10, clip_on=False, zorder=9)


def locked_check(ax, d, second_order):
    """Risk against coverage of the slope rule in a locked test of the check, with the criterion that was fixed beforehand."""
    e, k = midray.wrong(d.M1, d), np.floor(FRAC * len(d)).astype(int)
    check, size = midray.CHECKS["one"][1](d).to_numpy(), -d.M1.abs().to_numpy()
    kept = int((check < 1).sum())
    ax.fill_between([200 / 3, 100], 0, 2, color="#D3ECE6", lw=0)
    curves = [(e, size, RULE["local_GGN"], "-"), (e, check, RULE["slope"], "-")]
    if second_order:
        curves.insert(0, (midray.wrong(d.L0, d), (d.H0.abs() / (2 * d.L0.abs())).to_numpy(), RULE["local_Hessian"], (0, (4, 1.5))))
    for v, score, col, ls in curves:
        ax.plot(100 * FRAC, 100 * np.cumsum(v[np.argsort(score, kind="stable")])[k - 1] / k, color=col, ls=ls, lw=1.8)
    for score, col in ((size, RULE["local_GGN"]), (check, RULE["slope"])):
        ax.plot(100 * kept / len(d), 100 * e[np.argsort(score, kind="stable")[:kept]].mean(), "o", color=col, mfc="white", mew=1.4, ms=5, zorder=8)
    ax.plot(100, 100 * e.mean(), marker="*", color=RULE["slope"], ms=10, clip_on=False, zorder=9)
    ax.text(99, .4, "criterion", color=RULE["slope"], fontsize=7.5, ha="right", va="bottom")


def figure5():
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4), sharey=True)
    fig.subplots_adjust(left=.052, right=.984, top=.885, bottom=.17, wspace=.12)
    frozen_selectors(axes[0], False)
    axes[0].legend(loc="upper left", ncol=1, handlelength=1.8, labelspacing=.25)
    axes[0].text(99.4, 6.2, "limit", color="#5A5A5A", fontsize=7.5, ha="right", va="center")
    locked_check(axes[1], midray.load()["11/E4"], True)
    axes[1].text(61, 10.1, "slope rule,\nlargest slopes kept", color="#5E5E5E", fontsize=7.5, ha="left", va="bottom")
    axes[1].text(51.2, 5.3, "clean slope,\nscore of Zhang\nand Wang", color="#8C6100", fontsize=7.5, ha="left", va="bottom")
    d = later18.load()
    locked_check(axes[2], d, False)
    d = d[d.model.isin(later18.OWN_D)]
    e, check, k = midray.wrong(d.M1, d), midray.CHECKS["one"][1](d).to_numpy(), np.floor(FRAC * len(d)).astype(int)
    axes[2].plot(100 * FRAC, 100 * np.cumsum(e[np.argsort(check, kind="stable")])[k - 1] / k, color=RULE["slope"], lw=1.1, ls=(0, (3, 1.5)))
    axes[2].plot(100 * (check < 1).mean(), 100 * e[check < 1].mean(), "o", color=RULE["slope"], mfc="white", mew=1.1, ms=4, zorder=8)
    axes[2].text(51.5, 8.0, "slope rule,\nlargest slopes kept", color="#5E5E5E", fontsize=7.5, ha="left", va="bottom")
    axes[2].text(82.5, 10.6, "our DeiT-B\nmodels only", color=RULE["slope"], fontsize=7.5, ha="right", va="bottom")
    axes[0].set_ylabel("Wrong among kept (%)", labelpad=2)
    for i, (ax, title) in enumerate(zip(axes, ("6 checkpoints, E4: frozen selectors", "11 checkpoints, E4: locked test", "18 checkpoints, E5: locked test"))):
        ax.set_title(title)
        ax.set_xlim(50, 100)
        ax.set_ylim(0, 15.5)
        ax.set_yticks([0, 5, 10, 15])
        ax.set_xlabel("Coverage (%)", labelpad=2)
        letter(ax, "abc"[i], dx=-22 if i == 0 else -10, dy=4)
    return fig


def figure_s2(W):
    """Weight rays from a sixteenth of the full targets to the full ones: the test gives the points up to 1/4, its follow-up those from 1/4 on."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.45, 2.35), gridspec_kw={"width_ratios": [1.12, 1]})
    fig.subplots_adjust(left=.152, right=.985, top=.885, bottom=.18, wspace=.36)
    for g, m in (("qkv", "o"), ("mlp", "s")):
        for which in ("quarter", "full"):
            r = [v for v in W["between"][g]["curve"] if v["rays"] == which]
            for k in ("local_GGN", "slope"):
                for ax, v in ((a, "median_abs_error"), (b, "wrong")):
                    ax.plot([q["part"] for q in r], [q[k + "_" + v] for q in r], color=RULE[k], marker=m, ms=3.4, lw=1.2, mfc="white" if g == "mlp" else RULE[k], clip_on=False)
    x = np.array([1 / 16, 1])
    a.plot(x, 1.25e-5 * (x * 16) ** 2, color="#3A3A3A", lw=.7, ls=":")
    a.plot(x, 6.5e-9 * (x * 16) ** 3, color="#3A3A3A", lw=.7, ls=":")
    a.text(.19, 3.3e-4, r"$\lambda^2$", fontsize=7.5, ha="center", color="#3A3A3A")
    a.text(.42, 3.4e-7, r"$\lambda^3$", fontsize=7.5, ha="center", color="#3A3A3A")
    a.set_yscale("log")
    a.set_ylim(2.5e-9, 6e-3)
    a.set_yticks([1e-8, 1e-6, 1e-4])
    a.set_ylabel("Median error (CE)", labelpad=2)
    a.set_title("Size of the error")
    a.legend([Line2D([], [], color="#3A3A3A", marker="o", ls="none", ms=3.4), Line2D([], [], color="#3A3A3A", marker="s", ls="none", ms=3.4, mfc="white")], ["QKV", "MLP"], loc="lower right", handletextpad=.1, labelspacing=.15, borderaxespad=0, fontsize=7)
    b.set_ylim(0, 8.6)
    b.set_yticks([0, 2, 4, 6, 8])
    b.set_ylabel("Wrong ordering (%)", labelpad=1)
    b.set_title("Its consequence")
    b.legend([Line2D([], [], color=RULE[k], lw=1.6) for k in ("local_GGN", "slope")], ["GGN at 0", "slope at $\\lambda/2$"], loc="upper left", bbox_to_anchor=(.02, 1.01), handlelength=.9, handletextpad=.4, labelspacing=.15, borderaxespad=0, fontsize=7)
    for ax, s, dx in ((a, "a", -32), (b, "b", -20)):
        ax.set_xscale("log", base=2)
        ax.set_xlim(.054, 1.17)
        ax.set_xticks([1 / 16, 1 / 8, 1 / 4, 1 / 2, 1])
        ax.set_xticklabels(["1/16", "1/8", "1/4", "1/2", "1"])
        ax.minorticks_off()
        ax.set_xlabel("Fraction $\\lambda$ of the target", labelpad=2)
        letter(ax, s, dx=dx, dy=4)
    return fig


def main():
    mpl.rcParams.update(STYLE)
    OUT.mkdir(exist_ok=True)
    N, L, W = (json.loads((HERE / (k + "_numbers.json")).read_text()) for k in ("midray", "later18", "weights12"))
    figs = {"fig1_midray": figure1(N, L), "fig2_residual": figure2(), "fig3_radius": figure3(N), "fig4_checkpoints": figure4(), "fig5_selection": figure5(), "figS2_weights": figure_s2(W)}
    for k, f in figs.items():
        f.savefig(OUT / (k + ".pdf"))
    return figs


if __name__ == "__main__":
    main()
