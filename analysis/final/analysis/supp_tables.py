"""Write the data tables of the supplement as LaTeX rows into tables/ next to this file.  Run midray.py, later18.py, weights12.py and parts12.py first, then: python supp_tables.py"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import later18  # noqa: E402
import midray  # noqa: E402

OUT = HERE / "tables"
PANELS = ["11/E2", "11/E3", "11/E4", "ext/E2", "new/E4"]
LONG = {"11/E2": "11 checkpoints, E2", "11/E3": "11 checkpoints, E3", "11/E4": "11 checkpoints, E4", "ext/E2": "6 checkpoints, E2", "new/E4": "6 checkpoints, E4"}


def num(v, d=2):
    return ("$-$" if round(v, d) < 0 else "") + "%.*f" % (d, abs(v))


def ci(v, d=2):
    return "%s [%s, %s]" % tuple(num(x, d) for x in v)


def write(name, rows):
    text = "\n".join(r if r.startswith("\\") else r + r"\\" for r in rows) + "\n"
    (OUT / (name + ".tex")).write_text(text)
    return text


def sci(v):
    m, e = ("%.2e" % v).split("e")
    return r"$%s\times10^{%d}$" % (m, int(e))


def parts():
    """Shares of the parts of a change: all rules, and the 12 checkpoints (fifth and sixth locked test)."""
    S = json.loads((HERE / "parts12_numbers.json").read_text())
    seven, E = S["rays"], S["edits"]
    order = [(g, None) for g in ("qkv", "mlp")] + [(g, e) for e in ("q4", "p20") for g in ("qkv", "mlp")]
    head = lambda s, k: r"\multicolumn{%d}{@{}l}{\emph{%s}}" % (k, s) + r"\\"
    cells = lambda table, r, d: " & ".join(ci(t[r], d) if t and r in t else "--" for t in table)
    names = {"start": "Gradient at 0", "GGN": "Local GGN", "Hessian": "Local Hessian", "m1": r"\textbf{Gradient at $1/2$}", "m2": "Gradients at $1/4$ and $3/4$", "m4": "Gradients at $1/8$, $3/8$, $5/8$, $7/8$", "k2": "Mean over $t=k/2$", "k4": "Mean over $t=k/4$", "k5": "Mean over $t=k/5$",
             "k8": "Mean over $t=k/8$", "k16": "Mean over $t=k/16$", "end": "Gradient at 1", "exact": "Measured shares", "LCA": "Gradients at $0$, $1/2$, $1$ (LCA)", "m1c": "Gradients at $1/4$, $1/2$, $3/4$ ($m_1+c$)"}
    more = lambda key: [seven[g][key] if e is None else {**E[g + "/" + e][key], **E[g + "/" + e]["further rules"][key]} for g, e in order]          # with the rules that no plan contains
    t = more("median_error")
    rows = [head(r"Error of the shares of the 12 blocks (\%), median", 7)] + ["%s & %s" % (names[r], cells(t, r, 2)) for r in ("start", "GGN", "Hessian", "m1", "end", "m2", "m1c", "LCA", "m4", "k2", "k4", "k5", "k8", "k16")]
    t = [None if e is None else E[g + "/" + e]["median_error_units"] for g, e in order]
    rows += [r"\midrule", head(r"The same for single attention heads (QKV) and hidden neurons (MLP)", 7)] + ["%s & %s" % (names[r], cells(t, r, 2)) for r in ("start", "GGN", "Hessian", "m1", "m2", "k5")]
    t = [seven[g]["largest_block_named"] if e is None else E[g + "/" + e]["largest_block_named"] for g, e in order]
    rows += [r"\midrule", head(r"The block with the largest share is named correctly (\%)", 7)] + ["%s & %s" % (names[r], cells(t, r, 1)) for r in ("start", "GGN", "Hessian", "m1", "m2")]
    own = [seven[g]["own_estimate_below_10"] if e is None else {"share_of_cases": E[g + "/" + e]["own_error_estimate_below_10"]["share_of_cases"], "error_above_10_among_them": E[g + "/" + e]["own_error_estimate_below_10"]["error_of_m1_above_10_among_them"],
                                                                "error_above_10_in_all": E[g + "/" + e]["own_error_estimate_below_10"]["error_of_m1_above_10_in_all"]} for g, e in order]
    rows += [r"\midrule", head(r"Step halving for the gradient at $1/2$ (\%)", 7)] + ["%s & %s" % (n, cells(own, r, 1)) for r, n in (("share_of_cases", r"Estimated error below 10\%"), ("error_above_10_among_them", r"True error above 10\% among these"), ("error_above_10_in_all", r"True error above 10\% in all cases"))]
    again = lambda key: [None if e is None else {**E[g + "/" + e]["restoring_one_block"][key], **E[g + "/" + e]["restoring, further"][key]} for g, e in order]
    t = again("rank_correlation")
    rows += [r"\midrule", head("Rank correlation with the fall of the loss when one block is restored, mean over images", 7)] + ["%s & %s" % (names[r], cells(t, r, 2)) for r in ("start", "GGN", "Hessian", "m1", "end", "k2", "m2", "k5", "exact")]
    t = again("best_block_named")
    rows += [r"\midrule", head(r"The best block to restore is named correctly (\%)", 7)] + ["%s & %s" % (names[r], cells(t, r, 1)) for r in ("GGN", "m1", "end", "k2", "k5")]
    write("parts_rules", [r + r"\\" if r.startswith(r"\textbf") else r for r in rows])
    # what the plan of the sixth test asks for in addition: one block for the whole model, and the 5% of heads or neurons with the largest shares
    q = [E[g + "/" + e] for e in ("q4", "p20") for g in ("qkv", "mlp")]
    one = lambda r, k, f: [f % ({**x["one_block_for_the_model"], **x["restoring, further"]["one_block_for_the_model"]}[r][k] * (100 if k == "part_of_the_best_drop" else 1)) for x in q]
    rows = [" & ".join([names[r], *one(r, "rank_correlation", "%.2f"), *one(r, "best_block_named_on", "%d"), *one(r, "part_of_the_best_drop", "%.0f"), *("%.1f" % x["top_5_percent_of_units_found"][r] if r in x["top_5_percent_of_units_found"] else "--" for x in q)]) for r in ("start", "GGN", "Hessian", "m1", "end", "k2", "m2", "k5", "exact")]
    write("parts_use", [r + r"\\" if r.startswith(r"\textbf") else r for r in rows])
    by, rows = pd.read_csv(HERE / "parts12_by_checkpoint.csv"), []
    for change, title, key in (("S1 and Full", "S1 and Full at the full targets, 4,096 cases each", None), ("q4", "Rounding to four bits, 256 cases each", "q4"), ("p20", r"Removal of the smallest 20\%, 256 cases each", "p20")):
        rows += ([r"\midrule"] if rows else []) + [head(title, 17)]
        x = by[by.change == change]
        for m in x.checkpoint.unique():
            r = [x[(x.checkpoint == m) & (x.group == g)].iloc[0] for g in ("qkv", "mlp")]
            rows.append(" & ".join([m, *(v for q in r for v in (("%.1f" % (100 * q.relative_size), num(1e3 * q.mean_loss_change, 0)) if key else ("", "")) + (str(int(q.unresolved)),) + tuple("%.1f" % q[k] if k != "m1" else "%.2f" % q[k] for k in ("GGN", "Hessian", "m1")) + (("%.2f" % q.restoring_GGN, "%.2f" % q.restoring_m1) if key else ("", "")))]))
        t = [seven[g]["median_error"] if key is None else E[g + "/" + key]["median_error"] for g in ("qkv", "mlp")]
        c = [None if key is None else E[g + "/" + key]["restoring_one_block"]["rank_correlation"] for g in ("qkv", "mlp")]
        u = [seven[g]["unresolved"] if key is None else E[g + "/" + key]["unresolved"] for g in ("qkv", "mlp")]
        rows.append(" & ".join(["All cases", *(v for a, b, n in zip(t, c, u) for v in ("", "", str(n), "%.1f" % a["GGN"][0], "%.1f" % a["Hessian"][0], "%.2f" % a["m1"][0]) + (("%.2f" % b["GGN"][0], "%.2f" % b["m1"][0]) if b else ("", "")))]))
    write("parts_checkpoint", rows)


def main():
    OUT.mkdir(exist_ok=True)
    parts()
    N, L, W = (json.loads((HERE / (k + "_numbers.json")).read_text()) for k in ("midray", "later18", "weights12"))
    P, late = midray.load(), later18.load()
    cand = json.loads((HERE.parent / "E4/candidate.json").read_text())
    sel = [cand["p6"]["P0_D%d" % i] for i in range(4)]
    train = set(cand["train_images"])
    facts = {}

    # registry and rays
    reg = list(csv.DictReader(open(HERE.parent / "data/registry.csv")))
    rows, rays = [], []
    for g in ("11 checkpoints", "6 checkpoints, E2", "6 checkpoints, E4"):
        for x in (x for x in reg if x["panel"] == g):
            ev = {"identifier only": "name only", "digest recorded": "\\texttt{%s}" % x["weights_sha256"][:12], **dict.fromkeys(("digest equals the published file", "first 12 digits equal the published ones"), "\\texttt{%s}$^*$" % x["weights_sha256"][:12])}[x["weights_evidence"]]
            ident = x["identifier"]
            ident = "\\texttt{%s}" % ident.replace("_", "\\_") if "_" in ident else ident
            rows.append(" & ".join([x["name"], ident, x["perturbed"], "{:,}".format(int(x["dimension"])), ev]))
            f = lambda k: "%.3g" % float(x[k]) if float(x[k]) < 100 else "%.0f" % float(x[k])
            v = lambda k: num(1e3 * float(x[k]), 2) if x[k] else "--"
            rays.append(" & ".join([x["name"], *(f(k) for k in ("norm_S1_raw", "norm_Full_raw", "norm_S1_centered", "norm_Full_centered")), *(v(k) for k in ("dev_S1_raw", "dev_Full_raw", "dev_S1_centered", "dev_Full_centered"))]))
        rows.append("\\midrule")
        if g != "6 checkpoints, E4":
            rays.append("\\midrule")
    settled = []
    for x in csv.DictReader(open(HERE.parent / "data/registry_later18.csv")):
        rows.append(" & ".join([x["name"], "\\texttt{%s}" % x["identifier"].split("/")[1].replace("_", "\\_"), x["perturbed"], "{:,}".format(int(x["dimension"])), "\\texttt{%s}$^*$" % x["weights_sha256"][:12]]))
        if x["name"] in ("Swin-B-RoPE", "Own DeiT-B, seed 6"):
            rows.append("\\midrule")
        if x["full_ray_settled"] == "no":
            settled.append((x["name"], 100 * float(x["last_relative_change_of_displacement"])))
    facts["later Full rays that had not settled, last change of the displacement in percent"] = settled
    write("registry", rows)
    write("rays", rays)

    # every rule of the main table with its interval
    rows = []
    for key, lab in (("full", "Always Full"), ("tangent", "Clean slope"), ("local_GGN", "Local GGN"), ("local_Hessian", "Local Hessian"), ("integrated_GGN", "Integrated GGN, resolved"), ("half_loss", "Loss at 1/2"), ("slope", "Slope at 1/2, $m_1$"),
                     ("half_Hessian", "Quadratic model at 1/2"), ("two", "Two slopes, $m_2$"), ("flip", "Reversal by Sel-1/2")):
        v = {p: N["check"][p]["constant"]["error"] if key == "full" else N["check"][p]["estimates"]["two"]["error"] if key == "two" else N["selection"][p]["Sel3"]["flip_error"] if key == "flip" else N["panels"][p]["rules"][key]["error"] for p in PANELS}
        rows.append(" & ".join([lab, *(ci(v[p]) for p in PANELS)]))
    rows.append(r"\midrule")
    for lab, f in (("Slope minus local GGN", lambda p: N["panels"][p]["minus_local_GGN"]["slope"]), ("Slope minus local Hessian", lambda p: N["panels"][p]["slope_minus_local_Hessian"]),
                   ("Slope minus integrated GGN, resolved", lambda p: N["panels"][p]["slope_minus_integrated_GGN_resolved"]), ("Two slopes minus one", lambda p: N["check"][p]["differences"]["two_minus_one"])):
        rows.append(" & ".join([lab, *(ci(f(p)) for p in PANELS)]))
    write("rules", rows)

    # errors by checkpoint, with the grid the reference integrals needed
    t = pd.read_csv(HERE / "by_checkpoint.csv")
    grid = {p: {m: int(np.median(d.max_n if p == "new/E4" else np.maximum(d.n_S1, d.n_Full))) for m, d in P[p].groupby("name")} for p in PANELS}
    rows = []
    for p in PANELS:
        rows.append(r"\multicolumn{10}{@{}l}{\emph{%s}}\\" % LONG[p])
        for _, r in t[t.panel == p].iterrows():
            e = lambda k, n: "%.1f" % (100 * r[k] / n)
            rows.append(" & ".join([r.checkpoint, "{:,}".format(r.comparisons), str(r.comparisons - r.resolved), "{:,}".format(grid[p][r.checkpoint]), e("better_constant", r.comparisons),
                                    e("local_GGN", r.comparisons), e("local_Hessian", r.comparisons), e("integrated_GGN_resolved", r.resolved), e("slope", r.comparisons), e("flip", r.comparisons)]))
        if p != "new/E4":
            rows.append(r"\midrule")
    write("by_checkpoint", rows)
    facts["grid"] = grid

    # position of the slope
    rows = []
    for x in (0, .125, .25, .375, .5, .625, .75, .875, 1):
        c = [{0: "0", .125: "1/8", .25: "1/4", .375: "3/8", .5: "1/2", .625: "5/8", .75: "3/4", .875: "7/8", 1: "1"}[x]]
        for p in PANELS:
            v = {float(k): w for k, w in N["position"][p].items()}.get(float(x))
            c.append(ci(v) if v else "--")
        rows.append(" & ".join(c))
    write("position", rows)

    # shortened rays
    rows = []
    for p in PANELS:
        R = N["radius"][p]
        rows.append(r"\multicolumn{6}{@{}l}{\emph{%s}}\\" % LONG[p])
        for k, lab in (("local_GGN", "Local GGN"), ("local_Hessian", "Local Hessian"), ("slope", r"Slope at $\lambda/2$")):
            for what, form in (("median_abs_error", sci), ("wrong", lambda v: "%.2f" % v)):
                c = [form(R[s][k][what]) if s in R else "--" for s in ("0.125", "0.25", "0.5", "1")]
                rows.append(" & ".join([lab + (", median error (CE)" if what != "wrong" else ", wrong (\\%)"), *c, "%.2f" % R["exponent"][k] if what != "wrong" else ""]))
        rows.append(r"\midrule")
    R = L["radius"]
    rows.append(r"\multicolumn{6}{@{}l}{\emph{18 checkpoints, E5}}\\")
    for k, lab in (("local_GGN", "Local GGN"), ("slope", r"Slope at $\lambda/2$")):
        for what, form in (("median_abs_error", sci), ("wrong", lambda v: "%.2f" % v)):
            c = [form(R[s][k][what]) if s in R and k in R[s] else "--" for s in ("0.125", "0.25", "0.5", "1")]
            rows.append(" & ".join([lab + (", median error (CE)" if what != "wrong" else ", wrong (\\%)"), *c, "%.2f" % R["exponent"][k] if what != "wrong" else ""]))
    write("radius", rows)

    # size of the difference and calibration
    rows = []
    for p in PANELS + ["later/E5"]:
        S, C = (L["size"], L["calibration"]) if p == "later/E5" else (N["size"][p], N["calibration"][p])
        for k, lab in (("local_GGN", "Local GGN"), ("slope", "Slope at 1/2")):
            rows.append(" & ".join([LONG.get(p, "18 checkpoints, E5") if k == "local_GGN" else "", lab, *("%.2f" % S[c][k] for c in ("0", "0.0001", "0.001", "0.01")), *("%.2f" % C[c][k] for c in ("raw", "centered"))]))
        rows.append(" & ".join(["", "\\emph{comparisons}", *("{:,}".format(S[c]["n"]) for c in ("0", "0.0001", "0.001", "0.01")), *(["{:,}".format(S["0"]["n"] // 2)] * 2)]))
        if p != "later/E5":
            rows.append(r"\midrule")
    write("size", rows)

    # residual, integration, recalibration
    rows = []
    for p in PANELS:
        r, i = N["residual"][p], N["integration"][p]
        a, b = (np.array(list(r[k].values())) for k in ("spearman_CE_absB", "spearman_CE_B"))
        rows.append(" & ".join([LONG[p], str(i["corrected"]), str(i["introduced"]), "%.0f\\%%" % (100 * i["wrong_in_both"] / i["local_wrong"]), "%.0f" % r["median_absB_over_absV"], "%.1f\\%%" % r["sign_R0_differs_from_B"], "%.1f\\%%" % r["sign_R_half_differs_from_B"],
                                "%.2f (%.2f to %.2f)" % (np.median(a), a.min(), a.max()), "%s to %s" % (num(b.min()), num(b.max()))]))
        facts["residual " + p] = [float(np.median(a)), float(a.min()), float(a.max()), float(b.min()), float(b.max())]
    write("residual", rows)
    rows = []
    for p in PANELS:
        r = N["recalibration"][p]
        rows.append(" & ".join([LONG[p], "{:,}".format(r["pairs"]), "{:,}".format(r["label_changes"]), ci(r["share"]), str(r["only_P"]), "{:,}".format(r["only_d"]), str(r["both"]), str(r["raw_only_reversed"]), str(r["centered_only_reversed"])]))
    write("recalibration", rows)

    # leave one checkpoint out; comparisons whose integrals did not resolve
    rows, un = [], []
    for p in PANELS:
        d = P[p]
        e0, e1, eh = (midray.wrong(v, d) for v in (d.P0, d.L3, d.PH))
        v = {m: (100 * (e1 - e0)[(d.name != m).to_numpy()].mean(), 100 * (e1 - eh)[(d.name != m).to_numpy()].mean()) for m in d.name.unique()}
        a, b = sorted(v, key=lambda m: v[m][0]), sorted(v, key=lambda m: v[m][1])
        rows.append(" & ".join([LONG[p], num(100 * (e1 - e0).mean()), "%s (%s)" % (num(v[a[-1]][0]), a[-1]), "%s (%s)" % (num(v[a[0]][0]), a[0]), num(100 * (e1 - eh).mean()), "%s (%s)" % (num(v[b[-1]][1]), b[-1]), "%s (%s)" % (num(v[b[0]][1]), b[0])]))
        q = (d.status != "PASS").to_numpy()
        un.append((p, int(q.sum()), int(e0[q].sum()), int(e1[q].sum()), float(100 * e0[~q].mean()), float(100 * e1[~q].mean())))
    write("leaveout", rows)
    facts["unresolved: n, local GGN wrong, slope wrong, resolved rates"] = un

    # two and three slopes, and the check by step halving
    C, rows = {**N["check"], "later/E5": L["several_slopes"]}, []
    lab = {"one": r"$m_1$", "two": r"$m_2$", "three": r"$m_1+c$", "far": r"$m_3$"}
    for p in PANELS + ["later/E5"]:
        first = True
        for k in ("one", "two", "three", "far"):
            if k not in C[p]["estimates"]:
                continue
            v, w = C[p]["estimates"][k], C[p]["kept"].get(k)
            b = [ci(w["coverage"], 1), ci(w["risk"]), "%.2f" % w["bounds"]["pooled"][1], "%.2f" % w["bounds"]["mean"][0], "%.2f" % w["bounds"]["mean"][1], "%.1f" % w["EAURC_x1000"]] if w else ["--"] * 6
            rows.append(" & ".join([LONG.get(p, "18 checkpoints, E5") if first else "", lab[k], ci(v["error"]), *b]))
            first = False
        if p != "later/E5":
            rows.append(r"\midrule")
    write("check_variants", rows)
    T, F5, rows = N["trained_checks"], L["fitted"], []
    five = {"wrong, largest margins": "largest margins", "wrong, three slopes": "fitted, three slopes", "wrong, check": "check"}
    for name, key in (("Dropped at random", None), (r"Large $|m_1|$", "wrong, largest margins"), ("Fitted, features of Sel-1/2 (21)", "wrong, features of Sel-1/2"), ("Fitted, three slopes (7)", "wrong, three slopes"), ("Check, no fit", "wrong, check")):
        rows.append(" & ".join([name, *("{:,.0f}".format(T[p]["kept"] * midray.wrong(d.M1, d).mean()) if key is None else "{:,}".format(T[p][key]) for p in PANELS for d in [P[p][~P[p].path.isin(train)]]), "{:,.0f}".format(F5["at random"]) if key is None else "{:,}".format(F5[five[key]]) if key in five else "--"]))
    rows += [r"\midrule", " & ".join(["Comparisons kept", *("{:,} of {:,}".format(T[p]["kept"], T[p]["comparisons"]) for p in PANELS), "{:,} of {:,}".format(F5["kept"], len(late))])]
    write("check_scores", rows)
    t, rows = pd.concat([pd.read_csv(HERE / "check_by_checkpoint.csv"), pd.read_csv(HERE / "later18_check_by_checkpoint.csv")]), []
    for p in PANELS + ["later/E5"]:
        rows.append(r"\multicolumn{13}{@{}l}{\emph{%s}}\\" % LONG.get(p, "18 checkpoints, E5"))
        for m in t[t.panel == p].checkpoint.unique():
            c = [m]
            for k in ("one", "two", "far"):
                q = t[(t.panel == p) & (t.checkpoint == m) & (t.check == k)]
                c += ["--"] * 4 if q.empty else ["%.1f" % (100 * q.wrong_all.iloc[0] / q.comparisons.iloc[0]), "%.1f" % (100 * q.kept.iloc[0] / q.comparisons.iloc[0]), str(q.wrong_kept.iloc[0]), "%.2f" % (100 * q.wrong_kept.iloc[0] / q.kept.iloc[0])]
            rows.append(" & ".join(c))
        if p != "later/E5":
            rows.append(r"\midrule")
    write("check_checkpoint", rows)

    # the third locked test: every rule for the panel, its subsets and its families, and the errors by checkpoint
    g = [L["groups"][k] for k in ("all", "without two", "without three", "public", "own DeiT-B", "own Swin-B")]
    line = lambda name, f: " & ".join([name, *(f(x) for x in g)])
    ci3 = lambda v: ci(v, 1 if abs(v[0]) >= 10 else 2)          # keeps the table within the page
    less = lambda v: ci3([-v[0], -v[2], -v[1]])
    head = lambda name: r"\multicolumn{7}{@{}l}{\emph{%s}}\\" % name
    names = (("always Full", "Always Full"), ("clean slope", "Clean slope"), ("local GGN", "Local GGN"), ("integrated GGN, estimate", "Integrated GGN, estimate"), ("loss at 1/2", "Loss at 1/2"), ("slope at 1/4", "Slope at 1/4"), ("one slope", "Slope at 1/2, $m_1$"), ("slope at 3/4", "Slope at 3/4"), ("two slopes", "Two slopes, $m_2$"), ("m1 + c", "$m_1+c$"))
    rows = [head("Misordered (\\%)")] + [line(b, lambda x: ci3(x["errors"][a])) for a, b in names]
    rows += [r"\midrule", head("Differences (pp)"), line("Local GGN minus $m_1$", lambda x: less(x["slope_minus_GGN"])), line("$m_1$ minus $m_2$", lambda x: less(x["two_minus_one"]))]
    rows += [r"\midrule", head("Ordering by $m_1$, kept if $|c|<|m_1|$ (\\%)"), line("Kept", lambda x: ci3(x["kept"])), line("Wrong among kept", lambda x: ci3(x["risk"])), line("{}\\quad upper bound", lambda x: "%.2f" % x["bounds"]["pooled"][1]), line("{}\\quad mean (bound)", lambda x: "%.2f (%.2f)" % tuple(x["bounds"]["mean"]))]
    rows += [r"\midrule", head("The same, with every checkpoint rejected on which fewer than half are kept"), line("Checkpoints rejected", lambda x: str(len(x["guard"]["rejected"]))), line("Kept", lambda x: ci3(x["guard"]["kept"])), line("Wrong among kept", lambda x: ci3(x["guard"]["risk"])),
             line("{}\\quad upper bound", lambda x: "%.2f" % x["guard"]["bounds"]["pooled"][1]), line("{}\\quad mean (bound)", lambda x: "%.2f (%.2f)" % tuple(x["guard"]["bounds"]["mean"]))]
    write("later_rules", rows)
    t, rows = pd.read_csv(HERE / "later18_by_checkpoint.csv"), []
    for _, r in t.iterrows():
        rows.append(" & ".join([r.checkpoint, *("%.1f" % (100 * r[k] / r.comparisons) for k in ("better_constant", "local_GGN", "integrated_GGN_estimate", "slope_quarter", "slope", "slope_three_quarters", "two_slopes")), *(num(1e3 * r[k], 1) for k in ("S1_raw", "Full_raw", "S1_centered", "Full_centered"))]))
        if r.checkpoint in ("Swin-B-RoPE", "Own DeiT-B, seed 6"):
            rows.append(r"\midrule")
    write("later_checkpoint", rows)

    # the fourth locked test and its follow-up: every rule for both groups of weights and both sizes, errors by checkpoint, and the size of the changes
    LOCK = [json.loads((HERE.parent / "locked_test/E6" / f).read_text()) for f in ("e5b_result.json", "e5b_full_result.json")]
    g = [q["groups"][k] for k in ("qkv", "mlp") for q in (W, W["full"])]
    lock = [q[k] for k in ("qkv", "mlp") for q in LOCK]
    line = lambda name, f, x=g: " & ".join([name, *(f(v) for v in x)])
    head = lambda name, n=5: r"\multicolumn{%d}{@{}l}{\emph{%s}}\\" % (n, name)
    less = lambda v: ci([-v[0], -v[2], -v[1]])
    names = (("always Full", "Always Full"), ("clean slope", "Clean slope"), ("local GGN", "Local GGN"), ("integrated GGN, estimate", "Integrated GGN, estimate"), ("loss at 1/2", "Loss at 1/2"), ("slope at 1/4", "Slope at 1/4"), ("one slope", "Slope at 1/2, $m_1$"), ("slope at 3/4", "Slope at 3/4"), ("two slopes", "Two slopes, $m_2$"), ("m1 + c", "$m_1+c$"), ("outer slopes", "Outer slopes, $m_3$"))
    rows = [head("Misordered (\\%)")] + [line(b, lambda x: ci(x["errors"][a])) for a, b in names]
    rows += [r"\midrule", head("Differences (pp)"), line("Local GGN minus $m_1$", lambda x: less(x["slope_minus_GGN"])), line("$m_1$ minus $m_2$", lambda x: less(x["two_minus_one"])), line("$m_2$ minus $m_3$", lambda x: less(x["outer_minus_two"]))]
    rows += [r"\midrule", head("Ordering by $m_1$, kept if $|c|<|m_1|$ (\\%)"), line("Kept", lambda x: ci(x["kept"])), line("Wrong among kept", lambda x: ci(x["risk"])), line("{}\\quad upper bound", lambda x: "%.2f" % x["bounds"]["pooled"][1])]
    rows += [r"\midrule", head("Calibration by layer outputs / by class logits (\\%)")] + [line(b, lambda x: "%.2f / %.2f" % tuple(x["calibration"][c][a] for c in ("layer", "output"))) for a, b in (("local_GGN", "Local GGN"), ("slope", "$m_1$"), ("two_slopes", "$m_2$"), ("kept", "Kept"))]
    rows += [r"\midrule", head("Comparisons with $|d|>10^{-3}$ CE (\\%)"), line("Share of all", lambda x: "%.1f" % (100 * x["size"]["0.001"]["n"] / x["comparisons"]))] + [line(b, lambda x: "%.2f" % x["size"]["0.001"][a]) for a, b in (("local_GGN", "Local GGN"), ("slope", "$m_1$"))]
    first = {"beit_base": "BEiT-B", "swinv2_tiny": "Swin V2-T"}
    rows += [r"\midrule", head("Local GGN minus $m_1$ in parts of the panel (pp)"), line("Calibration by layer outputs", lambda x: "%.2f" % -x["main"]["primary"]["by_calibration"]["layer"], lock), line("Calibration by class logits", lambda x: "%.2f" % -x["main"]["primary"]["by_calibration"]["output"], lock),
             line("Smallest without one checkpoint", lambda x: "%.2f (%s)" % (-x["main"]["primary"]["largest_p_without_one_model"]["mean"], first[x["main"]["primary"]["largest_p_without_one_model"]["without"]]), lock), line("Without BEiT-B and Swin V2-T", lambda x: "%.2f" % -x["without_BEiT-B_and_Swin_V2-T"]["primary"]["mean_over_models"], lock),
             line("Checkpoints resampled as well", lambda x: "[%.2f, %.2f]" % tuple(-x["main"]["primary"]["two-way"][i] for i in (1, 0)), lock)]
    write("weight_rules", rows)
    rows, rise = [], []
    pos = W["positional"]["by_checkpoint"]
    q = W["positional"]["mean"]
    for file, part, title in (("weights12_by_checkpoint.csv", "0.25", "A quarter of the targets, positional rays cut to a quarter"), ("weights12_full_by_checkpoint.csv", "1", "Full targets, whole positional rays")):
        t = pd.read_csv(HERE / file)
        if rows:
            rows.append(r"\midrule")
            rise.append(r"\midrule")
        rows.append(head(title, 15))
        rise.append(head(title.split(",")[0], 13))
        for m in pos:
            r = [t[(t.checkpoint == m) & (t.group == k)].iloc[0] for k in ("qkv", "mlp")]
            rows.append(" & ".join([m, *(v for x in r for v in ("%.1f" % (100 * x.better_constant / x.comparisons), *("%.2f" % (100 * x[k] / x.comparisons) for k in ("local_GGN", "one_slope", "two_slopes")), "%.1f" % (100 * x.kept / x.comparisons), str(x.wrong_kept))),
                                    "%.1f" % pos[m]["local_GGN"][part], "%.1f" % pos[m]["slope"][part] if pos[m]["slope"][part] is not None else "--"]))
            rise.append(" & ".join([m, *(v for x in r for v in (*(num(1e3 * x["E6_%s_%s" % (a, c)], 1) for c in ("layer", "output") for a in ("S1", "Full")), *(num(1e3 * x["A_Full_%s" % c], 1) for c in ("layer", "output"))))]))
        mean = [100 * t[t.group == k][c].sum() / t[t.group == k].comparisons.sum() for k in ("qkv", "mlp") for c in ("better_constant", "local_GGN", "one_slope", "two_slopes", "kept")]
        rows.append(" & ".join(["Mean", *(v for i in (0, 5) for v in ("%.1f" % mean[i], *("%.2f" % x for x in mean[i + 1:i + 4]), "%.1f" % mean[i + 4], "")), "%.1f" % q["local_GGN"][part], "%.1f" % q["slope"][part]]))
    write("weight_checkpoint", rows)
    count = "{:,}".format
    write("two_signs", [" & ".join(["%s, %s" % (name, part), *("%s (%s)" % (count(x[a]), count(x[a + ", both signs right"])) for a in ("local GGN wrong", "wrong")), count(x["kept"]), *(str(x["wrong among as many"][q]) for q in ("margin", "each", "no signs", "difference"))])
                        for size, part in (("quarter", "1/4"), ("full", "1")) for group, name in (("qkv", "QKV"), ("mlp", "MLP")) for x in [W["two signs"][size][group]]]
          + [r"\midrule", r"\multicolumn{8}{@{}l}{\itshape As many kept on every checkpoint}\\"]
          + [" & ".join([name + ", 1", "", "", count(x["kept"]), *(str(x["as many on every checkpoint"][q]["wrong"]) for q in ("margin", "each", "no signs")), str(x["wrong among as many"]["difference"])]) for group, name in (("qkv", "QKV"), ("mlp", "MLP")) for x in [W["two signs"]["full"][group]]])
    write("weight_rise", rise)

    # the correction and the score of Zhang and Wang
    Z = N["second_order_steps"]
    cell = lambda f: " & ".join(f(Z[p], C[p]["kept"]["one"]) for p in PANELS)
    err = lambda k: cell(lambda z, c: ci(z["error"][k]) if k in z["error"] else "--")
    med = lambda k: cell(lambda z, c: sci(z["median_abs_error"][k]) if k in z["median_abs_error"] else "--")
    rows = [r"\multicolumn{6}{@{}l}{\emph{Misordered (\%)}}\\", "One step (local Hessian): 1 slope, 1 HVP & " + err("one"), "Two steps: 2 slopes, 2 HVPs & " + err("two"), "$m_1$: 1 slope & " + err("m1"),
            "Two steps minus $m_1$ (pp) & " + cell(lambda z, c: ci(z["two_minus_m1"])), "Four steps: 4 slopes, 4 HVPs & " + err("four"), "$m_2$: 2 slopes & " + err("m2"),
            "Four steps minus $m_2$ (pp) & " + cell(lambda z, c: ci(z["four_minus_m2"]) if "four_minus_m2" in z else "--"), r"\midrule", r"\multicolumn{6}{@{}l}{\emph{Median absolute error (CE)}}\\"]
    rows += [lab + " & " + med(k) for k, lab in (("one", "One step"), ("two", "Two steps"), ("m1", "$m_1$"), ("four", "Four steps"), ("m2", "$m_2$"))]
    rows += [r"\midrule", r"\multicolumn{6}{@{}l}{\emph{Kept (\%) and wrong among kept (\%)}}\\"]
    for t in ("0.3", "1"):
        rows += ["Clean slope, score below %s: kept & " % t + cell(lambda z, c: ci(z["score"][t]["coverage"], 1)), r"{}\quad wrong among kept & " + cell(lambda z, c: ci(z["score"][t]["risk"]))]
    rows += ["$m_1$ with check: kept & " + cell(lambda z, c: ci(c["coverage"], 1)), r"{}\quad wrong among kept & " + cell(lambda z, c: ci(c["risk"]))]
    write("second_order", rows)

    # selectors: weights, checkpoints, filters, ablation
    base = [r"$\log|P_0|$", r"$\log$ clean loss", r"$\log|\ell(0)|$", r"$\log|\Delta G(0)|$", r"$\log(|P_H-P_0|/|P_0|)$", r"$P_H$ and $P_0$ differ in sign"]
    node = [r"$\log(|\ell(t)-\ell(0)|/|P_0|)$", r"$\ell(t)$ and $P_0$ differ in sign", r"$\log(|\Delta G(t)-\Delta G(0)|/|P_0|)$", r"$\log(|\Delta R(t)|/|P_0|)$", r"$\Delta R(t)$ and $P_0$ differ in sign"]
    names = [("0", b) for b in base] + [(q, b) for q in ("1/8", "1/4", "1/2") for b in node]
    rows = []
    for i, (pos, lab) in enumerate(names):
        if i in (6, 11, 16):
            rows.append(r"\midrule")
        rows.append(" & ".join([pos, lab, *(num(m["w"][i]) if i < len(m["w"]) else "" for m in sel)]))
    rows += [r"\midrule", " & ".join(["", "Intercept", *(num(m["a"]) for m in sel)]), " & ".join(["", "Cutoff (risk)", *("%.4f" % m["cut"] for m in sel)])]
    write("weights", rows)
    d = P["new/E4"]
    F, y = midray.features(d), midray.wrong(d.P0, d)
    r = [midray.risk(F, m) for m in sel]
    rows, tot = [], np.zeros(6)
    for m in d.name.unique():
        q = (d.name == m).to_numpy()
        c = [m, "{:,}".format(int(y[q].sum()))]
        for i in (0, 3):
            k = r[i][q] <= sel[i]["cut"]
            c += ["{:,}".format(int(k.sum())), "%d" % y[q][k].sum(), "%.2f" % (100 * y[q][k].mean())]
        k = r[3][q] <= sel[3]["cut"]
        n80 = int(q.sum() * 4 // 5)
        z = [int(y[q][np.argsort(r[i][q], kind="stable")[:n80]].sum()) for i in (0, 3)]
        c += ["%.2f" % (100 * r[3][q][k].mean()), str(z[0]), str(z[1]), str(max(0, n80 - int(q.sum() - y[q].sum())))]
        tot += np.array([n80, z[0], z[1], max(0, n80 - int(q.sum() - y[q].sum())), 0, 0])
        rows.append(" & ".join(c))
    write("selector_checkpoint", rows)
    facts["80 percent per checkpoint: kept, Sel-0, Sel-1/2, floor"] = tot[:4].tolist()
    rows = []
    filt = [("Dropped at random", None), (r"Small clean loss", lambda d: d.clean_ce), (r"Large margin $|P_0|$", lambda d: -d.P0.abs()), (r"Loss at 1/2, $-d(1/2)/P_0$", lambda d: -d.d50 / d.P0), (r"Slope at 1/2, $-\ell(1/2)/P_0$", lambda d: -d.L3 / d.P0)]
    table = {}
    for p in PANELS:
        d = P[p]
        use = np.ones(len(d), bool) if p in ("11/E3", "11/E4", "new/E4") else ~d.path.isin(train).to_numpy()
        d = d[use]
        y, k = midray.wrong(d.P0, d), len(d) * 4 // 5
        F = midray.features(d)
        table[p, "n"] = "{:,}".format(k)
        for lab, f in filt:
            table[p, lab] = "{:,.0f}".format(k * y.mean()) if f is None else "--" if f(d).isna().any() else "{:,}".format(int(y[np.argsort(f(d).to_numpy(), kind="stable")[:k]].sum()))
        for i, q in enumerate(("Sel-0", "Sel-1/8", "Sel-1/4", "Sel-1/2")):
            table[p, q] = "{:,}".format(int(y[np.argsort(midray.risk(F, sel[i]), kind="stable")[:k]].sum()))
    for lab in [f[0] for f in filt] + ["Sel-0", "Sel-1/8", "Sel-1/4", "Sel-1/2"]:
        rows.append(" & ".join([lab, *(table[p, lab] for p in PANELS)]))
    rows += [r"\midrule", " & ".join(["Comparisons kept", *(table[p, "n"] for p in PANELS)])]
    write("filters", rows)
    rows = []
    for p in ("new/E4", "11/E3", "11/E4"):
        S = N["selection"][p]
        rows.append(r"\multicolumn{5}{@{}l}{\emph{%s: %s local errors in %s}}\\" % (LONG[p], "{:,}".format(N["panels"][p]["rules"]["local_GGN"]["wrong"]), "{:,}".format(N["panels"][p]["n"])))
        for k, lab in (("Sel0", "Sel-0"), ("Sel1", "Sel-1/8"), ("Sel2", "Sel-1/4"), ("Sel3", "Sel-1/2")):
            rows.append(" & ".join([lab, "%.2f" % S[k]["coverage"], ci(S[k]["risk"]), "{:,}".format(S[k]["wrong_at_80"]), "%.1f" % S[k]["EAURC_x1000"]]))
        rows.append(" & ".join(["Agreement with slope", "%.2f" % S["agree"]["coverage"], ci(S["agree"]["risk"]), "%d$^{\\,a}$" % S["slope_score"]["wrong_at_80"], "%.1f$^{\\,a}$" % S["slope_score"]["EAURC_x1000"]]))
        if p != "11/E4":
            rows.append(r"\midrule")
    write("selectors", rows)
    ab = pd.read_csv(HERE / "ablation.csv")
    order = ["Clean point only (Sel-0)", "Clean + slope", "Clean + GGN", "Clean + residual", "Clean + node 1/2", "All (Sel-1/2)", "All but slope", "All but GGN", "All but residual", "All but node 1/2 (Sel-1/4)", "Slope at 0 and 1/2 only"]
    show = {"Clean point only (Sel-0)": "Clean point only (Sel-0)", "Clean + slope": "Clean point and slopes", "Clean + GGN": "Clean point and GGN", "Clean + residual": "Clean point and residuals", "Clean + node 1/2": "Clean point and position 1/2",
            "All (Sel-1/2)": "All positions (Sel-1/2)", "All but slope": "All but slopes", "All but GGN": "All but GGN", "All but residual": "All but residuals", "All but node 1/2 (Sel-1/4)": "All but position 1/2 (Sel-1/4)", "Slope at 0 and 1/2 only": "Margin and slope at 0 and 1/2"}
    rows = []
    for p in ("new/E4", "11/E3", "11/E4", "ext/E2"):
        rows.append(r"\multicolumn{8}{@{}l}{\emph{%s}}\\" % (LONG[p] + (", images not used for fitting" if p == "ext/E2" else "")))
        for n in order:
            r = ab[(ab.panel == p) & (ab.features == n)].iloc[0]
            diff = "--" if n == "All (Sel-1/2)" else ci([r.dAURC, r.dAURC_lo, r.dAURC_hi], 1)
            rows.append(" & ".join([show[n], str(r["count"]), "{:,}".format(r.kept), "%.2f" % r.risk, "{:,}".format(r.wrong_at_80), "%.1f" % r.EAURC_x1000, diff, "%.2f" % r.flip_error]))
        if p != "ext/E2":
            rows.append(r"\midrule")
    write("ablation", rows)
    d = P["11/E4"]          # the adaptive rule of the side study on resolved comparisons
    q = (d.status == "PASS") & (d.accept == 1)
    facts["adaptive rule, 11/E4: accepted, wrong, abstained"] = [int(q.sum()), int((np.sign(d.B_P) != np.sign(d.P))[q].sum()), int(((d.status == "PASS") & (d.accept == 0)).sum())]
    (HERE / "supplement_facts.json").write_text(json.dumps(facts, indent=1))
    return facts


if __name__ == "__main__":
    for k, v in main().items():
        print(k, v)
