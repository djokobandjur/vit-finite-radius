"""Compare the numbers printed in main.tex and supplement.tex with midray_numbers.json, later18_numbers.json, weights12_numbers.json, extra_numbers.json, parts12_numbers.json, the tables by checkpoint, ablation.csv, the registries and the results of the locked tests.
Run midray.py, later18.py, weights12.py, extra_rules.py, parts12.py and supp_tables.py first, then: python check_numbers.py"""
import csv
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
N = json.loads((HERE / "midray_numbers.json").read_text())
FACT = json.loads((HERE / "supplement_facts.json").read_text())
CP = list(csv.DictReader(open(HERE / "by_checkpoint.csv")))
AB = list(csv.DictReader(open(HERE / "ablation.csv")))
CC = list(csv.DictReader(open(HERE / "check_by_checkpoint.csv")))
REG = list(csv.DictReader(open(ROOT / "data/registry.csv")))
LOCK = json.loads((ROOT / "locked_test/E4_known11/e4_known11_frozen_result.json").read_text())
L = json.loads((HERE / "later18_numbers.json").read_text())          # the 18 checkpoints on E5
LC, LK = (list(csv.DictReader(open(HERE / f))) for f in ("later18_by_checkpoint.csv", "later18_check_by_checkpoint.csv"))
REG5 = list(csv.DictReader(open(ROOT / "data/registry_later18.csv")))
LOCK5 = json.loads((ROOT / "locked_test/E5/e5a_supplementary_result.json").read_text())
FIRST5 = json.loads((ROOT / "locked_test/E5/primary/summary.json").read_text())
G5 = L["groups"]["all"]
EXTRA = json.loads((HERE / "extra_numbers.json").read_text())
PARTS = json.loads((HERE / "parts12_numbers.json").read_text())          # the fifth and the sixth locked test
P5 = ["new/E4", "11/E2", "ext/E2", "11/E3", "11/E4"]          # column order of the main results table
SP = ["11/E2", "11/E3", "11/E4", "ext/E2", "new/E4"]          # order in the supplement
K11 = ("11/E2", "11/E3", "11/E4")


def clean(t):
    t = t.replace("\\phantom{0}", "").replace("\\textbf{", "").replace("$-$", "-").replace("{,}", ",").replace("\\%", "%").replace("\\,pp", " pp").replace("\\pp{}", " pp").replace("\\pp", " pp")
    t = re.sub(r"\$(-?[\d.,]+)\$", r"\1", t).replace("~", " ").replace("}", "").replace("$", "")
    return re.sub(r"\s+", " ", t)


MAIN, SUPP = (clean((ROOT / f).read_text()) for f in ("main.tex", "supplement.tex"))
fails, count = [], 0


def need(text, *strings, where="main"):
    """Every string has to occur in the paper (or in the supplement)."""
    global count
    for s in strings:
        count += 1
        if clean(s) not in text:
            fails.append((where, s))


f1, f2 = (lambda v: "%.1f" % v), (lambda v: "%.2f" % v)
iv = lambda v, d=2: "%.*f [%.*f, %.*f]" % (d, v[0], d, v[1], d, v[2])
R = {p: N["panels"][p]["rules"] for p in N["panels"]}

# --- main results table, all cells; every interval is in the supplement table of rules
flat = lambda f: " & ".join("%.2f" % f(p)[0] for p in P5)
span = lambda f: " & ".join("\\ci{[%.2f, %.2f]" % tuple(f(p)[1:]) for p in P5)
last = lambda v: "\\ci{[%.2f, %.2f]" % tuple(v[1:])
rule = lambda k: (lambda p: R[p][k]["error"])
E5 = G5["errors"]
est, gap = L["integration"]["error"], L["integration"]["slope_minus_this"]
need(MAIN, "Always Full & nothing & %s & %.2f\\\\" % (flat(lambda p: N["check"][p]["constant"]["error"]), E5["always Full"][0]))
for key, lab, five in (("tangent", "1 JVP at 0", "%.2f" % E5["clean slope"][0]), ("local_Hessian", "1 JVP, 1 HVP at 0", "--"), ("integrated_GGN", "JVPs along the ray", "%.2f^{\\,b" % est[0]), ("half_loss", "1 loss at 1/2", "%.2f" % E5["loss at 1/2"][0]), ("half_Hessian", "1 JVP, 1 HVP at 1/2", "--")):
    need(MAIN, "%s & %s & %s\\\\" % (lab, flat(rule(key)), five))
need(MAIN, "1 JVP at 0 & %s & %.2f\\\\ & & %s & %s\\\\" % (flat(rule("local_GGN")), E5["local GGN"][0], span(rule("local_GGN")), last(E5["local GGN"])),
     "1 JVP at 1/2 & %s & %.2f\\\\ & & %s & %s\\\\" % (flat(rule("slope")), E5["one slope"][0], span(rule("slope")), last(E5["one slope"])))
flip = lambda p: R[p]["flip"]["error"] if p not in ("11/E2", "ext/E2") else N["selection"][p]["Sel3"]["flip_error"]
need(MAIN, "4 JVPs, 4 HVPs & %s & --\\\\" % flat(flip))
need(MAIN, "& %s & %.2f\\\\ & & %s & %s\\\\" % (flat(lambda p: N["panels"][p]["minus_local_GGN"]["slope"]), G5["slope_minus_GGN"][0], span(lambda p: N["panels"][p]["minus_local_GGN"]["slope"]), last(G5["slope_minus_GGN"])),
     "& %s & %.2f^{\\,b\\\\ & & %s & %s\\\\" % (flat(lambda p: N["panels"][p]["slope_minus_integrated_GGN_resolved"]), gap[0], span(lambda p: N["panels"][p]["slope_minus_integrated_GGN_resolved"]), last(gap)))
# --- text: headline ranges
g, s, i = ([R[p][k]["error"][0] for p in P5] for k in ("local_GGN", "slope", "integrated_GGN"))
g6, s6 = g + [E5["local GGN"][0]], s + [E5["one slope"][0]]
need(MAIN, "%.1f--%.1f%%" % (min(g6), max(g6)), "%.1f--%.1f%%" % (min(s6), max(s6)), "%.1f%% to %.1f%% for local GGN" % (min(g6), max(g6)), "%.1f%% to %.1f%% of resolved pairs in five panels" % (min(i), max(i)), "wrong in only %.1f%% to %.1f%% of comparisons" % (min(s6), max(s6)),
     "wrong in %.0f%% to %.0f%% of comparisons. Integrating" % (min(g6), max(g6)), "misorders %.1f%% of comparisons on the panel where it was found and %.1f%% to %.1f%% on the other five" % (s6[0], min(s6[1:]), max(s6[1:])))
assert min(i) > 10 and "misorders more than 10%" in MAIN
tot = sum(N["panels"][p]["n"] for p in P5) + G5["comparisons"]
rep, brk = (sum(N["panels"][p][k] for p in P5) + G5[k5] for k, k5 in (("slope_repairs", "repaired"), ("slope_breaks", "introduced")))
loc = sum(R[p]["local_GGN"]["wrong"] for p in P5) + G5["counts"]["local GGN"]
need(MAIN, "(41 checkpoints, {:,} comparisons)".format(tot), "{:,} of the {:,} local errors".format(rep, loc), "{:,} new ones".format(brk))
h = [-N["panels"][p]["slope_minus_local_Hessian"][0] for p in P5]
q = [-N["panels"][p]["slope_minus_integrated_GGN_resolved"][0] for p in P5]
need(MAIN, "%.1f to %.1f pp" % (min(h), max(h)), "%.1f to %.1f pp" % (min(q), max(q)))
v = {c: [N["calibration"][p][c]["slope"] for p in P5] + [L["calibration"][c]["slope"]] for c in ("raw", "centered")}
need(MAIN, "The slope misorders %.1f%% to %.1f%% under raw and %.1f%% to %.1f%% under centered calibration" % (min(v["raw"]), max(v["raw"]), min(v["centered"]), max(v["centered"])))
better = {}
for r in CP:
    better.setdefault(r["checkpoint"], []).append(int(r["slope"]) < int(r["local_GGN"]))
for r in LC:
    better[r["checkpoint"]] = [int(r["slope"]) < int(r["local_GGN"])]
need(MAIN, "%d of %d checkpoints" % (sum(all(v) for v in better.values()), len(better)), "They contain %d checkpoints" % len(REG + REG5), "We trained and published %d ourselves, six random seeds each" % sum(x["name"].startswith("Own") for x in REG5))
assert all(int(r["slope"]) < int(r["better_constant"]) for r in CP) and [r["checkpoint"] for r in CP if int(r["local_GGN"]) >= int(r["better_constant"])] == ["RoPE-Mixed-B"]
bad = [r for r in LC if int(r["slope"]) >= int(r["better_constant"])]
assert [r["checkpoint"] for r in bad] == ["Own DeiT-B, seed 2"]
need(MAIN, "On %d of the 41 checkpoints it also beats" % (23 + 18 - len(bad)), "Local GGN does so on only %d." % (22 + sum(int(r["local_GGN"]) < int(r["better_constant"]) for r in LC)), "The slope beats local GGN on 40 of the 41.")
E = {r["checkpoint"]: r for r in CP if r["panel"] == "11/E3"}
need(MAIN, "On BEiT-B, the hardest one, the rule lowers the error from %.1f%% to %.1f%%" % (int(E["BEiT-B"]["local_GGN"]) / 10.24, int(E["BEiT-B"]["slope"]) / 10.24),
     "does more damage in %.0f%% of comparisons, local GGN errs in %.1f%% and the slope in %.1f%%" % (100 - int(E["Swin V2-T"]["better_constant"]) / 10.24, int(E["Swin V2-T"]["local_GGN"]) / 10.24, int(E["Swin V2-T"]["slope"]) / 10.24))
w = N["sensitivity"]["11/E3"]
need(MAIN, "misorders %.1f%% on E3 and local GGN %.1f%%" % (w["slope_error"], w["local_GGN_error"]))
d = 0
for k in ("local_GGN", "slope"):
    for c in E:
        v = [100 * int(r[k]) / int(r["comparisons"]) for r in CP if r["checkpoint"] == c]
        assert len(v) == 3
        d = max(d, max(v) - min(v))
need(MAIN, "on the three image sets agree within %.1f pp" % (np.ceil(10 * d) / 10))
need(SUPP, "differ by more than %.1f pp" % (np.ceil(10 * d) / 10), where="supplement text")
v = [(r["panel"], r["checkpoint"]) for r in CP if int(r["slope"]) >= int(r["local_Hessian"])]
assert v == [(p, "Swin V2-T") for p in K11] and [(r["panel"], r["checkpoint"]) for r in CP if int(r["slope"]) >= int(r["local_GGN"])] == v
# --- integration and residual
I = N["integration"]
all5 = {k: sum(I[p][k] for p in I) for k in ("local_wrong", "corrected", "introduced")}
need(MAIN, "Of {:,} local errors it corrects {:,}, and it introduces {:,} new ones".format(all5["local_wrong"], all5["corrected"], all5["introduced"]))
net = {p: I[p]["corrected"] - I[p]["introduced"] for p in I}
need(SUPP, "BEiT-B (%d of %d on E2, %d of %d on E3 and %d of %d on E4)" % tuple(x for p in K11 for x in (I[p]["net_by_checkpoint"]["BEiT-B"], net[p])), "RoPE-Mixed-B (%d of %d)" % (I["new/E4"]["net_by_checkpoint"]["RoPE-Mixed-B"], net["new/E4"]), where="supplement text")
gain5 = [N["sensitivity"][p]["local_minus_integrated"] for p in (*K11, "new/E4")]
v = [-x for x in N["panels"]["ext/E2"]["integrated_minus_local_GGN_resolved"]]
need(SUPP, "the gain is %.2f pp [%.2f, %.2f], %.2f pp [%.2f, %.2f] and %.2f pp [%.2f, %.2f] on the 11 checkpoints and %.2f pp [%.2f, %.2f] on the six on E4. On the six checkpoints on E2 it is %.2f pp [%.2f, %.2f]" % (*(x for g in gain5 for x in g), v[0], v[2], v[1]), where="supplement text")
gain5 = [g[0] for g in gain5] + [v[0]]
need(MAIN, "Without them it is %.2f to %.2f pp" % (min(gain5), max(gain5)))
b = [100 * I[p]["wrong_in_both"] / I[p]["local_wrong"] for p in I]
m = [N["residual"][p]["median_absB_over_absV"] for p in I]
need(MAIN, "%.0f%% to %.0f%% of all local GGN errors" % (min(b), max(b)), "%.0f to %.0f times the median of |V|" % (min(m), max(m)))
z = [N["size"][p]["0.001"]["local_GGN"] for p in P5] + [L["size"]["0.001"]["local_GGN"]]
need(MAIN, "%.1f%% to %.1f%% of comparisons" % (min(z), max(z)))
a = [np.median(list(N["residual"][p]["spearman_CE_absB"].values())) for p in I]
c = [x for p in I for x in N["residual"][p]["spearman_CE_B"].values()]
assert min(x for p in I for x in N["residual"][p]["spearman_CE_absB"].values()) > 0
need(MAIN, "between %.2f and %.2f" % (min(a), max(a)), "between %.2f and %.2f" % (min(c), max(c)))
t = {p: "%.0f" % N["residual"][p]["sign_R0_differs_from_B"] for p in I}
need(MAIN, "in %s%% to %s%% of the resolved comparisons" % (min(t.values(), key=int), max(t.values(), key=int)))
# --- position and radius
o = N["position"]
need(MAIN, "from %.1f%% and %.1f%% at the clean point (E2 and E3) to %.1f%% and %.1f%% at mid-ray and rises to %.1f%% and %.1f%%" % tuple(o[p][k][0] for k in ("0.0", "0.5", "1.0") for p in ("11/E2", "11/E3")), "from %.1f%% to %.1f%% to %.1f%%" % tuple(o["ext/E2"][k][0] for k in ("0.0", "0.5", "1.0")))
F17 = ("11/E2", "11/E3", "ext/E2")
assert all(len(o[p]) == 17 and min(o[p], key=lambda k: o[p][k][0]) == "0.5" for p in F17)
need(SUPP, "(%.2f%% against %.2f%% on E2, %.2f%% against %.2f%% on E3)" % tuple(o[p][k][0] for p in ("11/E2", "11/E3") for k in ("0.5625", "0.5")), where="supplement text")
v = [R[p]["half_loss"]["error"][0] for p in P5] + [E5["loss at 1/2"][0]]
need(MAIN, "The sign of d(\\half) is wrong in %.1f%% to %.1f%% of comparisons" % (min(v), max(v)))
X = N["radius"]
for k in ("local_GGN", "local_Hessian", "slope"):
    e = [X[p]["exponent"][k] for p in X]
    need(MAIN, "\\lambda^{%.2f to \\lambda^{%.2f" % (min(e), max(e)))
assert set(X) == set(P5)
r8 = [X[p]["0.125"]["local_Hessian"]["median_abs_error"] / X[p]["0.125"]["slope"]["median_abs_error"] for p in F17]
need(MAIN, "(%.2f to %.2f in three panels)" % (np.floor(100 * min(r8)) / 100, np.ceil(100 * max(r8)) / 100))
r1 = [N["smoothness"][p]["Hessian_over_slope"] for p in P5]
need(MAIN, "%.1f to %.1f times as much at full length" % (min(r1), max(r1)))
need(MAIN, "misorders %.1f%% to %.1f%% of comparisons, while the slope misorders %.1f%% to %.1f%%" % tuple(f(X[p]["0.125"][k]["wrong"] for p in F17) for k in ("local_GGN", "slope") for f in (min, max)))
assert all(X[p]["1"]["slope"]["wrong"] < X[p]["0.5"]["local_GGN"]["wrong"] for p in X)
need(MAIN, "in all six panels (on the 18 checkpoints %.1f%% against %.1f%%)" % (L["radius"]["1"]["slope"]["wrong"], L["radius"]["0.5"]["local_GGN"]["wrong"]))
# --- development losses and dimensions
dev = {x["name"]: max(abs(float(x[k])) for k in x if k.startswith("dev_") and x[k]) for x in REG}
top = sorted(dev, key=dev.get)[::-1]
assert set(top[:2]) == {"BEiT-B", "Swin V2-T"} and dev[top[2]] < .08 and len(dev) == 23
need(MAIN, "by up to %.2f and %.2f CE, whereas" % (dev["BEiT-B"], dev["Swin V2-T"]), "between {:,} and {:,} coordinates".format(*(f(int(x["dimension"]) for x in REG + REG5) for f in (min, max))))
G = FACT["grid"]
assert all(len({G[p][k] for p in K11}) == 1 for k in ("BEiT-B", "Swin V2-T"))
need(SUPP, "The median number of intervals is {:,} on BEiT-B and {} on Swin V2-T ($E3$), and {} to {} on the other 21 checkpoints".format(G["11/E3"]["BEiT-B"], G["11/E3"]["Swin V2-T"], *(f(v for g in G.values() for k, v in g.items() if k not in ("BEiT-B", "Swin V2-T")) for f in (min, max))))
ev, so = ([x[k] for x in REG] for k in ("weights_evidence", "weights_source"))
assert ev.count("identifier only") == 0 and ev.count("digest equals the published file") == 21 and ev.count("first 12 digits equal the published ones") == ev.count("digest recorded") == 1 and so.count("recorded by the runs") == 13
assert {x["name"] for x in REG if x["weights_source"].endswith("confirmed by the E3 records")} == {"BEiT-B", "RelPos-B", "RelPos-M", "ViT-B RoPE", "Medium RoPE"} and {x["name"] for x in REG if x["weights_source"].endswith("confirmed by the E4 records")} == {"Swin V2-T", "Medium APE", "Betwixt APE"} and {x["name"] for x in REG if x["weights_source"] == "hashed after the runs"} == {"Medium-D RoPE", "Betwixt RoPE"}
assert all(len(x["weights_sha256"]) == 64 for x in REG) and "model name only" not in MAIN + SUPP
# --- selectors
S = N["selection"]
e, x, y4 = S["new/E4"], S["11/E3"], S["11/E4"]
need(MAIN, "Sel-0 keeps %.1f%% of the local orderings, of which %.2f%% are wrong, and Sel-1/2 keeps %.1f%%, of which %.2f%% are wrong" % (e["Sel0"]["coverage"], e["Sel0"]["risk"][0], e["Sel3"]["coverage"], e["Sel3"]["risk"][0]), )
need(SUPP, "lower by %.2f pp (97.5%% interval [2.69, 3.78]) with Sel-1/2" % -e["Sel3_minus_Sel0_risk"][0], "Agreement with slope & %.2f & %.2f [" % (e["agree"]["coverage"], e["agree"]["risk"][0]), where="supplement text")
need(SUPP, "On E3 it is %.2f pp [%.2f, %.2f]" % tuple(x["Sel3_minus_Sel0_risk"]), where="supplement text")
need(SUPP, "coincides with the slope rule in %.0f%% of the comparisons" % N["panels"]["new/E4"]["flip_agrees_with_slope_percent"])
for p in ("11/E3", "11/E4"):
    v = [-k for k in N["panels"][p]["flip_minus_slope"]]
    assert .7 <= round(v[0], 1) <= .8
    need(SUPP, "%.2f pp [%.2f, %.2f] on %s" % (v[0], v[2], v[1], p[3:]), where="supplement text")
kept, s0, s3, fl = FACT["80 percent per checkpoint: kept, Sel-0, Sel-1/2, floor"]
need(SUPP, "On RoPE-Mixed-B the limit at 80%% coverage is a risk of %.1f%%" % (100 * fl / 1638), where="supplement text")
c = [r for r in CP if r["checkpoint"] == "RoPE-Mixed-B"][0]
need(SUPP, "whereas the slope rule answers every comparison and misorders %.1f%%" % (int(c["slope"]) / 20.48), where="supplement text")
# --- several slopes and the check
K, T = N["check"], N["trained_checks"]
def checkrow(name, m1, m2, one):
    need(MAIN, "%s & %.2f & %.2f & %.2f & %.2f & %.2f & %.2f\\\\" % (name, m1, m2, one["coverage"][0], one["risk"][0], one["bounds"]["pooled"][1], one["bounds"]["mean"][0]))


for p, lab in (("new/E4", "6 checkpoints, E4"), ("ext/E2", "6 checkpoints, E2"), ("11/E3", "11 checkpoints, E3"), ("11/E2", "11 checkpoints, E2"), ("11/E4", "11 checkpoints, E4")):
    checkrow(lab, K[p]["estimates"]["one"]["error"][0], K[p]["estimates"]["two"]["error"][0], K[p]["kept"]["one"])
for q, lab in (("all", "18 checkpoints, E5"), ("public", "6 of \\cite{heo2024}"), ("own Swin-B", "our Swin-B, 6 seeds"), ("own DeiT-B", "our DeiT-B, 6 seeds")):
    checkrow(lab, L["groups"][q]["errors"]["one slope"][0], L["groups"][q]["errors"]["two slopes"][0], {"coverage": L["groups"][q]["kept"], "risk": L["groups"][q]["risk"], "bounds": L["groups"][q]["bounds"]})
assert all(set(K[p]["kept"]["one"]["below_half"]) == ({"BEiT-B"} if p[:2] == "11" else set()) for p in P5)
k5 = L["several_slopes"]["kept"]["one"]
c, w, fl = ([K[p]["kept"]["one"][q] for p in P5] + [k5[q]] for q in ("coverage", "risk", "errors_flagged"))
c, w = [v[0] for v in c], [v[0] for v in w]
need(MAIN, "%.0f--%.0f%% of orderings pass this check, with %.1f--%.1f%% error" % (min(c), max(c), min(w), max(w)), "keeps %.0f%% to %.0f%% of all comparisons, and %.1f%% to %.1f%% of these are wrong" % (min(c), max(c), min(w), max(w)),
     "keeps %.0f%% to %.0f%% of the orderings, of which %.1f%% to %.1f%% are wrong" % (min(c), max(c), min(w), max(w)), "%.0f%% to %.0f%% of the errors of the slope rule" % (min(fl), max(fl)))
assert min(fl) >= 90
need(MAIN, "flag at least 90% of its mistakes")
v = [100 * m["wrong"] / m["kept"] for m in [K[p]["largest_margins"] for p in P5] + [L["several_slopes"]["largest_margins"]]]
need(MAIN, "contain %.1f%% to %.1f%% errors" % (min(v), max(v)))
q = ("new/E4", "11/E3", "11/E4")
F5 = L["fitted"]
need(SUPP, "On the four panels outside $E2$ it leaves %d errors, against %d for the check itself" % (sum(T[p]["wrong, three slopes"] for p in q) + F5["fitted, three slopes"], sum(T[p]["wrong, check"] for p in q) + F5["check"]))
assert 2 * F5["fitted, three slopes"] < F5["check"]
e1, e2, e3, e4 = ({p: K[p]["estimates"][k]["error"][0] for p in P5 if k in K[p]["estimates"]} for k in ("one", "two", "three", "far"))
m5 = E5["two slopes"][0]
need(MAIN, "wrong in %.1f%% to %.1f%% of comparisons, and m_2 beats m_1 on 40 of 41 checkpoints and ties on the last" % (min(*e2.values(), m5), max(*e2.values(), m5)), "falls to %.1f%% and %.1f%% on the 11 checkpoints (E3 and E2) and to %.1f%% on the six checkpoints on E2" % (e4["11/E3"], e4["11/E2"], e4["ext/E2"]))
assert all(e2[p] < e3[p] < e1[p] for p in P5)
by = {}
for r in CC:
    by.setdefault((r["panel"], r["checkpoint"]), {})[r["check"]] = r
gain = {}
for (p, m), r in by.items():
    gain.setdefault(m, []).append(np.sign(int(r["one"]["wrong_all"]) - int(r["two"]["wrong_all"])))
for r in LC:
    gain[r["checkpoint"]] = [np.sign(int(r["slope"]) - int(r["two_slopes"]))]
assert len(gain) == 41 and sum(all(x > 0 for x in v) for v in gain.values()) == 40 and sum(all(x == 0 for x in v) for v in gain.values()) == 1
z = {p: by[p, "BEiT-B"]["one"] for p in K11}
bk, bw = [100 * int(z[p]["kept"]) / int(z[p]["comparisons"]) for p in z], [100 * int(z[p]["wrong_kept"]) / int(z[p]["kept"]) for p in z]
low, high = min(K[p]["kept"]["one"]["lowest_other_coverage"] for p in P5), max(K[p]["kept"]["one"]["highest_other_risk"] for p in P5)
need(MAIN, "only on BEiT-B (%.0f%% to %.0f%%)" % (min(bk), max(bk)), "on BEiT-B %.0f%% to %.0f%% of the orderings that pass it are wrong" % (min(bw), max(bw)))
assert low > 70 and all(int(z[p]["wrong_kept"]) > K[p]["kept"]["one"]["wrong"] / 2 for p in z)
need(SUPP, "keeps %.1f%%, %.1f%% and %.1f%% of the comparisons on E2, E3 and E4, and %.0f%% to %.0f%% of these are wrong" % (*bk, min(bw), max(bw)), "supplies %s of the %d, %s of the %d and %s of the %d errors" % tuple(x for p in z for x in (z[p]["wrong_kept"], K[p]["kept"]["one"]["wrong"])),
     "keeps at least %.1f%%, with an error of at most %.2f%%" % (low, high), where="supplement text")
b = [K[p]["kept"]["one"]["without_below_half"] for p in z]
need(SUPP, "then %.2f%%, %.2f%% and %.2f%%, with bounds of %.2f%%, %.2f%% and %.2f%%, and the coverage, with all comparisons on BEiT-B counted as rejected, is %.1f%%, %.1f%% and %.1f%%" % (*(x["pooled"][0] for x in b), *(x["pooled"][1] for x in b), *(x["coverage"] for x in b)), where="supplement text")
g5 = G5["guard"]
need(MAIN, "In the second test %.1f%% of all orderings remain and %.2f%% of them are wrong, in the third %.1f%% and %.2f%%." % (b[2]["coverage"], b[2]["pooled"][0], g5["kept"][0], g5["risk"][0]))
os_ = [K[p]["one_sided"] for p in SP]
need(SUPP, "to %.1f%%, %.1f%%, %.1f%%, %.1f%% and %.1f%% (in the order" % tuple(100 * v["kept"] / N["panels"][p]["n"] for v, p in zip(os_, SP)), "to %.2f%%, %.2f%%, %.2f%%, %.2f%% and %.2f%%. On the 18" % tuple(100 * v["wrong"] / v["kept"] for v in os_), where="supplement text")
# --- the second locked test: the text quotes the stored result, and the analysis here gives the same numbers
C, k1, near = LOCK["numbers"], K["11/E4"]["kept"]["one"], lambda a, b: np.allclose(a, b, atol=6e-4)
assert all(v["confirmed"] for v in LOCK["CONFIRMATORY"].values()) and all(LOCK["EXPECTED_patterns"].values()) and all(v["held"] for v in LOCK["EXPECTED_forecasts"].values())
assert near(k1["coverage"], C["kept"]) and near(k1["risk"], C["error_among_kept"]) and near(k1["bounds"]["pooled"][1], C["upper_bound"]) and near(K["11/E4"]["differences"]["two_minus_one"], C["two_slopes_minus_one"])
assert near(N["panels"]["11/E4"]["minus_local_GGN"]["slope"], C["one_slope_minus_local_GGN"]) and LOCK["counts"] == {"kept": k1["kept"], "wrong_among_kept": k1["wrong"], "wrong_among_largest_margins": K["11/E4"]["largest_margins"]["wrong"],
    "wrong_one_slope": R["11/E4"]["slope"]["wrong"], "wrong_two_slopes": K["11/E4"]["estimates"]["two"]["wrong"], "wrong_local_GGN": R["11/E4"]["local_GGN"]["wrong"]}
assert near([k1["without_below_half"][g][1] for g in ("pooled", "mean")], [LOCK["with_guard"][g] for g in ("upper_bound_pooled", "upper_bound_mean")]) and near(k1["without_below_half"]["coverage"], LOCK["with_guard"]["kept"][0])
risk = 100 * k1["wrong"] / k1["kept"]
v, u = [-x for x in C["check_minus_margin"]], [-x for x in C["two_slopes_minus_one"]]
need(MAIN, "keeps %.1f%% [%.1f, %.1f] of the {:,} comparisons".format(LOCK["rows"]) % tuple(C["kept"]), "Of these %.2f%% [%.2f, %.2f] are wrong, and the upper bound is %.2f%%" % (risk, *C["error_among_kept"][1:], C["upper_bound"]),
     "Among as many comparisons with the largest |m_1| %.2f pp [%.2f, %.2f] more are wrong" % (v[0], v[2], v[1]), "less often than one by %.2f pp [%.2f, %.2f]" % (u[0], u[2], u[1]),
     "comparisons of E4 the difference is %.2f pp [%.2f, %.2f]" % tuple(C["one_slope_minus_local_GGN"]), "of the {:,} comparisons. Of these".format(LOCK["rows"]), "of the {:,} comparisons. Of these".format(G5["comparisons"]))
need(SUPP, "(1) Kept %.2f%% [%.2f, %.2f], wrong among kept %.2f%% [%.2f, %.2f], upper bound %.2f%%. (2) %s. (3) %s. (4) %s." % (*C["kept"], risk, *C["error_among_kept"][1:], C["upper_bound"], *(iv(C[k]) for k in ("check_minus_margin", "two_slopes_minus_one", "one_slope_minus_local_GGN"))),
     "Kept {kept:,}, of which {wrong_among_kept} are wrong; {wrong_among_largest_margins:,} wrong among as many with the largest |m_1|. Errors without rejection: local GGN {wrong_local_GGN:,}, m_1 {wrong_one_slope:,}, m_2 {wrong_two_slopes:,}.".format(**LOCK["counts"]),
     "both below 2%% (%.2f%% and %.2f%%), and more than two thirds of all comparisons remain (%.1f%%)" % (LOCK["with_guard"]["upper_bound_pooled"], LOCK["with_guard"]["upper_bound_mean"], LOCK["with_guard"]["kept"][0]), where="supplement text")
q = lambda k, f: tuple(f(LOCK["by_calibration"][c][k]) for c in ("raw", "centered"))
one = lambda x: x[0]
need(SUPP, "keeps %.1f%% of the raw and %.1f%% of the centered comparisons, with %.2f%% and %.2f%% wrong among them (upper bounds %.2f%% and %.2f%%)" % (*q("kept", one), *q("error_among_kept", one), *q("upper_bound", lambda x: x)), where="supplement text")
old = [r for r in CP if r["panel"] in ("11/E2", "11/E3")]
o1, o2 = ([r for r in CC if r["panel"] in ("11/E2", "11/E3") and r["check"] == k] for k in ("one", "two"))
tot2 = lambda rows, k: sum(int(r[k]) for r in rows)
bt = [r for r in o1 if r["checkpoint"] == "BEiT-B"]
was = {"local_GGN_error": tot2(old, "local_GGN") / tot2(old, "comparisons"), "one_slope_error": tot2(old, "slope") / tot2(old, "comparisons"), "two_slopes_error": tot2(o2, "wrong_all") / tot2(o2, "comparisons"),
       "kept_by_check": tot2(o1, "kept") / tot2(o1, "comparisons"), "error_among_kept": tot2(o1, "wrong_kept") / tot2(o1, "kept"), "BEiT-B_kept": tot2(bt, "kept") / tot2(bt, "comparisons")}
for k, v in LOCK["EXPECTED_forecasts"].items():
    need(SUPP, "& %.2f & %.2f to %.2f & %.2f\\\\" % (100 * was[k], *v["forecast"], risk if k == "error_among_kept" else v["value"]), where="supplement text")
sel = S["11/E4"]
need(SUPP, "keep %.2f%% of the local orderings at the frozen cutoffs. Of those kept by Sel-0 %.2f%% [%.2f, %.2f] are wrong, of those kept by Sel-1/2 %.2f%% [%.2f, %.2f], a difference of %.2f pp [%.2f, %.2f]" % (sel["Sel3"]["coverage"], *sel["Sel0"]["risk"], *sel["Sel3"]["risk"], *sel["Sel3_minus_Sel0_risk"]), where="supplement text")
v = [K[p]["kept"]["two"] for p in P5] + [L["several_slopes"]["kept"]["two"]]
d2 = [r for r in LK if r["check"] == "two" and r["checkpoint"].startswith("Own DeiT-B")]
need(SUPP, "It keeps %.0f%% to %.0f%% of the comparisons, and %.1f%% to %.1f%% of these are wrong (Table" % (*(f(x["coverage"][0] for x in v) for f in (min, max)), *(f(x["risk"][0] for x in v) for f in (min, max))))
# --- the third locked test: the stored results of both programs, the analysis here, and the text
A5, D5 = LOCK5["all18"], lambda v: ["%.2f" % x for x in v]
P1 = FIRST5["pooled"]
assert P1["primary_sign_test"]["wins"] == 18 and P1["primary_sign_test"]["midpoint_improves"] and P1["selfcheck_target"]
for key, q in (("all18", "all"), ("main16", "without two"), ("full15", "without three")):
    u, v = LOCK5[key], L["groups"][q]
    assert all(u["CRITERIA"].values()) and near(u["one_slope_minus_local_GGN"]["pooled"], v["slope_minus_GGN"]) and near(u["two_slopes_minus_one"]["pooled"], v["two_minus_one"]) and near(u["check"]["kept"], v["kept"]) and near(u["check"]["error_among_kept"], v["risk"])
    assert near([u["check"]["upper_bound"], u["check"]["mean_over_checkpoints"]], [v["bounds"]["pooled"][1], v["bounds"]["mean"][0]]) and near(u["with_guard"]["kept"], v["guard"]["kept"]) and near(u["with_guard"]["error_among_kept"], v["guard"]["risk"])
    assert near([u["with_guard"]["upper_bound_pooled"], u["with_guard"]["upper_bound_mean"]], [v["guard"]["bounds"][k][1] for k in ("pooled", "mean")]) and u["counts"]["local_GGN"] == v["counts"]["local GGN"] and u["counts"]["one_slope"] == v["counts"]["one slope"]
    assert u["counts"]["two_slopes"] == v["counts"]["two slopes"] and u["counts"]["kept"] == v["n_kept"] and u["counts"]["wrong_among_kept"] == v["n_wrong_kept"] and u["counts"]["repaired"] == v["repaired"] and u["counts"]["introduced"] == v["introduced"]
for key, q in (("public", "public"), ("own DeiT-B", "own DeiT-B"), ("own Swin-B", "own Swin-B")):
    assert near(LOCK5[key]["kept"], L["groups"][q]["kept"]) and near(LOCK5[key]["error_among_kept"], L["groups"][q]["risk"]) and near(LOCK5[key]["upper_bound"], L["groups"][q]["bounds"]["pooled"][1])
assert (P1["P0_errors"], P1["mid_errors"], P1["m2_errors"], P1["accepted"], P1["accepted_mid_errors"]) == tuple(A5["counts"][k] for k in ("local_GGN", "one_slope", "two_slopes", "kept", "wrong_among_kept")) and near(100 * P1["upper95_image_bootstrap"], A5["check"]["upper_bound"])
assert L["several_slopes"]["largest_margins"]["wrong"] == A5["counts"]["wrong_among_largest_margins"] and [v[1] for v in LOCK5["EXPECTED"].values()] == [True, True, False, False]
risk5, w1, w2, wk, wr = 100 * P1["accepted_mid_risk"], A5["one_slope_minus_local_GGN"]["two-way"], A5["two_slopes_minus_one"]["two-way"], A5["two-way"]["kept"], A5["two-way"]["error_among_kept"]
sd = [-x for x in G5["slope_minus_GGN"]]          # the stored results are rounded to three decimals, so the text quotes the unrounded values
cm = [-x for x in A5["check"]["check_minus_margin"]]
hard = [100 * int(r["local_GGN"]) / 2048 for r in LC if int(r["local_GGN"]) > .4 * 2048]
fam = {k: [r for r in LC if r["checkpoint"].startswith("Own " + k)] for k in ("DeiT-B", "Swin-B")}
pc = lambda k, q: [100 * int(r[q]) / 2048 for r in fam[k]]
assert P1["primary_sign_test"]["p_two_sided"] == 2 / 2 ** 18 and "%.0e" % (2 / 2 ** 18) == "8e-06" and "%.1e" % (2 / 2 ** 18) == "7.6e-06" and all(int(r["slope"]) < int(r["local_GGN"]) for r in LC)
need(MAIN, "improves all 18 of them (exact sign test, p=8\\times10^{-6)", "The error falls by %.2f pp [%.2f, %.2f]" % (sd[0], sd[2], sd[1]), "the interval is [%.1f, %.1f]" % (-w1[1], -w1[0]), "(%.1f%% against %.1f%%), and on seven checkpoints it errs in %.0f%% to %.0f%% of the comparisons" % (E5["local GGN"][0], E5["always Full"][0], min(hard), max(hard)),
     "ranges from %.0f%% to %.0f%% (DeiT-B) and from %.1f%% to %.0f%% (Swin-B)" % (min(pc("DeiT-B", "local_GGN")), max(pc("DeiT-B", "local_GGN")), min(pc("Swin-B", "local_GGN")), max(pc("Swin-B", "local_GGN"))))
assert len(hard) == 7 and L["integration"]["hard"]["checkpoints"] == 7
g = L["groups"]
need(MAIN, "errs less often still (%.1f%% against %.1f%%), which comes from our DeiT-B models" % (E5["slope at 3/4"][0], E5["one slope"][0]))
assert all(g[k]["errors"]["one slope"][0] < g[k]["errors"]["slope at 3/4"][0] for k in ("public", "own Swin-B")) and all(g[k]["errors"]["two slopes"][0] < min(g[k]["errors"][x][0] for x in ("one slope", "slope at 3/4")) for k in ("public", "own DeiT-B", "own Swin-B"))
I5 = L["integration"]
need(MAIN, "lowers the error from %.1f%% to %.1f%%. Even so, %.0f%% of the local errors remain, whereas the slope at mid-ray is wrong in only %.1f%%" % (E5["local GGN"][0], I5["error"][0], 100 - 100 * I5["corrected"] / G5["counts"]["local GGN"], E5["one slope"][0]))
need(SUPP, "comes from the seven checkpoints on which local GGN fails most (%.1f%% against %.1f%%). On the other 11 it is %.1f pp" % (I5["hard"]["local"], I5["hard"]["integrated"], I5["hard"]["local, others"] - I5["hard"]["integrated, others"]), where="supplement text")
m = L["largest_|P0|_at_80_percent"]
need(MAIN, "leaves 1,269 errors on the six checkpoints on E4, against 1,315 expected")
need(SUPP, "leaves {:,} errors, more than the {:,.0f} expected".format(m["wrong"], m["at_random"]), where="supplement text")
bu = L["build_up"]["Own DeiT-B, seed 2"]
v = pc("DeiT-B", "slope")
need(MAIN, "There the slope misorders %.0f%% to %.0f%%." % (min(v), max(v)), "lower the error to %.1f%% with seed 2 and to %.1f%% to %.1f%% with the other five" % (pc("DeiT-B", "two_slopes")[1], *(f(x for i, x in enumerate(pc("DeiT-B", "two_slopes")) if i != 1) for f in (min, max))))
assert -.05 < bu[1] < 0
q = {r["checkpoint"]: (100 * int(r["kept"]) / 2048, 100 * int(r["wrong_kept"]) / max(int(r["kept"]), 1)) for r in LC}
need(MAIN, "keeps %.1f%% [%.1f, %.1f] of the {:,} comparisons".format(G5["comparisons"]) % tuple(G5["kept"]), "Of these %.2f%% [%.2f, %.2f] are wrong, and the upper bound is %.2f%% (Fig." % (risk5, *G5["risk"][1:], A5["check"]["upper_bound"]))
assert sum(LOCK5["EXPECTED"][k][1] if isinstance(LOCK5["EXPECTED"][k], list) else 0 for k in LOCK5["EXPECTED"]) == 2          # two of the four expected patterns
assert sorted(k for k, v in q.items() if v[0] >= 50 and v[1] > 2) == ["Own DeiT-B, seed 4", "Own DeiT-B, seed 6"] and sorted(k for k, v in q.items() if v[0] < 50) == ["Own DeiT-B, seed 2", "Own DeiT-B, seed 3"] and min(K[p]["kept"]["one"]["lowest_other_coverage"] for p in P5) > 50
need(MAIN, "Of the kept orderings %.1f%% are wrong on the six checkpoints of \\cite{{heo2024}}, a single one of {:,} on our Swin-B models, and %.1f%% [%.1f, %.1f] on our DeiT-B models, where the check keeps %.1f%%.".format(g["own Swin-B"]["n_kept"]) % (g["public"]["risk"][0], *g["own DeiT-B"]["risk"], g["own DeiT-B"]["kept"][0]),
     "on two seeds of our DeiT-B (%.0f%% and %.0f%%)" % (q["Own DeiT-B, seed 2"][0], q["Own DeiT-B, seed 3"][0]))
assert [k for k, v in q.items() if v[0] < 50] == ["Own DeiT-B, seed 2", "Own DeiT-B, seed 3"]
assert g["own Swin-B"]["n_wrong_kept"] == 1
U = "supplement text"
need(SUPP, "kept %.2f%% [%.2f, %.2f], wrong among kept %.2f%% [%.2f, %.2f], upper bound %.2f%%. Both are met" % (*G5["kept"], risk5, *G5["risk"][1:], A5["check"]["upper_bound"]),
     "(A) %.1f%% remain, upper bounds %.2f%% and %.2f%%" % (g5["kept"][0], g5["bounds"]["pooled"][1], g5["bounds"]["mean"][1]), "(D) %.2f pp [%.2f, %.2f]" % tuple(A5["check"]["check_minus_margin"]), "%d checkpoints. (4) does not hold: up to %.2f%%" % (LOCK5["EXPECTED"]["3 the check keeps more than 70% on at least 16"][0], LOCK5["EXPECTED"]["4 fewer than 2% of the kept are wrong wherever half or more is kept"][0]),
     "Kept {kept:,}, of which {wrong_among_kept} are wrong; {wrong_among_largest_margins:,} wrong among as many with the largest |m_1|. Errors without rejection: local GGN {local_GGN:,}, m_1 {one_slope:,}, m_2 {two_slopes}.".format(**A5["counts"]),
     "[%.1f, %.1f] pp for the advantage of m_1 over local GGN, [%.1f, %.1f] pp for that of m_2 over m_1, [%.1f, %.1f]%% for the coverage of the check and [%.2f, %.2f]%% for the error among the kept" % (-w1[1], -w1[0], -w2[1], -w2[0], *wk, *wr),
     "is %.2f%%, or %.2f%% if checkpoints with a coverage below one half are rejected" % (k5["bound_if_checkpoints_are_a_sample"], A5["with_guard"]["t_bound_mean"]), where=U)
bs = [L["build_up"]["Own Swin-B, seed %d" % i] for i in range(1, 7)]
need(SUPP, "it has reached %.0f%%, %.0f%% and %.0f%% of its final value with seed 2 and %.0f%%, %.0f%% and %.0f%% with seed 3" % tuple(100 * x for i in (2, 3) for x in L["build_up"]["Own DeiT-B, seed %d" % i]), "it reaches %.0f%% to %.0f%% at mid-ray and %.0f%% to %.0f%% at t=3/4" % tuple(100 * f(x[k] for x in bs) for k in (1, 2) for f in (min, max)),
     "keeps %.1f%% and %.1f%% of the comparisons with seeds 2 and 3" % (q["Own DeiT-B, seed 2"][0], q["Own DeiT-B, seed 3"][0]), "an upper bound of %.2f%%, and of %.2f%% without these two seeds" % (g["own DeiT-B"]["bounds"]["pooled"][1], g["own DeiT-B"]["guard"]["bounds"]["pooled"][1]), where=U)
lp = L["later_place"]
assert len(lp["better_at_three_quarters"]) == 7 and lp["better_at_half"] == 11 and sum(x.startswith("Own DeiT") for x in lp["better_at_three_quarters"]) == 5 and sum(x.startswith("Own Swin") for x in lp["better_at_three_quarters"]) == 1
t2 = [r["checkpoint"] for r in LC if int(r["two_slopes"]) >= min(int(r["slope"]), int(r["slope_three_quarters"]))]
assert t2 == ["Own DeiT-B, seed 2"]
r = next(r for r in LC if r["checkpoint"] == t2[0])
cq, o5 = I5["control"], L["several_slopes"]["one_sided"]
need(SUPP, "(%.1f%% against %.1f%%)" % (int(r["slope_three_quarters"]) / 20.48, int(r["two_slopes"]) / 20.48), "in {} of {:,} comparisons (11 checkpoints, E2), {} of {:,} (E3) and {} of {:,} (6 checkpoints, E2)".format(*(cq[p][k] for p in ("11/E2", "11/E3", "ext/E2") for k in ("sign_differs_from_reference", "n"))),
     "Q_2 gives %.1f%% instead of %.1f%%" % (I5["error with two intervals"], I5["error"][0]), "is about %.0f times that of |V| here, against %.0f to %.0f times" % (I5["median_absB_over_absV"], *(f(N["residual"][p]["median_absB_over_absV"] for p in I) for f in (min, max))),
     "raises the coverage from %.1f%% to %.1f%% with an error of %.2f%%" % (G5["kept"][0], 100 * o5["kept"] / G5["comparisons"], 100 * o5["wrong"] / o5["kept"]), "which is at most %.2f CE" % L["largest_mean_loss_change"], "whereas that of local GGN rises to %.0f%%" % L["size"]["0.01"]["local_GGN"], where=U)
assert max(cq[p]["error_estimate"] - cq[p]["error_reference"] for p in cq) < .5 and 100 * o5["wrong"] / o5["kept"] < risk5
se = [L["size"][k]["slope"] for k in ("0", "0.0001", "0.001", "0.01")]
assert se == sorted(se, reverse=True)
q = {x["name"]: 100 * float(x["last_relative_change_of_displacement"]) for x in REG5 if x["full_ray_settled"] == "no"}
assert set(q) == {"DeiT-L-APE", "Swin-B-RoPE", "Own Swin-B, seed 6"} and all(float(x["last_relative_change_of_displacement"]) < .01 for x in REG5 if x["full_ray_settled"] == "yes")
need(SUPP, "by %.1f%% on DeiT-L-APE, by %.1f%% on Swin-B-RoPE and by %.2f%% on our Swin-B with seed 6" % (q["DeiT-L-APE"], q["Swin-B-RoPE"], q["Own Swin-B, seed 6"]), "For %d of the {:,} comparisons".format(G5["comparisons"]) % P1["audited_contrasts"], where=U)
assert [x["weights_evidence"] for x in REG5].count("digest equals the published file") == 6 and len(REG5) == 18
own = [x for x in REG5 if x["name"].startswith("Own")]          # our own models, with the seeds and the accuracy of their public model cards
assert len(own) == 12 and all(x["weights_evidence"] == "digest equals the one on the model card" and x["identifier"].startswith("djokobandjur/") for x in own) and [x["training_seed"] for x in own[:6]] == [x["training_seed"] for x in own[6:]] and len({x["training_seed"] for x in own}) == 6
top1 = [[int(x["top1_correct_of_50000"]) / 500 for x in own if a in x["name"]] for a in ("DeiT-B", "Swin-B")]
need(SUPP, "is %.2f%% to %.2f%% for the DeiT-B and %.2f%% to %.2f%% for the Swin-B models" % tuple(f(v) for v in top1 for f in (min, max)), "Twenty-eight digests equal those of the public files, and those of our own %d models equal the digests on their model cards" % len(own), where=U)
assert sum("published" in x["weights_evidence"] for x in REG + REG5) == 28 and [x["name"] for x in REG + REG5 if "published" not in x["weights_evidence"] and x not in own] == ["MoCo v3 ViT-B"]
large = [x["name"] for x in REG + REG5 if any(k in x["identifier"] for k in ("in22k_ft_", "in21k_ft_")) or x["name"].startswith("DINOv2")]          # pretrained on more than ImageNet-1K
assert large == ["BEiT-B", "DINOv2 APE", "DINOv2 ALiBi", "AugReg ViT-L"]
need(MAIN, "Four of them, BEiT-B, AugReg ViT-L and the two DINOv2 checkpoints, were pretrained on larger collections")
need(SUPP, "Four were pretrained on larger collections: BEiT-B on ImageNet-22K, AugReg ViT-L on ImageNet-21K, and the DINOv2 backbone", where=U)
Z = N["second_order_steps"]
v, c, w = ([f(Z[p]) for p in P5] for f in (lambda z: z["error"]["two"][0], lambda z: z["score"]["1"]["coverage"][0], lambda z: z["score"]["1"]["risk"][0]))
assert all(Z[p]["error"]["one"] == R[p]["local_Hessian"]["error"] and Z[p]["two_minus_m1"][0] > 0 for p in P5)
need(MAIN, "they misorder %.1f%% to %.1f%% of comparisons, that slope %.1f%% to %.1f%%" % (min(v), max(v), min(s), max(s)))
v = [100 * Z[p]["score_at_coverage_of_check"]["wrong"] / Z[p]["score_at_coverage_of_check"]["kept"] for p in P5]
u = [Z[p]["two_minus_m1"][0] for p in P5]
need(SUPP, "misorder %.1f to %.1f pp more comparisons" % (min(u), max(u)), where="supplement text")
need(SUPP, "as many comparisons as the check, %.1f%% to %.1f%% of them are wrong" % (min(v), max(v)), where="supplement text")
# --- the fourth locked test: weights at a quarter of the targets, and its follow-up at the full targets
W = json.loads((HERE / "weights12_numbers.json").read_text())
LOCK6, GATE6, LOCKF, COMP = (json.loads((ROOT / "locked_test/E6" / f).read_text()) for f in ("e5b_result.json", "gates.json", "e5b_full_result.json", "e5b_full_comparison.json"))
WC, WF, RAY6, RAYF = (list(csv.DictReader(open(f))) for f in (HERE / "weights12_by_checkpoint.csv", HERE / "weights12_full_by_checkpoint.csv", ROOT / "data/E6_weights_rays.csv", ROOT / "data/E6_weights_full_rays.csv"))
word = {"local GGN": "local GGN", "one slope": "slope at 1/2 (m1)", "two slopes": "two slopes (m2)", "outer slopes": "outer slopes (m3)", "clean slope": "clean slope", "always Full": "always Full", "integrated GGN, estimate": "integrated GGN, estimated", "loss at 1/2": "loss at 1/2", "slope at 1/4": "slope at 1/4", "slope at 3/4": "slope at 3/4", "m1 + c": "m1 + c"}
near6 = lambda a, b: np.allclose(a, b, atol=1e-9)
for part, G, LK6 in (("test", W["groups"], LOCK6), ("follow-up", W["full"]["groups"], LOCKF)):
    for k, v in G.items():          # weights12.py gives the numbers of the locked program at both sizes
        m = LK6[k]["main"]
        assert all(near6(v["errors"][a], m["errors"][b]) for a, b in word.items()) and near6(v["slope_minus_GGN"], m["primary"]["pooled"]) and near6(v["kept"], m["check"]["kept"]) and near6(v["risk"], m["check"]["error_among_kept"]) and near6(v["bounds"]["pooled"][1], m["check"]["upper_bound"])
        assert [v["counts"][x] for x in ("local GGN", "one slope", "two slopes")] == [m["counts"][x] for x in ("local_GGN", "one_slope", "two_slopes")] and [v[x] for x in ("repaired", "introduced", "n_kept", "n_wrong_kept", "wrong_among_largest_margins")] == [m["counts"][x] for x in ("repaired", "introduced", "kept", "wrong_among_kept", "wrong_among_largest_margins")]
        for a, b in (("slope against local GGN", "primary"), ("two slopes against one", "two_slopes_minus_one"), ("outer slopes against two", "outer_slopes_minus_two")):
            assert near6([v["tests"][a][x] for x in ("mean", "p", "better", "worse")], [m[b][x] for x in ("mean_over_models", "p", "better", "worse")])
        assert m["primary"]["SUPPORTED"] and all(y for _, y in m["EXPECTED"].values()) and all(x == 12 for x, _ in m["EXPECTED"].values()) and m["models"] == 12 and LK6[k]["failed_audits"] == (2 if (part, k) == ("follow-up", "mlp") else 0)
        assert m["SECONDARY"] == ({"1_check": True, "2_two_slopes": k == "qkv", "3_check_against_margin": True, "4_outer_slopes": False} if part == "test" else dict.fromkeys(m["SECONDARY"], True)) and len(m["SECONDARY"]) == 4
for k in GATE6:
    assert GATE6[k]["DECISION"] == "go" and GATE6[k]["factor"] == .25 == W["factor"] and GATE6[k]["steps"] == 200 and W["full"]["factor"] == 1
    a, b, c = W["full"]["groups"][k], W["between"][k], COMP[k]          # and those of the program that compares the two sizes
    assert all(near6([x["part"], x["local_GGN_wrong"], x["slope_wrong"], 1e6 * x["local_GGN_median_abs_error"], 1e6 * x["slope_median_abs_error"]], [y["part_of_the_full_target"], y["local_GGN"][0], y["slope"][0], 1e6 * y["median_error_local_GGN"], 1e6 * y["median_error_slope"]]) for x, y in zip(b["curve"], c["2_curve"])) and len(b["curve"]) == len(c["2_curve"]) == 6
    assert near6(list(b["exponents_from_a_sixteenth"].values()), list(c["2_exponents"]["1/16 to 1"].values())) and near6(b["growth"]["local GGN"], c["3_growth"]["local_GGN"]) and near6(b["growth"]["one slope"], c["3_growth"]["slope"]) and near6(list(b["overlap"].values()), list(c["7_overlap"].values()))
    assert (a["integration"]["corrected"], a["integration"]["introduced"]) == (c["4_integration"]["corrected"], c["4_integration"]["introduced"]) and c["1_wording"]["whole_interval_above_5_percent"] == (k == "qkv") and near6([W["full"]["rise"]["at most 0.08 on E6, " + k][x] for x in ("local_GGN", "slope")], [c["6_rise"]["at most 0.08 CE on E6"][x][0] for x in ("local_GGN", "slope")])
q, m, Q, M = W["groups"]["qkv"], W["groups"]["mlp"], W["full"]["groups"]["qkv"], W["full"]["groups"]["mlp"]
two, full = (lambda f: (f(q), f(m))), (lambda f: (f(Q), f(M)))
four = lambda f: (f(q), f(Q), f(m), f(M))          # columns of the tables
hp = [x[k]["main"]["primary"]["p_holm"] for x in (LOCK6, LOCKF) for k in ("qkv", "mlp")]
assert len(set(hp)) == 1 and "%.3f" % hp[0] == "0.001"
# the paper
ends = lambda v: "\\ci{[%.2f, %.2f]}" % tuple(v[1:])
for lab, f in (("Local GGN, $P_0$", lambda x: x["errors"]["local GGN"]), ("Integrated GGN^{\\,a}", lambda x: x["errors"]["integrated GGN, estimate"]), ("Slope at 1/2, $m_1$", lambda x: x["errors"]["one slope"]), ("Two slopes, $m_2$", lambda x: x["errors"]["two slopes"]), ("Kept by the check", lambda x: x["kept"])):
    need(MAIN, "%s & %.2f & %.2f & %.2f & %.2f\\\\ & %s & %s & %s & %s\\\\" % (lab, *four(lambda x: f(x)[0]), *four(lambda x: ends(f(x)))))
need(MAIN, "$m_1$ better on & %d of 12 & %d of 12 & %d of 12 & %d of 12\\\\" % four(lambda x: x["tests"]["slope against local GGN"]["better"]),
     "Wrong among kept & %.2f & %.2f & %.2f & %.2f\\\\ & %s & %s & %s & %s\\\\" % (*four(lambda x: x["risk"][0]), *four(lambda x: "\\ci{{{} of {:,}}}".format(x["n_wrong_kept"], x["n_kept"]))),
     "12 checkpoints and {:,} comparisons in each column".format(q["comparisons"]), "{:.1f} to {:.1f} million weights".format(*(x / 1e6 for x in W["weights"])), "{:,} (--) & Fourth locked test".format(sum(four(lambda x: x["comparisons"]))))
e1 = lambda x: ("%.1f" % x["errors"]["local GGN"][0], "%.1f" % x["errors"]["one slope"][0])
need(MAIN, "lowers the error of local GGN from %s%% to %s%% (attention) and from %s%% to %s%% (MLP) at the larger of two sizes" % (*e1(Q), *e1(M)),
     "local GGN misorders %s%% of the QKV pairs and %s%% of the MLP pairs, and the slope %s%% and %s%%" % (e1(Q)[0], e1(M)[0], e1(Q)[1], e1(M)[1]), "the slope %s%% and %s%%. The hardest case is QKV on Swin V2-T" % (e1(Q)[1], e1(M)[1]))
need(SUPP, "In %.0f%% of its errors local GGN favors S1 although Full does more damage" % L["local_errors_that_favor_S1"], "The medians over checkpoints at the full targets are %.1f%% for local GGN and %.1f%% for $m_1$ on QKV and %.1f%% and %.1f%% on MLP" % tuple(x["median_over_checkpoints"][k] for x in (Q, M) for k in ("local GGN", "one slope")), where="supplement text")
top = {(r["group"], r["checkpoint"]): [100 * int(r[k]) / int(r["comparisons"]) for k in ("local_GGN", "one_slope", "kept")] + [100 * int(r["wrong_kept"]) / int(r["kept"])] for r in WF}
worst = max(top, key=lambda k: top[k][0])
assert worst == ("qkv", "Swin V2-T") and max(top, key=lambda k: top[k][1]) == worst and min(top, key=lambda k: top[k][2]) == worst
need(MAIN, "The hardest case is QKV on Swin V2-T, with %.0f%% against %.0f%%" % tuple(top[worst][:2]), "remains a good guide and orders %.0f%% of the pairs correctly" % (100 - M["errors"]["local GGN"][0]), "On Swin V2-T it keeps %.0f%% of the QKV orderings with %.1f%% wrong" % tuple(top[worst][2:]),
     "The check keeps at least %.0f%% of the orderings, and at most %.2f%% of these are wrong" % (min(four(lambda x: x["kept"][0])), max(four(lambda x: x["risk"][0]))), "to %.1f%% and %.1f%% at the full targets. There all eight secondary criteria are met, at a quarter of the targets five of them" % full(lambda x: x["errors"]["two slopes"][0]))
left = four(lambda x: 100 - 100 * x["integration"]["corrected"] / x["counts"]["local GGN"])
every = [100 * I[p]["wrong_in_both"] / I[p]["local_wrong"] for p in I] + [100 - 100 * I5["corrected"] / G5["counts"]["local GGN"]] + list(left)          # all panels, positional parameters and weights
assert len(every) == 10
need(MAIN, "leaves %.0f%% to %.0f%% of the local errors" % (min(every), max(every)))
ex = [W["between"][k]["exponents_from_a_sixteenth"] for k in ("qkv", "mlp")]
need(MAIN, "leaves %.0f%% to %.0f%% of the local errors in place. From one sixteenth" % (min(left), max(left)), "grows as \\lambda^{%.2f (QKV) and \\lambda^{%.2f (MLP) and that of the slope as \\lambda^{%.2f and \\lambda^{%.2f" % (*(x["local_GGN"] for x in ex), *(x["slope"] for x in ex)),
     "$p=%.3f$ after Holm correction" % hp[0])
assert all(x["slope_wrong"] < y["local_GGN_wrong"] for v in W["between"].values() for x, y in [(v["curve"][5], v["curve"][4])]) and all(b["local_GGN_wrong"] > a["local_GGN_wrong"] for v in W["between"].values() for a, b in ((v["curve"][0], v["curve"][1]), (v["curve"][1], v["curve"][2]), (v["curve"][3], v["curve"][4]), (v["curve"][4], v["curve"][5])))
# the same rays at both sizes, and the weights of the registries
known = {x["name"]: x["weights_sha256"] for x in REG + REG5}
code = {"beit_base": "BEiT-B", "beitv2_base": "BEiT v2-B", "swinv2_tiny": "Swin V2-T", "medium_reg1": "Medium APE", "deit_base": "DeiT-B", "moco_v3_base": "MoCo v3 ViT-B", "dinov2_small_reg4": "DINOv2 APE", "augreg_vit_small": "AugReg ViT-S", "relpos_small": "RelPos-S", "swin_tiny": "Swin-T-RPB", "rope_mixed_deit_base": "RoPE-Mixed-B", "own_deit_P1": "Own DeiT-B, seed 1"}
assert len(RAY6) == 24 and all(x["weights_sha256"] == known[code[x["model"]]] for x in RAY6) and W["classes on E6"] == 616
same = ("model", "group", "weights_sha256", "S1_sha256", "Full_sha256", "dimension")
assert {tuple(x[k] for k in same) for x in RAY6} == {tuple(x[k] for k in same) for x in RAYF} and max(abs(float(x["rho_%s_%s" % (r, c)]) - t * f) for v, f in ((RAY6, .25), (RAYF, 1)) for x in v for r in ("S1", "Full") for c, t in (("layer", .03), ("output", .05))) <= 2e-5
# the supplement: the test
U = "supplement text"
pr, pf = ([x[k]["main"] for k in ("qkv", "mlp")] for x in (LOCK6, LOCKF))
rg = [GATE6[k]["largest_rise_of_the_development_loss"] for k in ("qkv", "mlp")]
one = {(r["group"], float(r["factor"]), r["model"]): r for r in csv.DictReader(open(ROOT / "locked_test/E6/first_phase_rays.csv"))}          # the three rounds of the first phase
up = {k: max(float(r[c]) for c in r if c.startswith("dev_")) - float(r["clean_dev_ce"]) for k, r in one.items()}
last = {k: (float(r["best_200"]) - float(r["best_100"])) / (float(r["best_200"]) - float(r["clean_dev_ce"])) for k, r in one.items()}
assert len(one) == 12 and all((up[k] > .08) == (k[2] == "augreg_vit_base" and k[1] > .25) for k in up) and [k for k in last if last[k] > .03] == [("mlp", 1.0, "augreg_vit_base")] and all(near6(up[(g, .25, n)], GATE6[g]["largest_rise_of_the_development_loss"][n]) for g in GATE6 for n in ("augreg_vit_base", "swin_base"))
need(SUPP, "was %.3f and %.3f CE with a factor of 1, and %.3f and %.3f CE with 1/2" % tuple(up[(g, f, "augreg_vit_base")] for f in (1.0, .5) for g in ("qkv", "mlp")), "On Swin-B no ray raised the mean loss by more than %.3f CE in any of the three rounds" % max(v for k, v in up.items() if k[2] == "swin_base"), "(the last doubling added %.1f%% of the rise)" % (100 * last[("mlp", 1.0, "augreg_vit_base")]), where=U)
criterion = lambda x: "%.2f and %.2f, with 12 of 12 checkpoints better in both groups and p=%.4f before and %.4f after" % (*(v["primary"]["mean_over_models"] for v in x), x[0]["primary"]["p"], hp[0])
counts = lambda f: "Kept {:,} and {:,}; {} and {} wrong among as many with the largest |m_1|. Errors without rejection: local GGN {:,} and {:,}, m_1 {} and {}, m_2 {} and {}, m_3 {} and {}.".format(*f(lambda x: x["n_kept"]), *f(lambda x: x["wrong_among_largest_margins"]), *(y for k in ("local GGN", "one slope", "two slopes", "outer slopes") for y in f(lambda x: x["counts"][k])))
kept6 = lambda f: "(1) Kept %.2f%% and %.2f%%, %d and %d wrong among them" % (*f(lambda x: x["kept"][0]), *f(lambda x: x["n_wrong_kept"]))
need(SUPP, "was then %.3f and %.3f CE on AugReg ViT-B and %.3f and %.3f CE on Swin-B" % (*(x["augreg_vit_base"] for x in rg), *(x["swin_base"] for x in rg)), criterion(pr), kept6(two),
     "(2) %.2f (p=%.3f) and %.2f (p=%.3f). Met for QKV only" % tuple(y for x in pr for y in (x["two_slopes_minus_one"]["mean_over_models"], x["two_slopes_minus_one"]["p"])),
     "(3) %s and %s. Met" % tuple(iv(x["check"]["minus_margin"]) for x in pr), "(4) %.2f (p=%.3f) and %.2f (p=%.3f). Met in neither" % tuple(y for x in pr for y in (x["outer_slopes_minus_two"]["mean_over_models"], x["outer_slopes_minus_two"]["p"])), counts(two), where=U)
# the supplement: the follow-up
b2, b4 = ([(x[k]["mean_over_models"], x[k]["p"]) for x in pf] for k in ("two_slopes_minus_one", "outer_slopes_minus_two"))
assert b2[0][1] == b2[1][1]
need(SUPP, criterion(pf), kept6(full), "(2) %.2f and %.2f (p=%.4f in both groups)" % (b2[0][0], b2[1][0], b2[0][1]), "(3) %s and %s. (4)" % tuple(iv(x["check"]["minus_margin"]) for x in pf), "(4) %.2f (p=%.3f) and %.2f (p=%.3f). All four met in both groups" % (*b4[0], *b4[1]), counts(full),
     "The interval of local GGN is [%.2f, %.2f] for QKV, above the threshold, and [%.2f, %.2f] for MLP, below it" % tuple(v for x in (Q, M) for v in x["errors"]["local GGN"][1:]), "which takes %.1f to %.1f times the norm" % tuple(W["norm at the full targets over norm at a quarter"]), where=U)
low = dict(zip(("GGN", "m1"), (((3, 9), (2, 5)), ((1, 3), (.3, 2)))))          # forecast ranges of the plan
assert all(a <= x["errors"][k][0] <= b for n, k in (("GGN", "local GGN"), ("m1", "one slope")) for x, (a, b) in zip((Q, M), low[n]))
h6 = [W["half"][k] for k in ("qkv", "mlp")]
need(SUPP, "There local GGN misorders %.2f%% and %.2f%% of the comparisons and m_1 %.2f%% and %.2f%%, and the check keeps %.1f%% and %.1f%% with %d and %d wrong among them" % (*(100 * x[k] / x["comparisons"] for k in ("local_GGN", "one_slope", "kept") for x in h6), *(x["wrong_kept"] for x in h6)), where=U)
# the supplement: parts of the panel, mechanism, size
hard6 = [x[k]["without_BEiT-B_and_Swin_V2-T"]["primary"] for x in (LOCK6, LOCKF) for k in ("qkv", "mlp")]
less = [x["primary"]["largest_p_without_one_model"] for x in pr + pf]
share = lambda t: min(100 * int(r["kept"]) / int(r["comparisons"]) for r in t)
audits = [sum(x[k]["audited_rays"] for k in ("qkv", "mlp")) for x in (LOCK6, LOCKF)]
need(SUPP, "p stays at %.3f whichever single checkpoint is left out, and it is %.3f without BEiT-B and Swin V2-T" % (less[0]["p"], hard6[0]["p"]), "All {:,} controls of the measurement passed at a quarter of the targets and {:,} of {:,} at the full targets".format(audits[0], audits[1] - LOCKF["mlp"]["failed_audits"], audits[1]),
     "keeps at least %.1f%% of the comparisons on every checkpoint in the test and at least %.1f%% in the follow-up" % (share(WC), share(WF)), "{:,} of the {:,} on E6 at each of the two sizes".format(audits[0] // 2, q["comparisons"] + m["comparisons"]), where=U)
assert len({x["p"] for x in less}) == len({x["p"] for x in hard6}) == 1 and all(not x["check_with_guard"]["rejected_models"] for x in pr + pf) and all("only_settled_searches" not in x["qkv"] for x in (LOCK6, LOCKF))
w = LOCKF["mlp"]["without_failed_audits"]["counts"]
assert all(w[k] == LOCKF["mlp"]["main"]["counts"][k] for k in ("local_GGN", "one_slope", "two_slopes", "wrong_among_kept")) and audits[0] == audits[1] == 2016
need(SUPP, "corrects {} of the {} local errors for QKV and {} of the {} for MLP and introduces {} and {} new ones".format(*(y for x in (q, m) for y in (x["integration"]["corrected"], x["counts"]["local GGN"])), *two(lambda x: x["integration"]["introduced"])),
     "At the full targets it corrects {} of {:,} and {} of {} and introduces {} and {}".format(*(y for x in (Q, M) for y in (x["integration"]["corrected"], x["counts"]["local GGN"])), *full(lambda x: x["integration"]["introduced"])),
     "is %.0f and %.0f times that of |V| in the test and %.1f and %.1f times in the follow-up" % (*two(lambda x: x["integration"]["median_absB_over_absV"]), *full(lambda x: x["integration"]["median_absB_over_absV"])),
     "the exponents %.2f and %.2f and that of the slope %.2f and %.2f, between" % (*two(lambda x: x["radius"]["exponent"]["local_GGN"]), *two(lambda x: x["radius"]["exponent"]["slope"])), "they are %.2f and %.2f for local GGN and %.2f and %.2f for the slope" % (*full(lambda x: x["radius"]["exponent"]["local_GGN"]), *full(lambda x: x["radius"]["exponent"]["slope"])),
     "with the exponents %.2f and %.2f for local GGN and %.2f and %.2f for the slope" % (*(x["local_GGN"] for x in ex), *(x["slope"] for x in ex)), where=U)
grow = [W["between"][k]["growth"][r] for r in ("local GGN", "one slope") for k in ("qkv", "mlp")]
pc = W["positional"]["by_checkpoint"].values()
need(SUPP, "rises by %s and %s pp on the same images, that of m_1 by %s and %s pp" % tuple(iv(v) for v in grow), "median of |d| is %.4f and %.4f CE in the test and %.4f and %.4f CE in the follow-up" % (*two(lambda x: x["median_absd"]), *full(lambda x: x["median_absd"])), "and %.4f and %.4f CE in the follow-up. At the full targets the errors" % full(lambda x: x["median_absd_of_local_errors"]),
     "errs in %.1f%% of the comparisons on average (%.1f%% to %.0f%%), and in %.1f%% (%.1f%% to %.0f%%) if these rays are cut" % tuple(v for k in ("1", "0.25") for v in (W["positional"]["mean"]["local_GGN"][k], *(f(x["local_GGN"][k] for x in pc) for f in (min, max)))), where=U)
assert ["%.0e" % x["median_absd_of_local_errors"] for x in (q, m)] == ["6e-05", "1e-04"] and "%.1e" % m["median_absd_of_local_errors"] == "1.5e-04"
need(SUPP, "Among the errors of local GGN it is $6\\times10^{-5}$ and $1.5\\times10^{-4}$~CE in the test", "at the full targets, 12 checkpoints and {:,} comparisons in each column".format(q["comparisons"]), "Weight rays by checkpoint, {:,} comparisons in each group and at each size".format(int(WF[0]["comparisons"])), where=U)
R6 = W["full"]["rise"]
need(SUPP, "is %.1f times as large on A as on E6" % W["rise"]["median ratio A over E6, Full"], "(up to %.2f CE, for QKV). At the full targets the same rays reach %.2f CE" % (W["rise"]["largest on A"], R6["largest on A"]), "In the median Full raises the mean loss on E6 by %.3f CE in the test and by %.3f CE in the follow-up" % (W["rise"]["median on E6, Full"], R6["median on E6, Full"]), "None of the 1,024 images has such an error, which with 95% confidence bounds the share of images with one at {:.2f}%".format(100 * (1 - .05 ** (1 / 1024))),
     "In %d of the %d combinations" % (R6["at most 0.08 on E6, qkv"]["cells"], R6["at most 0.08 on E6, qkv"]["of"]), "There local GGN misorders %.2f%% and %.2f%% and m_1 %.2f%% and %.2f%%. The two sets" % tuple(R6["at most 0.08 on E6, " + g][k] for k in ("local_GGN", "slope") for g in ("qkv", "mlp")), "gives d the sign of the shorter ones in %.1f%% and %.1f%% of the comparisons" % tuple(W["between"][k]["overlap"]["same_sign"] for k in ("qkv", "mlp")), where=U)
assert R6["at most 0.08 on E6, mlp"]["cells"] == R6["at most 0.08 on E6, qkv"]["cells"] and m["n_wrong_kept"] == 0 and max(top_ for top_ in (float(r["A_%s_%s" % (a, c)]) for r in WF if r["checkpoint"] == "Swin V2-T" for a in ("S1", "Full") for c in ("layer", "output"))) == R6["largest on A"]
assert W["rise"]["above 0.08 on A"] == ["Swin V2-T, qkv"] and W["search"]["largest_share_added_by_the_last_100_steps"] < 2e-4 and 1 - W["search"]["smallest_second_best_start"] < 2e-4
dims = {k: sorted({int(x["dimension"]) for x in RAY6 if x["group"] == k}) for k in ("qkv", "mlp")}
need(SUPP, "%s matrices with %.1f to %.1f million entries for QKV and %s matrices with %.1f to %.1f million for MLP" % (*{x["layers"] for x in RAY6 if x["group"] == "qkv"}, dims["qkv"][0] / 1e6, dims["qkv"][-1] / 1e6, *{x["layers"] for x in RAY6 if x["group"] == "mlp"}, dims["mlp"][0] / 1e6, dims["mlp"][-1] / 1e6), where=U)
# --- recalibration
v = [100 * N["recalibration"][p]["label_changes"] / N["recalibration"][p]["pairs"] for p in N["recalibration"]]
need(SUPP, "%.1f%% to %.1f%% of image--checkpoint pairs" % (min(v), max(v)), where="supplement text")
# --- mechanism study: the tables of contrasts and paths of the supplement and the sentences of Section 5.2
PATH = list(csv.DictReader(open(ROOT / "data/mechanism_paths.csv")))
ray = {(r["checkpoint"], r["calibration"], r["ray"]): {k: 1e3 * float(r[k]) for k in ("D", "L", "I_G", "I_R")} for r in PATH}
assert len(ray) == len(PATH) == 22


def contrast(name, cal, full):
    f, o = ray[(name, cal, full)], ray[(name, cal, "S1")]
    v = {k: f[k] - o[k] for k in f}
    return dict(dL=v["L"], dG=v["I_G"], P=v["L"] + v["I_G"], B=v["I_R"], d=v["D"], ratio=-v["I_R"] / (v["L"] + v["I_G"]))


swin = {c: [contrast("Swin-T-RoPE", c, "F%d" % i) for i in range(5)] for c in ("centered", "raw")}
small = {c: contrast("RoPE-Axial-S", c, "F0") for c in ("raw", "centered")}
aug = contrast("AugReg ViT-B", "raw", "Full")
rows2 = [("Swin-T-RoPE, F%d" % i, v, 2) for i, v in enumerate(swin["centered"])] + [("RoPE-Axial-S, " + c, small[c], 3) for c in small] + [("AugReg ViT-B", aug, 2), ("DeiT-L, RoPE and APE", contrast("DeiT-L, mixed RoPE and APE", "raw", "Full"), 2)]
for lab, v, dec in rows2:
    need(SUPP, "%s & %s & %.2f\\\\" % (lab, " & ".join("%.*f" % (dec, v[k]) for k in ("dL", "dG", "P", "B", "d")), v["ratio"]), where="table of contrasts")
for r in PATH:
    v, c = ray[(r["checkpoint"], r["calibration"], r["ray"])], 100 * float(r["closure"])
    need(SUPP, "%s & %s & %s & %s & %s & %s\\\\" % (r["checkpoint"], r["calibration"], r["ray"], " & ".join("%.3f" % v[k] for k in ("D", "L", "I_G", "I_R")), "%.2f%%" % c if c >= .005 else "<0.01%", "yes" if r["met"] == "True" else "no"), where="path table")
t = [v["ratio"] for v in swin["centered"]]
a, b = (ray[("Swin-T-RoPE", "centered", k)] for k in ("S1", "F0"))
need(SUPP, "(%.2f against %.2f, in 10^{-3 CE) but the smaller damage (%.2f against %.2f), because its residual is negative (%.2f) and that of Full is positive (%+.2f)" % (a["L"] + a["I_G"], b["L"] + b["I_G"], a["D"], b["D"], a["I_R"], b["I_R"]), where="supplement text")
need(MAIN, "%.2f to %.2f times as large as" % (min(t), max(t)),
     "supplies %.0f%% of the curvature contrast" % (100 * aug["B"] / (aug["B"] + aug["dG"])))
assert all(v["dL"] < 0 < v["d"] and v["P"] < 0 < v["B"] for c in swin.values() for v in c) and all(v["P"] < 0 < v["d"] for v in small.values())
assert all(50 < abs(v[k] / u[k]) < 1000 for v in swin["centered"] for u in small.values() for k in ("dL", "P", "B", "d"))          # "about two orders of magnitude"
moco = ray[("MoCo v3 ViT-B", "native", "H")]
need(SUPP, "In units of 10^{-3 CE, its ray H raises the loss by %.3f. The clean slope contributes %.3f" % (moco["D"], moco["L"]), "The integrated residual is %+.3f, with the opposite sign" % moco["I_R"], where="supplement text")
# --- supplement: every generated row, and the sentences that quote numbers
for f in sorted((HERE / "tables").glob("*.tex")):
    for line in f.read_text().split("\n"):
        if line.strip():
            need(SUPP, line, where="supplement " + f.stem)
def exploratory():
    """The comparisons of extra_rules.py and the times of the follow-up measurements."""
    r = EXTRA["repairs"]["all"]
    assert r["errors"] == all5["local_wrong"] and r["V alone"] + r["either"] == all5["corrected"] and r["introduced by V"] == all5["introduced"] and all(EXTRA["repairs"][p]["resolved"] == N["panels"][p]["resolved"] for p in P5 if "resolved" in N["panels"][p])
    need(MAIN, "In {:.0f}% of {:,} wrong local orderings the residual alone restores the right order, in {:.0f}% the variation of GGN alone".format(100 * r["B alone"] / r["errors"], r["errors"], 100 * r["V alone"] / r["errors"]),
         "repairs {:,} errors ({:.0f}%) that the variation of GGN does not repair, and the converse holds for {} ({:.0f}%). Either term suffices in {} cases, and {} need both".format(r["B alone"], 100 * r["B alone"] / r["errors"], r["V alone"], 100 * r["V alone"] / r["errors"], r["either"], r["both"]))
    q = EXTRA["losses"]
    six = [q[p] for p in (*P5, "later/E5")]
    assert len(q) == 10 and all(v["m1"] < min(v["loss at 1/2"], v["quadratic"]) for v in q.values())
    far = [v for v in q.values() if "secant" in v]
    assert len(far) == 8 and all(v["secant"] < v["m1"] and v["m2"] < min(v[k] for k in ("loss at 3/4", "secant", "cubic")) for v in far)
    s = EXTRA["path sums"]          # averages over t = k/m
    assert all(s[p]["k/2"]["wrong"] > s[p]["m1"]["wrong"] > s[p]["k/4"]["wrong"] for p in s) and all(abs(s[p]["k/4"]["wrong"] - s[p]["m2"]["wrong"]) < .2 for p in ("11/E2", "11/E3")) and 1.9 < s["ext/E2"]["k/4"]["wrong"] / s["ext/E2"]["m2"]["wrong"] < 2.1
    e = lambda p, k: s[p][k]["median_abs_error"]
    assert all(e(p, "k/4") < e(p, "m1") < e(p, "k/2") and e(p, "k/16") < e(p, "m2") < e(p, "k/8") for p in ("11/E2", "11/E3")) and e("ext/E2", "k/8") < e("ext/E2", "m1") < e("ext/E2", "k/4") and e("ext/E2", "m2") < e("ext/E2", "k/16")
    assert all(1.6 < e(p, "k/%d" % m) / e(p, "k/%d" % (2 * m)) < 2.3 for p in s for m in (1, 2, 4, 8))          # "falls only as 1/m"
    z = EXTRA["score on m1"]
    v, w = [100 * z[p]["wrong"] / z[p]["kept"] for p in SP], [100 * z[p]["wrong, check"] / z[p]["kept"] for p in SP]
    need(MAIN, "%.1f%% to %.1f%% of them are wrong on the five panels with Hessians, against %.1f%% to %.1f%%" % (min(v), max(v), min(w), max(w)))
    need(SUPP, "%.1f%%, %.1f%%, %.1f%%, %.1f%% and %.1f%% of them are wrong (in the order of" % tuple(v), "against %.1f%%, %.1f%%, %.1f%%, %.1f%% and %.1f%% for the check" % tuple(w), where="supplement text")
    assert all(z[p]["wrong, check"] == K[p]["kept"]["one"]["wrong"] and z[p]["kept"] == K[p]["kept"]["one"]["kept"] for p in P5)
    # --- times of the measurements for the follow-up of the fourth test
    run = list(csv.DictReader(open(ROOT / "locked_test/E6/measurement_times.csv")))
    full6, half6 = ([r for r in run if r["target"] == k] for k in ("full", "half"))
    assert len(full6) == len(half6) == 24 and all(int(r["comparisons"]) == 2048 for r in run) and all(r["comparisons_before_plan_lock_0756_utc"] == "0" and r["first_result_utc"] > "2026-12-27T07:56:59Z" for r in full6) and min(r["first_result_utc"] for r in full6).startswith("2026-12-27T08:40")


def parts():
    """Shares of the parts of a change. parts12.py has compared its numbers with the results of the locked programs."""
    S, A, E, C = PARTS["rays"], PARTS["rays, first 512 images"], PARTS["edits"], PARTS["cost"]["time"]
    order = [E[g + "/" + e] for e in ("q4", "p20") for g in ("qkv", "mlp")]
    six = [S[g]["median_error"] for g in ("qkv", "mlp")] + [{**x["median_error"], **x["further rules"]["median_error"]} for x in order]
    U = "supplement text"
    L6 = [x["LCA"] for x in six]
    assert abs(C["ig5"] / 5 - 1) < .01 and abs(C["m2"] / 2 - 1) < .01 and abs(C["clean"] - 1) < .01          # a gradient counts one unit
    for lab, r, time in (("Gradient at 0", "start", 1), ("Local GGN", "GGN", C["ggn"]), ("Local Hessian", "Hessian", C["hessian"]), ("Gradient at 1/2", "m1", 1), ("Gradient at 1", "end", 1), ("At 1/4 and 3/4", "m2", 2), ("Mean over k/4", "k4", 4), ("LCA: 0, 1/2, 1 \\cite{lan2019", "LCA", 3)):
        need(MAIN, lab + " & %.1f & " % time + " & ".join("%.*f" % (1 if x[r][0] > .1 else 2, x[r][0]) for x in six) + "\\\\", where="Table 6")
    better = [S[g]["tests"]["m1 against GGN"]["better_on"] for g in ("qkv", "mlp")] + [x["primary"]["better_on"] for x in order]
    assert set(better) == {11, 12} and "in all six columns, on 11 or 12 of the 12 checkpoints" in MAIN
    more = [x["restoring, further"] for x in order]
    back = lambda r: [{**x["restoring_one_block"]["rank_correlation"], **y["rank_correlation"]}[r][0] for x, y in zip(order, more)]
    for lab, r, time in (("Local GGN", "GGN", C["ggn"]), ("Gradient at 1/2", "m1", 1), ("Gradient at 1", "end", 1), ("Mean of these two", "k2", 2)):
        need(MAIN, lab + " & %.1f & -- & -- & " % time + " & ".join("%.2f" % v for v in back(r)) + "\\\\", where="Table 6")
    m, g, h = ([x["median_error"][r][0] for x in order] for r in ("m1", "GGN", "Hessian"))
    need(MAIN, "median errors of %.1f--%.1f%%, against %.1f--%.1f%% for clean-point GGN" % (min(m), max(m), min(g), max(g)), "median errors of %.1f%% to %.1f%%, local GGN with %.1f%% to %.1f%%" % (min(m), max(m), min(g), max(g)),
         "local GGN errs by %.1f%% (QKV) and %.1f%% (MLP), one gradient at the midpoint by %.1f%% and %.1f%%. For the removal of small weights the errors are %.1f%% and %.1f%% against %.1f%% and %.1f%%" % (*g[:2], *m[:2], *g[2:], *m[2:]),
         "With all three gradients of LCA the errors for four bits are %.1f%% and %.1f%%" % (L6[2][0], L6[3][0]))
    gain = PARTS["part of the gain of LCA over GGN that m1 brings"].values()
    st, eom = [x["median_error"]["start"][0] for x in order], (lambda r: [x["error_of_the_mean"][r] for x in order])
    model = lambda r, k="rank_correlation": [x["one_block_for_the_model"][r][k] for x in order]
    need(MAIN, "Over the six columns the middle one alone brings %.0f%% to %.0f%% of the gain of LCA over local GGN" % (min(gain), max(gain)), "lowers the error of the scores from %.0f%% to %.0f%% (attention) and from %.0f%% to %.0f%% (MLP). Local GGN costs more and errs by %.0f%% and %.0f%%" % (st[0], m[0], st[1], m[1], g[0], g[1]),
         "local GGN errs by %.1f%% to %.1f%% and the midpoint by %.1f%% to %.1f%%" % (min(eom("GGN")), max(eom("GGN")), min(eom("m1")), max(eom("m1"))),
         "also for the mean loss over the 256 images (%.2f to %.2f against %.2f to %.2f)" % (min(model("m1")), max(model("m1")), min(model("GGN")), max(model("GGN"))), "the {:,} attention heads or {:,} MLP neurons of a ViT-B".format(order[0]["units"]["deit_base"], order[1]["units"]["deit_base"]))
    assert all(abs(x["median_error"]["m2"][0] - y[0]) < .3 for x, y in zip(order, L6[2:])) and abs(3 / C["hessian"] - 1) < .05          # "come close to the three"; "about as long as the local Hessian"
    holm = [S[k]["locked"]["p_holm"] for k in S] + [x["primary"]["p_holm"] for x in order]
    assert max(holm) <= .002 and "(p\\le0.002 after Holm correction)" in MAIN and all(x["m1"][0] < x["k4"][0] for x in six) and all(abs(x["median_error_units"][r][0] / x["median_error"][r][0] - 1) < .17 for x in order for r in ("GGN", "Hessian", "m1", "m2"))
    better_by = lambda a, b: [x["tests"][a + " minus " + b]["above_zero_on"] for x in more]          # restoring a block
    tests = [x["tests"]["k2 minus " + b] for x in more for b in ("m1", "end")]
    assert all(a > b - .001 for a, b in zip(back("end"), back("m1"))) and all(a > max(b, c) and a > d - .001 for a, b, c, d in zip(back("k2"), back("m1"), back("end"), back("k5"))) and all(x["tests"]["k2 minus k5"]["p"] > .3 or x["tests"]["k2 minus k5"]["mean_over_models"] > 0 for x in more)
    own = [S[k]["own_estimate_below_10"] for k in S] + [{"share_of_cases": x["own_error_estimate_below_10"]["share_of_cases"], "error_above_10_among_them": x["own_error_estimate_below_10"]["error_of_m1_above_10_among_them"]} for x in order]
    need(MAIN, "in %.0f%% to %.0f%% of the cases, the true error exceeds 10%% in only %.1f%% to %.1f%%" % tuple(f(x[k][0] for x in own) for k in ("share_of_cases", "error_above_10_among_them") for f in (min, max)))
    top = max((v, k, x is order[0]) for x in order for k, v in x["mean_loss_change"].items())
    worst = [x["by_model"]["beitv2_base"][r] for x in order[:1] for r in ("start", "GGN", "Hessian", "m1", "m2", "k4")]
    worst += [order[0]["further rules"]["by_checkpoint"]["beitv2_base"][r] for r in ("LCA", "end")]
    assert top[1:] == ("beitv2_base", True) and min(worst) > 90 and all(v < .3 for x in order for k, v in x["mean_loss_change"].items() if v != top[0])
    need(MAIN, "Where four bits raise the mean loss by %.1f CE (QKV on BEiT v2-B)" % top[0])
    need(SUPP, "raises the mean loss by %.2f CE. There %d of the 256 cases stay unresolved" % (top[0], order[0]["unresolved_by_model"]["beitv2_base"]), where=U)
    # fifth test, supplement
    run, two = PARTS["plan of the run"], [A[k] for k in ("qkv", "mlp")]
    need(SUPP, "$m_1$: %s and %s" % (iv(run["qkv, m1"]["difference_in_points"], 1), iv(run["mlp, m1"]["difference_in_points"], 1)), "$m_2$: %s and %s" % (iv(run["qkv, m2"]["difference_in_points"], 1), iv(run["mlp, m2"]["difference_in_points"], 1)), "$p=%.4f$ before and %.4f after" % (run["qkv, m1"]["p"], run["qkv, m1"]["p_holm"]),
         "Ratio of the medians %.3f and %.3f, with 12 of 12 checkpoints better in both groups and $p=%.4f$ before and %.4f after" % (*(x["tests"]["m1 against GGN"]["ratio_of_medians"] for x in two), two[0]["tests"]["m1 against GGN"]["p"], two[0]["locked"]["p_holm"]),
         "(1) %.2f and %.2f ($p=0.0005$). (2) %.2f ($p=%.3f$) and %.2f ($p=%.3f$)" % (*(x["tests"]["m1 against Hessian"]["ratio_of_medians"] for x in two), *(v for x in two for v in (x["tests"]["m1 against k8"]["ratio_of_medians"], x["tests"]["m1 against k8"]["p"]))),
         "(3) %.2f and %.2f ($p=0.0005$). (4) %.1f%% against %.1f%% and %.1f%% against %.1f%%" % (*(x["tests"]["m2 against m1"]["ratio_of_medians"] for x in two), *(x["largest_block_named"][r][0] for x in two for r in ("m1", "GGN"))),
         "(5a) %.2f%% against %.2f%% and %.2f%% against %.2f%%" % tuple(x["two_changes_in_a_block"]["errors"][r][0] for x in two for r in ("m1", "GGN")), "(5b) Kept %.1f%% and %.1f%%, upper bounds %.2f%% and %.2f%%" % (*(x["two_changes_in_a_block"]["kept"][0] for x in two), *(x["two_changes_in_a_block"]["bound"] for x in two)),
         "{:,} cases, {} of them unresolved, all on BEiT v2-B".format(sum(S[k]["cases"] for k in S), sum(S[k]["unresolved"] for k in S)), "with ratios of %.3f and %.3f" % tuple(S[k]["tests"]["m1 against GGN"]["ratio_of_medians"] for k in ("qkv", "mlp")),
         "local GGN takes %.1f times and the local Hessian %.1f times as long as one gradient, and the two endpoint losses %.1f times. Five gradients take %.1f times as long as one, so Table 6 of the paper counts one unit for each gradient. The additional memory is %.1f and %.1f times" % (C["ggn"], C["hessian"], C["endpoint"], C["ig5"], PARTS["cost"]["memory"]["ggn"], PARTS["cost"]["memory"]["hessian"]), where=U)
    assert all(x["tests"][k]["p"] == .5 ** 11 for x in two for k in ("m1 against Hessian", "m2 against m1")) and all(x["locked"]["largest_block_m1_minus_GGN"]["p"] == x["locked"]["order_in_a_block"]["p"] == .5 ** 11 for x in two) and all(all(x["locked"]["secondary"].values()) for x in two + list(S.values())) and all(set(S[k]["unresolved_by_checkpoint"]) == {"BEiT v2-B"} for k in S)
    low = {"GGN": ((6, 14), (8, 17)), "m1": ((.5, 1.5), (.8, 2))}          # forecast ranges
    assert all(a <= x["median_error"][r][0] <= b for r in low for x, (a, b) in zip(two, low[r])) and all(.05 < x["tests"]["m1 against GGN"]["ratio_of_medians"] < .15 for x in two)
    # sixth test, supplement
    f = lambda k, d=2: ", ".join("%.*f" % (d, x[k]["ratio_of_medians"]) for x in order[:3]) + " and %.*f" % (d, order[3][k]["ratio_of_medians"])
    r5 = [x["restoring_one_block"]["m1_minus_GGN"] for x in order]
    need(SUPP, "Ratios of the medians %s, with %d, %d, %d and %d of 12 checkpoints better and $p=%.4f$, %.4f, %.4f and %.4f before and %.4f after" % (f("primary"), *(x["primary"]["better_on"] for x in order), *(x["primary"]["p"] for x in order), order[0]["primary"]["p_holm"]),
         "(1) %s. (2) %s. (3) Two against two %s, four against four %s, two against five %s. (4) %s." % tuple(f(k) for k in ("m1_against_start", "m1_against_Hessian", "m2_against_k2", "m4_against_k4", "m2_against_k5", "units_m1_against_GGN")),
         "(5) Gains of %.2f, %.2f, %.2f and %.2f" % tuple(v["mean_over_models"] for v in r5), "the ratio for $m_1$ is %s." % f("m1_against_k5"),
         "{:,} cases, 1,245 of them measured on 128 intervals and {} unresolved. All {} controls passed".format(sum(x["cases"] for x in order), sum(x["unresolved"] for x in order), order[0]["controls"] + order[1]["controls"]), where=U)
    p5 = [x[k]["p"] for x in order for k in ("m1_against_start", "m1_against_Hessian", "m2_against_k2", "m4_against_k4", "m2_against_k5", "units_m1_against_GGN")] + [v["p"] for v in r5]
    assert len(p5) == 28 and max(p5) < .0035 and "All met in all four, with p<0.0035" in SUPP and all(all(x["SECONDARY"].values()) for x in order) and len({x["primary"]["p_holm"] for x in order}) == 1 and sum(x["failed_controls"] for x in order) == 0 and all(x["m2_against_k5"]["better_on"] == 12 for x in order)
    assert all(.2 <= x["primary"]["ratio_of_medians"] <= .5 for x in order[:2]) and all(.1 <= x["primary"]["ratio_of_medians"] <= .4 for x in order[2:]) and r5[1]["mean_over_models"] > .15 and all(.03 <= v["mean_over_models"] <= .15 for i, v in enumerate(r5) if i != 1)
    size = [[v for x in order[k:k + 2] for v in x["relative_size"].values()] for k in (0, 2)]
    need(SUPP, "changes the weights by %.1f%% to %.1f%% of their norm, the removal by %.1f%% to %.1f%%" % tuple(100 * q(v) for v in size for q in (min, max)), where=U)
    e = lambda r: tuple(x["error_of_the_mean"][r] for x in order)
    need(SUPP, "%.1f%%, %.1f%%, %.1f%% and %.1f%% for local GGN and %.1f%%, %.1f%%, %.1f%% and %.1f%% for $m_1$" % (*e("GGN"), *e("m1")), "The measured shares reach a mean rank correlation of %.2f to %.2f with the fall" % (min(back("exact")), max(back("exact"))),
         "The four sets cover 627, 621, 616 and %d classes" % PARTS["classes on E7"], where=U)
    a4 = lambda v, u="": ", ".join("%s" % x + u for x in v[:-1]) + " and " + v[-1] + u
    all_better = [S[k]["tests"]["m1 against end"]["better_on"] for k in S] + [x["further rules"]["tests"]["m1 against end"]["better_on"] for x in order]
    assert set(all_better) == {12} and "Its shares err more than those at the midpoint on all 12 checkpoints in all six columns" in SUPP
    left = lambda r: [x["loss_above_the_best_choice"][r] for x in more]
    ce = lambda v: "%.3f, %.3f, %.4f and %.4f" % tuple(v)
    need(SUPP, "The gradient at 1, the changed model from which a block is restored, reaches %s, against %s for the one at 1/2" % (a4(["%.2f" % v for v in back("end")]), a4(["%.2f" % v for v in back("m1")])),
         "the rule $t=k/2$, reaches %s. It is better than the gradient at 1/2 on %s checkpoints and than the one at 1 on %s ($p\\le%.3f$)" % (a4(["%.2f" % v for v in back("k2")]), a4([str(v) for v in better_by("k2", "m1")]), a4([str(v) for v in better_by("k2", "end")]), max(t["p"] for t in tests) + .0004),
         "above the best choice by %s CE on average for this mean, by %s for $m_1$ and by %s for local GGN" % (ce(left("k2")), ce(left("m1")), ce(left("GGN"))),
         "Without them the errors are %s for local GGN and %s for $m_1$" % tuple(a4(["%.1f" % x["error_of_the_mean, resolved images"][r] for x in more], "%") for r in ("GGN", "m1")),
         "the measured falls themselves have a rank correlation of %s" % a4(["%.2f" % x["measured_falls_of_two_halves"]["rank_correlation"] for x in more]), where=U)
    top = lambda r: ["%.1f" % x["top_5_percent_of_units_found"][r] for x in order]
    need(SUPP, "errs by %s on S1 and Full and by %s on the edits" % (a4(["%.2f" % x[0] for x in L6[:2]], "%"), a4(["%.1f" % x[0] for x in L6[2:]], "%")), "alone brings %.0f%% to %.0f%% of its gain over local GGN" % (min(gain), max(gain)),
         "err by %s times as much as the three of LCA on the edits, and less on %s of the 12 checkpoints" % (a4(["%.2f" % x["further rules"]["tests"]["m2 against LCA"]["ratio_of_medians"] for x in order]), a4(["%d" % x["further rules"]["tests"]["m2 against LCA"]["better_on"] for x in order])),
         "is %s for local GGN and %s for $m_1$. The block that comes first is the best one to restore in %d of the 48 cases for local GGN and in %d for $m_1$, in %d for the gradient at 1 and in %d for the mean of the gradients at 1/2 and 1" % (a4(["%.2f" % v for v in model("GGN")]), a4(["%.2f" % v for v in model("m1")]), sum(model("GGN", "best_block_named_on")), sum(model("m1", "best_block_named_on")), sum(x["one_block_for_the_model"]["end"]["best_block_named_on"] for x in more), sum(model("k2", "best_block_named_on"))),
         "largest shares local GGN finds %s and $m_1$ %s" % (a4(top("GGN"), "%"), a4(top("m1"), "%")), where=U)
    few = [x["without unresolved"] for x in order]
    assert few[3] is None and max(order[3]["unresolved_by_model"].values()) <= .05 * 256
    need(SUPP, "Without these checkpoints the medians are %s for local GGN, %s for the local Hessian and %s for $m_1$" % tuple(a4(["%.1f" % x["median_error"][r][0] for x in few if x], "%") for r in ("GGN", "Hessian", "m1")), where=U)
    assert all(x["primary"]["p"] <= .002 and x["primary"]["held"] for x in few if x)
    q = EXTRA["path sums"]
    assert all(q[p]["m2"]["wrong"] <= q[p]["LCA"]["wrong"] for p in q)          # "two slopes there order at least as well as the three of LCA"
    need(MAIN, "two slopes there order at least as well as the three of LCA (Supplement H)", "In our implementation the three passes take about as long as the local Hessian")
    need(SUPP, "misorder %s of the comparisons, against %s for $m_2$" % tuple(a4(["%.2f" % q[p][r]["wrong"] for p in q], "%") for r in ("LCA", "m2")), where=U)
    one = [x["primary"]["largest_p_without_one_model"][0] for x in order] + [S[k]["locked"]["largest_p_without_one_model"][0] for k in S] + [x["locked"]["largest_p_without_one_model"][0] for x in two]
    assert max(one) <= .002 and max([x["without two"]["p"] for x in order] + [x["locked"]["without two"]["p"] for x in two]) <= .004
    assert all(.7 < S[k]["median_error"]["m1"][0] / S[k]["median_error"]["k16"][0] < 1.05 for k in S)          # "about as accurate as the average of 16 gradients"
    P12 = list(csv.DictReader(open(HERE / "parts12_by_checkpoint.csv")))
    assert len(P12) == 72 and max(float(r["unresolved"] or 0) for r in P12 if r["change"] == "q4") == 160


parts()
exploratory()
un = {r[0]: r for r in FACT["unresolved: n, local GGN wrong, slope wrong, resolved rates"]}
q = (*K11, "new/E4")
need(SUPP, "are %d (11 checkpoints, E2), %d (11 checkpoints, E3), %d (11 checkpoints, E4), %d (6 checkpoints, E2) and %d (6 checkpoints, E4)" % tuple(un[p][1] for p in SP),
     "misorders %.1f%%, %.1f%%, %.1f%% and %.1f%% of comparisons in the four panels and the slope %.1f%%, %.1f%%, %.1f%% and %.1f%%" % tuple(un[p][k] for k in (4, 5) for p in q), where="supplement text")
v = FACT["adaptive rule, 11/E4: accepted, wrong, abstained"]
need(SUPP, "it was wrong in %d of %s and abstained in %d" % (v[1], "{:,}".format(v[0]), v[2]), where="supplement text")
need(SUPP, "Local GGN {:,} errors ({:.2f}%), slope {} ({:.2f}%)".format(R["11/E3"]["local_GGN"]["wrong"], R["11/E3"]["local_GGN"]["error"][0], R["11/E3"]["slope"]["wrong"], s[3]), "falls from %.2f%% to %.2f%%" % (100 * s0 / kept, 100 * s3 / kept), where="supplement text")
print("%d of %d printed values and rows agree with the data" % (count - len(fails), count))
for f in fails:
    print("NOT FOUND in", *f)
