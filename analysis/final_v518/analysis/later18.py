"""Third locked test: the slope rule and its check on the 18 checkpoints and the images of E5 (CPU only).

Run from the folder that holds this file:  python later18.py
Input : ../data/E5_later18.csv.gz (written by locked_test/E5/extract_e5a_cases.py), and the three panels with complete rays for the control of the estimate of integrated GGN
Output: later18_numbers.json, later18_by_checkpoint.csv and later18_check_by_checkpoint.csv next to this file.

All contrasts are Full - S1, as in midray.py. These runs hold the slope and the GGN curvature at t = 0, 1/4, 1/2 and 3/4
and the loss at these positions and at the endpoint. They hold no Hessian and no reference for integrated GGN.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import midray  # noqa: E402
from midray import Boot, eaurc, wrong  # noqa: E402

SEED = 20261225          # that of the locked analyses
PUBLIC = {"deit_large_patch16_LS": "DeiT-L-APE", "rope_axial_deit_large": "RoPE-Axial-L", "rope_axial_ape_deit_large": "RoPE-Axial-L+APE", "rope_mixed_deit_large": "RoPE-Mixed-L",
          "rope_mixed_ape_deit_base": "RoPE-Mixed-B+APE", "swin_rope_mixed_base": "Swin-B-RoPE"}
OWN_D, OWN_S = ({"%s_P%d" % (k, i): "%s, seed %d" % (n, i) for i in range(1, 7)} for k, n in (("deit", "Own DeiT-B"), ("swin", "Own Swin-B")))
NAMES = {**PUBLIC, **OWN_D, **OWN_S}
UNSETTLED = ["swin_P6", "swin_rope_mixed_base", "deit_large_patch16_LS"]          # Full had not met the convergence criterion of the earlier experiments
RULES = {"always Full": lambda d: np.ones(len(d)), "clean slope": lambda d: d.L0, "local GGN": lambda d: d.P0, "loss at 1/2": lambda d: d.CE50, "slope at 1/4": lambda d: d.L25, "one slope": lambda d: d.M1,
         "slope at 3/4": lambda d: d.L75, "two slopes": lambda d: d.M2, "m1 + c": lambda d: d.M1 + d.c, "integrated GGN, estimate": lambda d: d.Q4}


def load():
    d = midray.read(midray.ROOT / "data/E5_later18.csv.gz")
    d["path"], d["name"] = d.image_id, d.model.map(NAMES)
    d["model"] = pd.Categorical(d.model, list(NAMES))
    d = d.sort_values(["model", "index"], kind="stable").reset_index(drop=True)
    d["P0"], d["M1"], d["M2"] = d.L0 + d.G0 / 2, d.L50, (d.L25 + d.L75) / 2
    d["c"], d["far"] = 4 / 3 * (d.M2 - d.M1), np.nan
    d["Q4"] = simpson(d.L0, d.G0, d.G25, d.G50, d.G75)
    assert d.name.notna().all() and (d.D != 0).all() and len(d) == 18 * 1024 * 2 and (d.status == "PASS").all() and not d.duplicated(["model", "index", "metric"]).any()
    return d


def simpson(l0, g0, g25, g50, g75):
    """Slope at the clean point plus integrated GGN from four stored positions: Simpson's rule for (1 - t) G on four intervals, whose endpoint has no weight."""
    return l0 + (g0 + 3 * g25 + g50 + g75) / 12


def group(d):
    boot = Boot(d.path, SEED)
    e = {k: wrong(f(d), d) for k, f in RULES.items()}
    keep = (d.c.abs() < d.M1.abs()).to_numpy(float)
    y, by = e["one slope"], d.name.to_numpy()
    cov = pd.Series(keep).groupby(by).mean()
    ok = pd.Series(by).map(cov >= .5).to_numpy(float)
    kg = keep * ok
    out = {"checkpoints": d.name.nunique(), "comparisons": len(d), "errors": {k: boot(v) for k, v in e.items()}, "counts": {k: int(v.sum()) for k, v in e.items()},
           "slope_minus_GGN": boot(y - e["local GGN"]), "two_minus_one": boot(e["two slopes"] - y), "repaired": int((e["local GGN"] * (1 - y)).sum()), "introduced": int(((1 - e["local GGN"]) * y).sum()),
           "kept": boot(keep), "risk": boot(y * keep, keep), "n_kept": int(keep.sum()), "n_wrong_kept": int((y * keep).sum()), "bounds": boot.upper(y * keep, keep, by),
           "guard": {"rejected": sorted(set(by[ok == 0])), "kept": boot(kg), "risk": boot(y * kg, np.maximum(kg, 0)), "n_wrong": int((y * kg).sum()), "bounds": Boot(d.path[ok == 1], SEED).upper((y * keep)[ok == 1], keep[ok == 1], by[ok == 1])}}
    return out


def checkpoints(d):
    rows = []
    for m, g in d.groupby("name", sort=False):
        e = {k: wrong(f(g), g) for k, f in RULES.items()}
        keep = (g.c.abs() < g.M1.abs()).to_numpy()
        rows.append({"checkpoint": m, "comparisons": len(g), "better_constant": int(min((g.D < 0).sum(), (g.D > 0).sum())), "local_GGN": int(e["local GGN"].sum()), "slope_quarter": int(e["slope at 1/4"].sum()), "slope": int(e["one slope"].sum()),
                     "slope_three_quarters": int(e["slope at 3/4"].sum()), "two_slopes": int(e["two slopes"].sum()), "kept": int(keep.sum()), "wrong_kept": int(e["one slope"][keep].sum()), "integrated_GGN_estimate": int(wrong(g.Q4, g).sum()),
                     **{"%s_%s" % (r, c): float(g[g.metric == c]["d" + r].mean()) for c in ("raw", "centered") for r in ("S1", "Full")}, "clean_loss": float(g.clean_ce.mean())})
    return pd.DataFrame(rows)


def integration(d, P):
    """Integrated GGN from four positions, and how far the same estimate is from the reference where one exists."""
    e0, e4 = wrong(d.P0, d), wrong(d.Q4, d)
    out = {"error": Boot(d.path, SEED)(e4), "wrong": int(e4.sum()), "corrected": int((e0 * (1 - e4)).sum()), "introduced": int(((1 - e0) * e4).sum()), "median_absB_over_absV": float((d.D - d.Q4).abs().median() / (d.Q4 - d.P0).abs().median()), "control": {}}
    out["minus_local_GGN"], out["slope_minus_this"] = Boot(d.path, SEED)(e4 - e0), Boot(d.path, SEED)(wrong(d.M1, d) - e4)
    hard = d.name.map(pd.Series(e0).groupby(d.name.to_numpy()).mean() > .4).to_numpy()          # local GGN fails in more than 40% of the comparisons
    out["hard"] = {"checkpoints": int(d.name[hard].nunique()), **{k: float(100 * v[q].mean()) for k, v, q in (("local", e0, hard), ("integrated", e4, hard), ("local, others", e0, ~hard), ("integrated, others", e4, ~hard))}}
    q2 = d.L0 + (d.G0 + 2 * d.G50) / 6          # two intervals
    out["two_and_four_intervals_differ_in_sign_percent"] = float(100 * (np.sign(q2) != np.sign(d.Q4)).mean())
    out["error with two intervals"] = float(100 * wrong(q2, d).mean())
    for p in ("11/E2", "11/E3", "ext/E2"):
        g = P[p][P[p].status == "PASS"]
        q = simpson(g.L_0, g.G_0, g.G_4, g.G_8, g.G_12)
        out["control"][p] = {"n": len(g), "sign_differs_from_reference": int((np.sign(q) != np.sign(g.P)).sum()), "error_estimate": float(100 * wrong(q, g).mean()), "error_reference": float(100 * wrong(g.P, g).mean())}
    return out


def shortened(d):
    """The rays cut to a fraction of their length, as in midray.py. The slope at the middle of the cut ray exists for 1/2 and 1."""
    out = {}
    for s, end, mid in ((.25, d.CE25, None), (.5, d.CE50, d.L25), (1, d.D, d.L50)):
        pred = {"local_GGN": s * d.L0 + s ** 2 * d.G0 / 2}
        if mid is not None:
            pred["slope"] = s * mid
        out[str(s)] = {k: {"wrong": float(100 * (np.sign(v) != np.sign(end)).mean()), "median_abs_error": float((v - end).abs().median())} for k, v in pred.items()}
    for k, at in (("local_GGN", (.25, .5, 1)), ("slope", (.5, 1))):
        out.setdefault("exponent", {})[k] = float(np.polyfit(np.log2(at), np.log2([out[str(v)][k]["median_abs_error"] for v in at]), 1)[0])
    return out


def fitted(d, P):
    """The logistic regression on the three slopes that midray.py fits on E2, applied to the 18 checkpoints on E5 at the coverage of the check."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    t = P["11/E2"]
    t = t[t.path.isin(set(json.loads((midray.ROOT / "E4/candidate.json").read_text())["train_images"]))]
    d = d.assign(L2=d.L25, L34=d.L75)
    X, y = midray.slope_features(t).to_numpy(), wrong(t.M1, t)
    sc = StandardScaler().fit(X)
    z = LogisticRegression(C=1, max_iter=5000).fit(sc.transform(X), y).predict_proba(sc.transform(midray.slope_features(d).to_numpy()))[:, 1]
    e, check = wrong(d.M1, d), (d.c.abs() / d.M1.abs()).to_numpy()
    k, first = int((check < 1).sum()), lambda s: int(e[np.argsort(s, kind="stable")[:k]].sum())
    return {"kept": k, "check": first(check), "fitted, three slopes": first(z), "largest margins": first(-d.M1.abs().to_numpy()), "at random": float(k * e.mean()), "EAURC": {"check": eaurc(check, e), "fitted, three slopes": eaurc(z, e), "largest margins": eaurc(-d.M1.abs().to_numpy(), e)}}


def main():
    d, P = load(), midray.load()
    pick = {"all": list(NAMES), "without two": [m for m in NAMES if m not in UNSETTLED[:2]], "without three": [m for m in NAMES if m not in UNSETTLED], "public": list(PUBLIC), "own DeiT-B": list(OWN_D), "own Swin-B": list(OWN_S)}
    out = {"groups": {k: group(d[d.model.isin(v)]) for k, v in pick.items()}}
    e0, e1 = wrong(d.P0, d), wrong(d.M1, d)
    out["several_slopes"], rows = midray.several_slopes(d, Boot(d.path, SEED))
    rows.assign(panel="later/E5")[["panel", "check", "checkpoint", "comparisons", "kept", "wrong_kept", "wrong_all"]].to_csv(midray.HERE / "later18_check_by_checkpoint.csv", index=False)
    t = checkpoints(d)
    t.to_csv(midray.HERE / "later18_by_checkpoint.csv", index=False)
    q = d[d.name.isin(t[t.slope_three_quarters < t.slope].checkpoint)]
    out["later_place"] = {"better_at_three_quarters": t[t.slope_three_quarters < t.slope].checkpoint.tolist(), "better_at_half": int((t.slope < t.slope_three_quarters).sum()),
                          "error_there": {k: float(100 * wrong(RULES[k](q), q).mean()) for k in ("slope at 1/4", "one slope", "slope at 3/4", "two slopes")}, "correction_has_the_sign_of_d_there": float(100 * (np.sign(q.c) == np.sign(q.D)).mean())}
    g = d.groupby("name", sort=False)
    out["build_up"] = {m: [float(g[c].mean()[m] / g.D.mean()[m]) for c in ("CE25", "CE50", "CE75")] for m in t.checkpoint}          # mean contrast at 1/4, 1/2 and 3/4 relative to the endpoint
    out["largest_mean_loss_change"] = float(t[["S1_raw", "Full_raw", "S1_centered", "Full_centered"]].abs().max().max())
    out["local_errors_that_favor_S1"] = float(100 * (d.P0 < 0)[e0 == 1].mean())
    out["size"] = {str(c): {"n": int(q.sum()), "local_GGN": float(100 * e0[q].mean()), "slope": float(100 * e1[q].mean())} for c in (0, 1e-4, 1e-3, 1e-2) for q in [(d.D.abs() > c).to_numpy()]}
    out["calibration"] = {}
    for c in ("raw", "centered"):
        q = (d.metric == c).to_numpy()
        keep = (d.c.abs() < d.M1.abs()).to_numpy()
        out["calibration"][c] = {"local_GGN": float(100 * e0[q].mean()), "slope": float(100 * e1[q].mean()), "two_slopes": float(100 * wrong(d.M2, d)[q].mean()), "kept": float(100 * keep[q].mean()), "risk": float(100 * e1[q & keep].mean())}
    out["integration"], out["radius"], out["fitted"] = integration(d, P), shortened(d), fitted(d, P)
    y, agree = e0, (np.sign(d.M1) == np.sign(d.P0)).to_numpy()
    out["largest_|P0|_at_80_percent"] = {"kept": int(np.ceil(.8 * len(d))), "wrong": int(e0[np.argsort(-d.P0.abs().to_numpy(), kind="stable")[: int(np.ceil(.8 * len(d)))]].sum()), "at_random": float(np.ceil(.8 * len(d)) * e0.mean())}
    out["keep_local_order_if_slope_agrees"] = {"coverage": float(100 * agree.mean()), "risk": float(100 * y[agree].mean())}
    (midray.HERE / "later18_numbers.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
    print("written later18_numbers.json, later18_by_checkpoint.csv and later18_check_by_checkpoint.csv")
