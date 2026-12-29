"""Mid-ray slope analysis for all five held-out panels (CPU only).

Run from the folder that holds this file:  python midray.py
Inputs : ../data/*.csv(.gz), ../E4/E4_verified.csv, ../E4/candidate.json, ../E4/development/data/*.csv
Output : midray_numbers.json and the tables by_checkpoint.csv, check_by_checkpoint.csv and ablation.csv next to this file.

All contrasts are Full - S1. L, G, H are the slope, the GGN curvature and the
full Hessian curvature of the loss along the calibrated ray, with t in [0, 1].
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEV = ROOT / "E4/development/data"
EPS, DRAWS = 1e-15, 10000
KEY = ["model", "index", "metric"]
SEED = {"11/E4": 20261225}          # each locked test keeps the seed of its frozen analysis; 20261224 elsewhere
NAMES = {
    "beit_base_patch16_224.in22k_ft_in22k_in1k": "BEiT-B", "beitv2_base_patch16_224.in1k_ft_in1k": "BEiT v2-B",
    "swinv2_tiny_window8_256.ms_in1k": "Swin V2-T", "vit_base_patch16_rope_reg1_gap_256.sbb_in1k": "ViT-B RoPE",
    "vit_betwixt_patch16_reg4_gap_256.sbb_in1k": "Betwixt APE", "vit_betwixt_patch16_rope_reg4_gap_256.sbb_in1k": "Betwixt RoPE",
    "vit_medium_patch16_reg1_gap_256.sbb_in1k": "Medium APE", "vit_medium_patch16_rope_reg1_gap_256.sbb_in1k": "Medium RoPE",
    "vit_mediumd_patch16_rope_reg1_gap_256.sbb_in1k": "Medium-D RoPE", "vit_relpos_base_patch16_224.sw_in1k": "RelPos-B",
    "vit_relpos_medium_patch16_224.sw_in1k": "RelPos-M", "deit": "DeiT-B", "augreg": "AugReg ViT-B", "swin": "Swin-B",
    "moco_base": "MoCo v3 ViT-B", "dino_ape": "DINOv2 APE", "dino_alibi": "DINOv2 ALiBi",
    "vit_small_patch16_224.augreg_in1k": "AugReg ViT-S", "vit_large_patch16_224.augreg_in21k_ft_in1k": "AugReg ViT-L",
    "vit_relpos_small_patch16_224.sw_in1k": "RelPos-S", "swin_tiny_patch4_window7_224.ms_in1k": "Swin-T-RPB",
    "rope_axial_deit_small_patch16_LS": "RoPE-Axial-S", "rope_mixed_deit_base_patch16_LS": "RoPE-Mixed-B"}


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def load():
    """Five panels in one column contract: L0..L3, G0..G3, H0..H3 at t = 0, 1/8, 1/4, 1/2; d50 = d(1/2)."""
    out = {}
    for name, file in (("11/E2", "E2_slopes.csv.gz"), ("11/E3", "E3_slopes.csv.gz"), ("ext/E2", "X6_slopes.csv.gz")):
        d = read(ROOT / "data" / file)
        for i, j in enumerate((0, 2, 4, 8)):
            for q in "LGH":
                d["%s%d" % (q, i)] = d["%s_%d" % (q, j)]
        d["d50"], d["L34"], d["L78"] = d.dCE_8, d.L_12, d.L_14
        out[name] = d
    d = read(ROOT / "E4/E4_verified.csv").rename(columns={"image": "path", "CE50": "d50"})
    d = d.merge(read(ROOT / "data/E4_threequarter_slopes.csv.gz"), on=["model", "path", "metric"], validate="1:1")
    d["L34"], d["L78"] = d.L_threequarter, np.nan
    out["new/E4"] = d
    d = read(ROOT / "data/E4_known11.csv.gz").rename(columns={"CE50": "d50"})          # written by locked_test/E4_known11/extract_e4_cases.py
    d["L_threequarter"], d["L78"] = d.L34, np.nan
    out["11/E4"] = d.merge(read(ROOT / "data/E4_known11_reference.csv.gz"), on=KEY, validate="1:1")
    for d in out.values():
        d["P0"] = d.L0 + d.G0 / 2
        d["PH"] = d.L0 + d.H0 / 2
        d["name"] = d.model.map(NAMES)
        # one slope, two slopes (the midpoint rule on each half), its error estimate by step halving, and three slopes further out
        d["M1"], d["M2"] = d.L3, (d.L2 + d.L34) / 2
        d["c"] = 4 / 3 * (d.M2 - d.M1)
        d["far"] = (8 * d.L1 + 11 * d.L3 + 8 * d.L78) / 27
        assert d.name.notna().all() and (d.D != 0).all() and not d.duplicated(["model", "path", "metric"]).any()
    # the slopes that the selectors were fitted on are the ones in the complete E2 records
    q = out["11/E2"].merge(read(DEV / "labels42.csv").merge(read(DEV / "early42.csv"), on=KEY, validate="1:1"), on=KEY, validate="1:1", suffixes=("", "_dev"))
    assert len(q) == len(out["11/E2"]) and all((q[k] == q[k + "_dev"]).all() for k in ["D", "P"] + [a + b for a in "LGH" for b in "0123"])
    return out


def wrong(prediction, d):
    return (np.sign(np.asarray(prediction, float)) != np.sign(d.D.to_numpy())).astype(float)


class Boot:
    """Image-cluster percentile intervals; the same draws serve every rule of a panel."""

    def __init__(self, images, seed=20261224):
        self.g = pd.factorize(images)[0]
        self.n = self.g.max() + 1
        self.seed = seed

    def weights(self):
        rng = np.random.default_rng(self.seed)
        for _ in range(DRAWS // 500):
            yield rng.multinomial(self.n, np.full(self.n, 1 / self.n), size=500).astype(float)

    def __call__(self, value, size=None):
        """Percent mean of value (or ratio value/size) with a 95% interval."""
        size = np.ones(len(value)) if size is None else size
        a, b = (np.bincount(self.g, weights=v, minlength=self.n) for v in (value, size))
        z = np.concatenate([100 * (w @ a) / (w @ b) for w in self.weights()])
        return [float(100 * value.sum() / size.sum()), *map(float, np.percentile(z, [2.5, 97.5]))]

    def upper(self, a, n, by):
        """a/n in percent with one-sided 95% upper bounds, pooled and averaged over the groups in by."""
        m = pd.factorize(by)[0]
        A, N = np.zeros((self.n, m.max() + 1)), np.zeros((self.n, m.max() + 1))
        np.add.at(A, (self.g, m), a)
        np.add.at(N, (self.g, m), n)
        z = [(w @ A, w @ N) for w in self.weights()]
        pooled, mean = np.concatenate([x.sum(1) / y.sum(1) for x, y in z]), np.concatenate([(x / y).mean(1) for x, y in z])
        return {"pooled": [float(100 * A.sum() / N.sum()), float(100 * np.percentile(pooled, 95))], "mean": [float(100 * (A.sum(0) / N.sum(0)).mean()), float(100 * np.percentile(mean, 95))]}

    def ratio_difference(self, a, na, b, nb):
        """Percent difference a/na - b/nb of two ratios with a 95% interval."""
        s = [np.bincount(self.g, weights=v, minlength=self.n) for v in (a, na, b, nb)]
        z = np.concatenate([100 * ((w @ s[0]) / (w @ s[1]) - (w @ s[2]) / (w @ s[3])) for w in self.weights()])
        return [float(100 * (a.sum() / na.sum() - b.sum() / nb.sum())), *map(float, np.percentile(z, [2.5, 97.5]))]


CHECKS = {"one": ("M1", lambda d: d.c.abs() / d.M1.abs()), "two": ("M2", lambda d: (d.M1 - d.M2).abs() / d.M2.abs()), "far": ("far", lambda d: (d.M1 - d.far).abs() / d.far.abs())}


def several_slopes(d, boot):
    """Orderings from one, two and three slopes, and what remains when a ray pair has to pass the check score < 1."""
    est = {"one": d.M1, "two": d.M2, "three": d.M1 + d.c, "far": d.far}
    if d.far.isna().any():
        del est["far"]
    e = {k: wrong(v, d) for k, v in est.items()}
    out = {"estimates": {k: {"wrong": int(v.sum()), "error": boot(v)} for k, v in e.items()}, "differences": {}, "kept": {}, "constant": {}}
    for a, b in (("two", "one"), ("three", "one"), ("two", "three"), ("far", "two"), ("far", "one")):
        if a in e:
            out["differences"]["%s_minus_%s" % (a, b)] = boot(e[a] - e[b])
    rows = []
    for k, (col, score) in CHECKS.items():
        if k not in e:
            continue
        s = score(d).to_numpy()
        keep, y = (s < 1).astype(float), e[k]
        by = pd.DataFrame({"m": d.name, "keep": keep, "bad": y * keep, "y": y}).groupby("m", sort=False).sum()
        n = d.groupby("name", sort=False).size()
        cov = 100 * by.keep / n
        ok = d.name.isin(cov[cov >= 50].index).to_numpy()
        top = np.argsort(s, kind="stable")[: len(d) * 4 // 5]
        out["kept"][k] = {"kept": int(keep.sum()), "wrong": int((y * keep).sum()), "coverage": boot(keep), "risk": boot(y * keep, keep), "errors_flagged": float(100 * (1 - (y * keep).sum() / y.sum())),
                          "wrong_at_80": int(y[top].sum()), "kept_at_80": len(top), "EAURC_x1000": eaurc(s, y), "bounds": boot.upper(y * keep, keep, d.name),
                          "below_half": cov[cov < 50].round(4).to_dict(), "lowest_other_coverage": float(cov[cov >= 50].min()), "highest_other_risk": float((100 * by.bad / by.keep)[cov >= 50].max()),
                          "bound_if_checkpoints_are_a_sample": float((100 * by.bad / by.keep).mean() + student_t.ppf(.95, len(by) - 1) * (100 * by.bad / by.keep).std(ddof=1) / len(by) ** .5),
                          "without_below_half": dict(Boot(d.path[ok], boot.seed).upper((y * keep)[ok], keep[ok], d.name[ok]), coverage=float(100 * keep[ok].sum() / len(d)))}
        rows.append(pd.DataFrame({"check": k, "checkpoint": by.index, "comparisons": n.to_numpy(), "kept": by.keep.astype(int).to_numpy(), "wrong_kept": by.bad.astype(int).to_numpy(), "wrong_all": by.y.astype(int).to_numpy()}))
    s = CHECKS["one"][1](d).to_numpy()
    k, big = int((s < 1).sum()), np.argsort(-d.M1.abs().to_numpy(), kind="stable")
    same = (np.sign(d.M1 + d.c) == np.sign(d.M1)).to_numpy()          # keeps also corrections that reinforce the sign, however large
    assert (np.sign(d.M2) == np.sign(d.M1)).to_numpy()[s < 1].all() and same[s < 1].all()
    out["largest_margins"] = {"kept": k, "wrong": int(e["one"][big[:k]].sum())}
    out["one_sided"] = {"kept": int(same.sum()), "wrong": int(e["one"][same].sum())}
    f = (d.D < 0).to_numpy(float)          # the constant answer "Full does more damage" errs when d < 0
    worst = pd.Series(100 * f).groupby(d.name.to_numpy()).mean()
    out["constant"] = {"error": boot(f), "best_constant_by_checkpoint": {m: float(min(v, 100 - v)) for m, v in worst.items()}}
    return out, pd.concat(rows)


def second_order_steps(d, boot):
    """Correction and reliability score of Zhang and Wang (2026), applied to the contrast: slope and Hessian at the start of each of K equal steps."""
    at = {0: (d.L0, d.H0), 8: (d.L3, d.H3)}          # keys are positions in sixteenths
    if "L_16" in d:
        at.update({j: (d["L_%d" % j], d["H_%d" % j]) for j in (4, 12)})
    steps = lambda K: sum(at[16 * k // K][0] / K + at[16 * k // K][1] / (2 * K * K) for k in range(K))
    est = {"one": d.PH, "two": steps(2), "m1": d.M1, "m2": d.M2}
    if 4 in at:
        est["four"] = steps(4)
    e = {k: wrong(v, d) for k, v in est.items()}
    out = {"error": {k: boot(v) for k, v in e.items()}, "median_abs_error": {k: float(np.median(np.abs(v - d.D))) for k, v in est.items()}, "two_minus_m1": boot(e["two"] - e["m1"]), "score": {}}
    if "four" in e:
        out["four_minus_m2"] = boot(e["four"] - e["m2"])
    score, y = (d.H0.abs() / (2 * d.L0.abs())).to_numpy(), wrong(d.L0, d)
    for t in (.1, .3, 1):
        k = (score < t).astype(float)
        out["score"][str(t)] = {"coverage": boot(k), "risk": boot(y * k, k)}
    k = int((d.c.abs() < d.M1.abs()).sum())
    out["score_at_coverage_of_check"] = {"kept": k, "wrong": int(y[np.argsort(score, kind="stable")[:k]].sum())}
    return out


def slope_features(d):
    """What the slopes at 1/4, 1/2 and 3/4 say about the slope rule, relative to its margin."""
    m = d.M1
    return pd.DataFrame({"margin": mag(m), "CE": mag(d.clean_ce), "c": mag(d.c) - mag(m), "q14": mag(d.L2 - m) - mag(m), "q34": mag(d.L34 - m) - mag(m), "s14": (d.L2 * m < 0).to_numpy(float), "s34": (d.L34 * m < 0).to_numpy(float)}, index=d.index)


def trained_checks(P, train):
    """Logistic regressions fitted to the errors of the slope rule on the training images, against the untrained check at its own coverage."""
    out, d = {}, P["11/E2"]
    d = d[d.path.isin(train)]
    for name, make in (("features of Sel-1/2", features), ("three slopes", slope_features)):
        X, y = make(d), wrong(d.M1, d)
        sc = StandardScaler().fit(X.to_numpy())
        fit = LogisticRegression(C=1, max_iter=5000).fit(sc.transform(X.to_numpy()), y)
        for p, q in P.items():
            q = q[~q.path.isin(train)]
            e, z, chk = wrong(q.M1, q), fit.predict_proba(sc.transform(make(q).to_numpy()))[:, 1], CHECKS["one"][1](q).to_numpy()
            k = int((chk < 1).sum())
            big = np.argsort(-q.M1.abs().to_numpy(), kind="stable")[:k]
            r = out.setdefault(p, {"comparisons": len(q), "kept": k, "wrong, check": int(e[chk < 1].sum()), "wrong, largest margins": int(e[big].sum()), "EAURC, check": eaurc(chk, e), "EAURC, largest margins": eaurc(-q.M1.abs().to_numpy(), e)})
            r["features, " + name], r["wrong, " + name], r["EAURC, " + name] = X.shape[1], int(e[np.argsort(z, kind="stable")[:k]].sum()), eaurc(z, e)
    return out


def mag(a):
    return np.log10(np.maximum(np.abs(np.asarray(a, float)), EPS))


def features(d):
    """Named version of the frozen 21-feature contract."""
    p, h = d.P0, d.PH
    f = {"b_P": mag(p), "b_CE": mag(d.clean_ce), "b_L": mag(d.L0), "b_G": mag(d.G0), "b_dH": mag(h - p) - mag(p), "b_sH": (p * h < 0).to_numpy(float)}
    for i in (1, 2, 3):
        u, v, w = d["L%d" % i], d["G%d" % i], d["H%d" % i]
        f.update({"L%d_c" % i: mag(u - d.L0) - mag(p), "L%d_s" % i: (u * p < 0).to_numpy(float), "G%d_c" % i: mag(v - d.G0) - mag(p),
                  "R%d_c" % i: mag(w - v) - mag(p), "R%d_s" % i: ((w - v) * p < 0).to_numpy(float)})
    return pd.DataFrame(f, index=d.index)


def risk(f, m):
    x = f.iloc[:, : len(m["w"])].to_numpy()
    z = m["a"] + ((x - np.array(m["mu"])) / np.array(m["sd"])) @ np.array(m["w"])
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def eaurc(score, y):
    n = np.arange(1, len(y) + 1)
    order = np.argsort(score, kind="stable")
    return float(1000 * ((np.cumsum(y[order]) / n).mean() - (np.cumsum(np.sort(y)) / n).mean()))


def main():
    P = load()
    cand = json.loads((ROOT / "E4/candidate.json").read_text())
    sel = [cand["p6"]["P0_D%d" % i] for i in range(4)]
    train = set(cand["train_images"])
    out = {"panels": {}, "position": {}, "checkpoint": {}, "size": {}, "calibration": {}, "selection": {}, "ablation": {}, "sensitivity": {}, "smoothness": {}, "radius": {}, "integration": {}, "residual": {}, "recalibration": {}, "check": {}, "second_order_steps": {}}
    rows, checked = [], []
    for name, d in P.items():
        ok = (d.status == "PASS").to_numpy()
        resample = lambda images: Boot(images, SEED.get(name, 20261224))
        boot, boot_ok = resample(d.path), resample(d.path[ok])
        rules = {"tangent": d.L0, "local_GGN": d.P0, "local_Hessian": d.PH, "half_loss": d.d50, "slope": d.L3, "half_Hessian": d.d50 + d.L3 / 2 + d.H3 / 8}
        e = {k: wrong(v, d) for k, v in rules.items()}
        F = features(d)
        r = [risk(F, m) for m in sel]
        e["flip"] = wrong(np.where(r[3] > .5, -d.P0, d.P0), d)
        eP = wrong(d.P, d)
        res = {"n": len(d), "resolved": int(ok.sum()), "images": int(d.path.nunique()), "models": int(d.model.nunique()), "rules": {}, "minus_local_GGN": {}}
        for k, v in e.items():
            res["rules"][k] = {"wrong": int(v.sum()), "error": boot(v)}
            res["minus_local_GGN"][k] = boot(v - e["local_GGN"])
        res["rules"]["integrated_GGN"] = {"wrong": int(eP[ok].sum()), "error": boot_ok(eP[ok])}
        res["slope_minus_integrated_GGN_resolved"] = boot_ok((e["slope"] - eP)[ok])
        res["integrated_minus_local_GGN_resolved"] = boot_ok((eP - e["local_GGN"])[ok])
        res["slope_minus_local_Hessian"] = boot(e["slope"] - e["local_Hessian"])
        res["flip_minus_slope"] = boot(e["flip"] - e["slope"])
        res["slope_repairs"], res["slope_breaks"] = int((e["local_GGN"] * (1 - e["slope"])).sum()), int(((1 - e["local_GGN"]) * e["slope"]).sum())
        res["flip_agrees_with_slope_percent"] = float(100 * np.mean((r[3] > .5) == (np.sign(d.L3) != np.sign(d.P0)).to_numpy()))
        out["panels"][name] = res
        out["check"][name], t = several_slopes(d, boot)
        out["second_order_steps"][name] = second_order_steps(d, boot)
        checked.append(t.assign(panel=name))
        # agreement rule and frozen selectors for keeping sign(P0)
        y, allrows = e["local_GGN"], np.ones(len(d))
        s = {}
        agree = (np.sign(d.L3) == np.sign(d.P0)).to_numpy(float)
        s["agree"] = {"kept": int(agree.sum()), "wrong": int((y * agree).sum()), "coverage": float(100 * agree.mean()), "risk": boot(y * agree, agree)}
        use = np.ones(len(d), bool) if name in ("11/E3", "11/E4", "new/E4") else ~d.path.isin(train).to_numpy()
        bu = resample(d.path[use])
        kept = []
        for i in range(4):
            k = (r[i] <= sel[i]["cut"]).astype(float)[use]
            kept.append(k)
            top = np.argsort(r[i][use], kind="stable")[: use.sum() * 4 // 5]
            s["Sel%d" % i] = {"rows": int(use.sum()), "kept": int(k.sum()), "wrong": int((y[use] * k).sum()), "coverage": float(100 * k.mean()),
                              "risk": bu(y[use] * k, k), "wrong_at_80": int(y[use][top].sum()), "kept_at_80": len(top), "EAURC_x1000": eaurc(r[i][use], y[use]),
                              "flip_error": bu(wrong(np.where(r[i] > .5, -d.P0, d.P0), d)[use])}
        s["Sel3_minus_Sel0_risk"] = bu.ratio_difference(y[use] * kept[3], kept[3], y[use] * kept[0], kept[0])
        ratio = (-d.L3 / d.P0).to_numpy()
        s["slope_score"] = {"wrong_at_80": int(y[use][np.argsort(ratio[use], kind="stable")[: use.sum() * 4 // 5]].sum()), "EAURC_x1000": eaurc(ratio[use], y[use])}
        out["selection"][name] = s
        # position along the ray
        pos = {0: d.L0, 1 / 8: d.L1, 1 / 4: d.L2, 1 / 2: d.L3}
        if "L_16" in d:
            pos = {j / 16: d["L_%d" % j] for j in range(17)}
        if "L_threequarter" in d:
            pos[3 / 4] = d.L_threequarter
        out["position"][name] = {str(t): boot(wrong(v, d)) for t, v in pos.items()}
        # checkpoints, contrast size, calibration
        for m, g in d.groupby("name", sort=False):
            i = d.index.get_indexer(g.index)
            rows.append({"panel": name, "checkpoint": m, "comparisons": len(i), "local_GGN": int(e["local_GGN"][i].sum()), "local_Hessian": int(e["local_Hessian"][i].sum()),
                         "integrated_GGN_resolved": int(eP[i][ok[i]].sum()), "resolved": int(ok[i].sum()), "slope": int(e["slope"][i].sum()), "flip": int(e["flip"][i].sum()),
                         "better_constant": int(min((g.D < 0).sum(), (g.D > 0).sum()))})
        out["size"][name] = {str(c): {"n": int(q.sum()), "local_GGN": float(100 * e["local_GGN"][q].mean()), "slope": float(100 * e["slope"][q].mean())}
                             for c in (0, 1e-4, 1e-3, 1e-2) for q in [(d.D.abs() > c).to_numpy()]}
        out["calibration"][name] = {c: {"local_GGN": float(100 * e["local_GGN"][q].mean()), "slope": float(100 * e["slope"][q].mean())}
                                    for c in ("raw", "centered") for q in [(d.metric == c).to_numpy()]}
        med = {k: float(np.median(np.abs(np.asarray(v, float) - d.D))) for k, v in rules.items()}
        out["smoothness"][name] = {"median_abs_error": med, "Hessian_over_slope": med["local_Hessian"] / med["slope"]}
        # shortened rays: endpoint at fraction s of the radius, slope read at s/2 (same stored rays, no recalibration)
        get = None
        if "L_16" in d:
            get, frac = (lambda s: (d["dCE_%d" % round(16 * s)], d["L_%d" % round(8 * s)])), (1 / 8, 1 / 4, 1 / 2, 1)
        elif name in ("new/E4", "11/E4"):
            get, frac = (lambda s: {1: (d.D, d.L3), .5: (d.d50, d.L2), .25: (d.CE25, d.L1)}[s]), (1 / 4, 1 / 2, 1)
        if get:
            sweep = {}
            for s_ in frac:
                ds, ls = (np.asarray(v, float) for v in get(s_))
                pred = {"local_GGN": s_ * d.L0 + s_ ** 2 * d.G0 / 2, "local_Hessian": s_ * d.L0 + s_ ** 2 * d.H0 / 2, "slope": s_ * ls}
                sweep[str(s_)] = {k: {"wrong": float(100 * np.mean(np.sign(v) != np.sign(ds))), "median_abs_error": float(np.median(np.abs(v - ds)))} for k, v in pred.items()}
            lg = np.log2(list(frac))
            sweep["exponent"] = {k: float(np.polyfit(lg, np.log2([sweep[str(s_)][k]["median_abs_error"] for s_ in frac]), 1)[0]) for k in ("local_GGN", "local_Hessian", "slope")}
            out["radius"][name] = sweep
        # integration, residual and recalibration
        a0, a1, nm = e["local_GGN"][ok], eP[ok], d.name[ok]
        fix, brk = (a0 == 1) & (a1 == 0), (a0 == 0) & (a1 == 1)
        out["integration"][name] = {"corrected": int(fix.sum()), "introduced": int(brk.sum()), "wrong_in_both": int(((a0 == 1) & (a1 == 1)).sum()), "local_wrong": int(a0.sum()),
                                    "net_by_checkpoint": {m: int(fix[(nm == m).to_numpy()].sum() - brk[(nm == m).to_numpy()].sum()) for m in nm.unique()}}
        g = d[ok].copy()
        g["B"] = g.D - g.P
        g["R0"], g["R3"] = g.H0 - g.G0, g.H3 - g.G3
        by = g.groupby("name")
        out["residual"][name] = {"spearman_CE_absB": {m: float(q.clean_ce.corr(q.B.abs(), method="spearman")) for m, q in by},
                                 "spearman_CE_B": {m: float(q.clean_ce.corr(q.B, method="spearman")) for m, q in by},
                                 "sign_R0_differs_from_B": float(100 * (np.sign(g.R0) != np.sign(g.B)).mean()), "sign_R_half_differs_from_B": float(100 * (np.sign(g.R3) != np.sign(g.B)).mean()),
                                 "median_absB_over_absV": float(np.median(g.B.abs()) / np.median((g.P - g.P0).abs()))}
        w = g.assign(Y=(g.P * g.D < 0), sP=np.sign(g.P), sD=np.sign(g.D)).pivot(index=["model", "path"], columns="metric", values=["Y", "sP", "sD"]).dropna()
        cY, cP, cD = (w[q]["raw"] != w[q]["centered"] for q in ("Y", "sP", "sD"))
        img = w.index.get_level_values("path")
        out["recalibration"][name] = {"pairs": len(w), "label_changes": int(cY.sum()), "share": resample(img)(cY.to_numpy(float)), "only_P": int((cP & ~cD).sum()), "only_d": int((~cP & cD).sum()), "both": int((cP & cD).sum()),
                                      "raw_only_reversed": int((w.Y.raw.astype(bool) & ~w.Y.centered.astype(bool)).sum()), "centered_only_reversed": int((~w.Y.raw.astype(bool) & w.Y.centered.astype(bool)).sum())}
        hard = {"11/E2": "BEiT-B", "11/E3": "BEiT-B", "11/E4": "BEiT-B", "new/E4": "RoPE-Mixed-B"}.get(name)
        if hard:
            q = (d.name != hard).to_numpy()
            bq = resample(d.path[q & ok])
            out["sensitivity"][name] = {"without": hard, "resolved": int((q & ok).sum()), "local_GGN_wrong": int(e["local_GGN"][q & ok].sum()), "integrated_GGN_wrong": int(eP[q & ok].sum()),
                                        "local_minus_integrated": bq((e["local_GGN"] - eP)[q & ok]), "Hessian_minus_integrated": bq((e["local_Hessian"] - eP)[q & ok]),
                                        "local_GGN_error": float(100 * e["local_GGN"][q].mean()), "slope_error": float(100 * e["slope"][q].mean())}
    pd.DataFrame(rows).to_csv(HERE / "by_checkpoint.csv", index=False)
    pd.concat(checked)[["panel", "check", "checkpoint", "comparisons", "kept", "wrong_kept", "wrong_all"]].to_csv(HERE / "check_by_checkpoint.csv", index=False)
    out["trained_checks"] = trained_checks(P, train)
    # ablation of the selector: same training rows, recipe and cutoff rule as the frozen one
    d = P["11/E2"]
    d = d[(d.status == "PASS") & d.path.isin(train)]
    FT, yt = features(d), wrong(d.P0, d)
    base = ["b_P", "b_CE", "b_L", "b_G", "b_dH", "b_sH"]
    L, G, R = ([k for k in FT if k[0] == q and k[1] in "123"] for q in "LGR")
    at = lambda i: [k for k in FT if k[0] in "LGR" and k[1] == str(i)]
    sets = {"Clean point only (Sel-0)": base, "All (Sel-1/2)": list(FT), "Clean + slope": base + L, "Clean + GGN": base + G, "Clean + residual": base + R,
            "All but slope": base + G + R, "All but GGN": base + L + R, "All but residual": base + L + G, "Clean + node 1/2": base + at(3),
            "All but node 1/2 (Sel-1/4)": base + at(1) + at(2), "Slope at 0 and 1/2 only": ["b_P", "L3_c", "L3_s"]}
    ab = []
    for panel in ("new/E4", "11/E3", "11/E4", "ext/E2"):
        d = P[panel]
        d = d[~d.path.isin(train)]
        F, y, k = features(d), wrong(d.P0, d), len(d) * 4 // 5
        im = pd.factorize(d.path)[0]
        rng = np.random.default_rng(20261225)
        by = pd.Series(np.arange(len(d))).groupby(im).indices
        draws = [np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]) for _ in range(1000)]

        def aurc(s):
            z = []
            for ix in draws:
                q = y[ix][np.argsort(s[ix], kind="stable")]
                z.append(1000 * (np.cumsum(q) / np.arange(1, len(q) + 1)).mean())
            return np.array(z)
        ref = None
        for name in ["All (Sel-1/2)"] + [n for n in sets if n != "All (Sel-1/2)"]:
            c = sets[name]
            sc = StandardScaler().fit(FT[c].to_numpy())
            fit = LogisticRegression(C=1, max_iter=5000).fit(sc.transform(FT[c].to_numpy()), yt)
            score = lambda X: fit.predict_proba(sc.transform(X[c].to_numpy()))[:, 1]
            cut, s = np.quantile(score(FT), .8), score(F)
            keep = s <= cut
            z = aurc(s)
            ref = z if ref is None else ref
            ab.append({"panel": panel, "features": name, "count": len(c), "kept": int(keep.sum()), "wrong_kept": int(y[keep].sum()), "risk": float(100 * y[keep].mean()),
                       "wrong_at_80": int(y[np.argsort(s, kind="stable")[:k]].sum()), "EAURC_x1000": eaurc(s, y), "dAURC": float((z - ref).mean()),
                       "dAURC_lo": float(np.percentile(z - ref, 2.5)), "dAURC_hi": float(np.percentile(z - ref, 97.5)),
                       "flip_error": float(100 * wrong(np.where(s > .5, -d.P0, d.P0), d).mean())})
    ab = pd.DataFrame(ab)
    ab.to_csv(HERE / "ablation.csv", index=False)
    out["ablation"] = ab.to_dict("records")
    (HERE / "midray_numbers.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
    print("written midray_numbers.json, by_checkpoint.csv, check_by_checkpoint.csv, ablation.csv")
