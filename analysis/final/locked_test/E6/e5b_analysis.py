#!/usr/bin/env python3
"""Locked analysis of E5-B: the slope rule and its check on attention and MLP weights.

Usage     python e5b_analysis.py check CASES.csv.gz RAYS.csv            format and design, shows no outcome
          python e5b_analysis.py gates CASES.csv.gz RAYS.csv OUT.json   first phase: 2 models, 256 images of E3
          python e5b_analysis.py test  CASES.csv.gz RAYS.csv OUT.json   main test: 12 models, 1,024 images of E6
          The option --rehearsal accepts any models and images. Its output is not the test.

STATUS    Fixed together with PLAN_E5B.md, before the first phase. "test" is run once on the main records.
          "gates" decides whether a group of weights goes on. It does not compute whether the rule succeeded.

NOTATION  All contrasts are Full - S1 for one image, model, group of weights and calibration. l(t) and g(t)
          are the slope and the GGN curvature of the loss along the ray, D is the difference of the two
          loss increases at t = 1.
          P0 = l(0) + g(0)/2                       local GGN
          m1 = l(1/2)                              slope rule
          m2 = [l(1/4) + l(3/4)] / 2               two slopes
          m3 = [8 l(1/8) + 11 l(1/2) + 8 l(7/8)] / 27
          c  = 4 (m2 - m1) / 3                     estimated error of m1
          Check: keep the ordering by m1 if |c| < |m1|.
          An ordering is wrong if its sign differs from that of D, or if either of them is zero.

PRIMARY   One test per group of weights. For each model the error of m1 minus the error of P0, over all
          images and both calibrations. Exact two-sided sign-flip test of the mean over models, Holm's
          correction over the groups in the file. Supported: corrected p < 0.05, mean below zero, and mean
          below zero in each calibration.

SECONDARY for each group, read as confirmed only if its primary test is supported
  1  Check. At least two thirds of all comparisons are kept, and the one-sided 95% upper bound of the
     pooled error among them is below 2%.
  2  Two slopes against one. The sign-flip test for m2 minus m1, p < 0.05, below zero in each calibration.
  3  Check against margin. The error among the kept orderings minus the error among equally many
     comparisons with the largest |m1|: 95% interval below zero.
  4  Outer slopes. The test of item 2 for m3 minus m2 (if t = 1/8 and 7/8 were measured).

EXPECTED  for each group, reported one by one as held or not
  1  m1 errs less often than local GGN on at least 10 of the 12 models
  2  m2 errs no more often than m1 on at least 10
  3  m1 errs less often than the better of the two constant answers on at least 10
  4  the check keeps at least half of the comparisons on at least 10

Everything else in the output is descriptive. Intervals: 10,000 resamples of the images, the same draws for all
models and groups, seed 20261226. "two-way" intervals resample the models as well.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

SEED, DRAWS, LIMIT, SHARE = 20261226, 10000, 2.0, 200 / 3
GROUPS, CALIBRATIONS, RAYS = ("qkv", "mlp"), ("layer", "output"), ("S1", "Full")
TARGET, TOLERANCE = {"layer": 0.03, "output": 0.05}, 2.0e-5
INNER, OUTER = ("0", "25", "50", "75"), ("125", "875")
KEYS = ["model", "group", "calibration", "image_id", "ray"]
RAY_COLUMNS = ("model group factor layers dimension weights_sha256 S1_sha256 Full_sha256 clean_dev_ce R best_100 best_200 best_400 second_100 "
               "dev_S1_layer dev_Full_layer dev_S1_output dev_Full_output rho_S1_layer rho_Full_layer rho_S1_output rho_Full_output seconds").split()
SMALL, BASE = {"qkv": (12, 5308416), "mlp": (24, 14155776)}, {"qkv": (12, 21233664), "mlp": (24, 56623104)}
TINY = {"qkv": (12, 6469632), "mlp": (24, 17252352)}
MODELS = {  # digest of the weights; number of layers and of perturbed weights in each group
    "augreg_vit_small": ("c20a91d93f4757b0f581519f21ad91a875cf041764873a7a5bccc8e36f360dbf", SMALL),
    "deit_base": ("cd2da27b74ed7f68b599f16c77af3e1e80f01c75f9ad96029d22ce747a247e8e", BASE),
    "swin_tiny": ("fb01861f793143135fa0d6cd97b1631e4b33eaa3ee162bbea9e62de1c76ebac1", TINY),
    "swinv2_tiny": ("c47f52b4556ff4436aa9502f5efbc93aac77fdab42d9d70dd845931757ff5d65", TINY),
    "beit_base": ("045f8d321781bfb1cd22967f7e10b4a694eb01c9d0482f3f62b3864649fcffea", BASE),
    "beitv2_base": ("f2a8bd0cdb681727f14eaa0a16a93406c009984e85ea33c63ce961a9e816c3b1", BASE),
    "relpos_small": ("9f654e79425b7e5c2d578b2a28efe5c202c6f61a1660cbb619bc94f6e46da25e", SMALL),
    "medium_reg1": ("174643dd773f584985741d2b6eaeef3792896be93a7ffe296b902526c2629a5d", {"qkv": (12, 9437184), "mlp": (24, 25165824)}),
    "moco_v3_base": ("9f583fb485607a2b894af4fa025e63bd24a9b89c8b5f0c2f211f1f44144873c6", BASE),
    "dinov2_small_reg4": ("f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb", SMALL),
    "rope_mixed_deit_base": ("207849ddddb31b66ea0fd5d5b05a3b16ca1b4a470b7d97391a8a8eafdd824aee", BASE),
    "own_deit_P1": ("f38972d2b7d514b7e5fd0f545c00450f4cd9d2bc3f8e9df21a37538268e52ba2", BASE),
}
PILOT = {
    "augreg_vit_base": ("678a1ce471be7da9822fe2508497a5bcf6da4c6802053151b232ba88a42c21a2", BASE),
    "swin_base": ("6544e46498082f24e90b3e5269d909dad03aa016db8711777313c162e136420c", {"qkv": (24, 20938752), "mlp": (48, 55836672)}),
}
HARD = ("beit_base", "swinv2_tiny")


# ------------------------------------------------------------------------------------------------ reading
def read(cases, rays, table, images, rehearsal):
    """Contrasts [model, image, calibration] and the ray table of each group, after checking the design."""
    d = pd.read_csv(cases, float_precision="round_trip", keep_default_na=False)
    outer = all("L" + t in d for t in OUTER)
    nodes = sorted(INNER + (OUTER if outer else ()), key=lambda t: float("0." + t))
    numbers = ["CE" + t for t in nodes] + ["CE1"] + ["L" + t for t in nodes] + ["G" + t for t in nodes]
    assert set(d.columns) == set(KEYS + numbers + ["audit"]), "columns: %s" % sorted(set(d.columns) ^ set(KEYS + numbers + ["audit"]))
    d[numbers] = d[numbers].astype(float)
    assert np.isfinite(d[numbers].to_numpy()).all(), "a value is missing or not finite"
    assert set(d.audit) <= {"", "PASS", "FAIL"} and not d.duplicated(KEYS).any(), "audit entries or duplicated rows"
    r = pd.read_csv(rays, float_precision="round_trip", dtype={"weights_sha256": str, "S1_sha256": str, "Full_sha256": str})
    assert list(r.columns) == RAY_COLUMNS and not r.duplicated(["model", "group"]).any(), "columns or rows of the ray table"
    names = sorted(d.image_id.unique())
    groups = [g for g in GROUPS if g in set(d.group)] if not rehearsal else sorted(d.group.unique())
    known = list(table) if not rehearsal else sorted(d.model.unique())
    assert set(d.group) == set(groups) and set(d.model) <= set(known) and set(zip(d.model, d.group)) == set(zip(r.model, r.group)), "models or groups"
    assert rehearsal or len(names) == images, "%d images instead of %d" % (len(names), images)
    clean = d.groupby(["model", "image_id"]).CE0.agg(["min", "max"])
    assert (clean["max"] - clean["min"]).max() <= 1e-9, "the clean loss of an image differs between rays"
    out = {}
    for g in groups:
        x = d[d.group == g]
        models = [m for m in known if m in set(x.model)]
        K, N = len(models), len(names)
        assert len(x) == K * N * 4 and set(x.calibration) == set(CALIBRATIONS) and set(x.ray) == set(RAYS), "group %s is not complete" % g
        x = x.assign(k=pd.Categorical(x.model, models).codes, i=pd.Categorical(x.image_id, names).codes, j=pd.Categorical(x.calibration, CALIBRATIONS).codes, s=pd.Categorical(x.ray, RAYS).codes)
        x = x.sort_values(["k", "i", "j", "s"], kind="stable")
        cube = {c: x[c].to_numpy().reshape(K, N, 2, 2) for c in numbers + ["audit"]}
        # the stored slope must be the derivative of the stored loss: Simpson's rule on [1/4, 3/4], median ratio
        a, b = cube["CE75"] - cube["CE25"], (cube["L25"] + 4 * cube["L50"] + cube["L75"]) / 12
        fit = np.array([np.median((a[k] / np.where(b[k] == 0, np.nan, b[k]))[b[k] != 0]) for k in range(K)])
        assert ((fit > 2 / 3) & (fit < 3 / 2)).all(), "slope and loss do not match: %s" % dict(zip(models, fit.round(3)))
        t = r[r.group == g].set_index("model").loc[models]
        assert t.factor.nunique() == 1 and float(t.factor.iloc[0]) in (1.0, 0.5, 0.25), "one factor per group"
        assert t.best_400.notna().nunique() == 1, "all searches of a group go to 200 steps or all go to 400"
        for c in CALIBRATIONS:
            for s in RAYS:
                assert ((t["rho_%s_%s" % (s, c)] - TARGET[c] * t.factor).abs() <= TOLERANCE * (1 + 1e-6)).all(), "a ray misses its target"
        if not rehearsal:
            for m in models:
                digest, size = table[m]
                assert t.weights_sha256[m] == digest and (int(t.layers[m]), int(t.dimension[m])) == size[g], "weights or layers of %s, group %s" % (m, g)
        contrast = lambda c: cube[c][..., 1] - cube[c][..., 0]
        change = lambda c: contrast(c) - contrast("CE0")
        X = {"L" + n: contrast("L" + n) for n in nodes}
        X.update({"G" + n: contrast("G" + n) for n in nodes}, D=change("CE1"), CE50=change("CE50"), failed=(cube["audit"] == "FAIL").any(axis=3), audited=int((cube["audit"] != "").sum()))
        out[g] = dict(X=X, models=models, rays=t, N=N, outer=outer, fit=fit)
    return out


def last_doubling(t):
    """Share of the final increase of the development loss that the last doubling of the steps added."""
    longer = t.best_400.notna()
    end, before = t.best_400.where(longer, t.best_200), t.best_200.where(longer, t.best_100)
    return ((end - before) / (end - t.clean_dev_ce)).astype(float)


# ------------------------------------------------------------------------------------------------ first phase
def gates(data):
    res = {}
    for g, q in data.items():
        t, D = q["rays"], q["X"]["D"]
        gain, longer = last_doubling(t), bool(t.best_400.notna().all())
        rise = pd.concat([t["dev_%s_%s" % (s, c)] - t.clean_dev_ce for s in RAYS for c in CALIBRATIONS], axis=1).max(axis=1)
        share = 100 * (D > 0).mean(axis=1)
        factor = float(t.factor.iloc[0])
        size, settled, mixed = bool((rise <= 0.08).all()), bool((gain <= 0.03).all()), bool(((share >= 5) & (share <= 95)).all())
        if not size:
            decision = "halve both targets of this group and repeat its first phase" if factor > 0.25 else "stop"
        elif not settled:
            decision = "stop" if longer else "continue the best start to 400 steps, here and in the main phase"
        else:
            decision = "go" if mixed else "stop"
        res[g] = {"factor": factor, "largest_rise_of_the_development_loss": rise.to_dict(), "size_ok": size, "added_by_the_last_doubling": gain.to_dict(), "steps": 400 if longer else 200, "settled": settled,
                  "Full_worse_percent": {m: dict(zip(CALIBRATIONS, map(float, share[k]))) for k, m in enumerate(q["models"])}, "not_trivial": mixed, "DECISION": decision,
                  "recorded_only": {"second_best_start_relative_to_best_after_100_steps": ((t.second_100 - t.clean_dev_ce) / (t.best_100 - t.clean_dev_ce)).to_dict(), "gpu_hours": float(t.seconds.sum() / 3600)}}
    return res


# ------------------------------------------------------------------------------------------------ statistics
def flips(v):
    """Exact two-sided sign-flip test of the mean over models."""
    s = 1 - 2 * ((np.arange(2 ** len(v))[:, None] >> np.arange(len(v))) & 1)
    return float((np.abs(s @ v) >= np.abs(v.sum()) - 1e-9).mean())


def counts(v):
    a, b = int((v < 0).sum()), int((v > 0).sum())
    return {"better": a, "worse": b, "equal": len(v) - a - b, "p_sign_test": float(stats.binomtest(a, a + b).pvalue) if a + b else 1.0}


def analyse(q, W, on=None, use=None):
    """All quantities for one group. on: comparisons that enter, use: models that enter."""
    X, models, K, N = q["X"], q["models"], len(q["models"]), q["N"]
    use = np.arange(K) if use is None else np.asarray(use)
    mask = np.zeros((K, N, 2))
    mask[use] = 1
    on = mask if on is None else mask * on
    truth = np.sign(X["D"])
    wrong = lambda p: ((np.sign(p) != truth) | (truth == 0)).astype(float)
    m1, m2, P0 = X["L50"], (X["L25"] + X["L75"]) / 2, X["L0"] + X["G0"] / 2
    c = 4 * (m2 - m1) / 3
    rules = {"always Full": np.ones_like(m1), "always S1": -np.ones_like(m1), "clean slope": X["L0"], "local GGN": P0, "integrated GGN, estimated": X["L0"] + (X["G0"] + 3 * X["G25"] + X["G50"] + X["G75"]) / 12,
             "loss at 1/2": X["CE50"], "slope at 1/4": X["L25"], "slope at 1/2 (m1)": m1, "slope at 3/4": X["L75"], "two slopes (m2)": m2, "m1 + c": m1 + c}
    if q["outer"]:
        rules["outer slopes (m3)"] = (8 * X["L125"] + 11 * m1 + 8 * X["L875"]) / 27
    E = {k: wrong(p) * on for k, p in rules.items()}
    e1, e2, e0 = E["slope at 1/2 (m1)"], E["two slopes (m2)"], E["local GGN"]
    keep = (np.abs(c) < np.abs(m1)) * on

    images = lambda a: a.sum(axis=(0, 2))
    draw = lambda a, b: 100 * (W @ images(a)) / np.maximum(W @ images(b), 1e-300)
    two = lambda x, z: [float(x), *map(float, np.percentile(z, [2.5, 97.5]))]
    rate = lambda a, b: two(100 * a.sum() / b.sum(), draw(a, b))
    gap = lambda a, na, b, nb: two(100 * (a.sum() / na.sum() - b.sum() / nb.sum()), draw(a, na) - draw(b, nb))
    upper = lambda a, b: float(np.percentile(draw(a, b), 95))
    per = lambda a, b=on: 100 * a.sum(axis=(1, 2))[use] / np.maximum(b.sum(axis=(1, 2))[use], 1)

    def one_calibration(a, j):
        z = np.zeros_like(a)
        z[..., j] = a[..., j]
        return z

    def largest(score, k):          # the k comparisons with the largest score among those that enter
        t, idx = np.zeros(K * N * 2), np.flatnonzero(on.ravel())
        t[idx[np.argsort(-score.ravel()[idx], kind="stable")[: int(k)]]] = 1
        return t.reshape(K, N, 2)

    def two_way(a, b):          # models and images resampled together
        A, B, gen, out = a.sum(axis=2)[use], b.sum(axis=2)[use], np.random.default_rng(SEED + 1), []
        for s in range(0, len(W), 500):
            u, w = gen.multinomial(len(use), np.full(len(use), 1 / len(use)), size=500).astype(float), W[s: s + 500]
            out.append(100 * ((u @ A) * w).sum(axis=1) / np.maximum(((u @ B) * w).sum(axis=1), 1))
        return np.concatenate(out)

    def against(a, b):          # difference of two error rates, one value per model
        v = per(a) - per(b)
        by = {n: float((per(one_calibration(a, j), one_calibration(on, j)) - per(one_calibration(b, j), one_calibration(on, j))).mean()) for j, n in enumerate(CALIBRATIONS)}
        loo = [(flips(np.delete(v, i)), float(np.delete(v, i).mean()), models[use[i]]) for i in range(len(v))] if len(v) > 2 else []
        r = {"mean_over_models": float(v.mean()), "p": flips(v), "by_calibration": by, "same_direction": all(x < 0 for x in by.values()), "pooled": rate(a - b, on), "two-way": list(map(float, np.percentile(two_way(a - b, on), [2.5, 97.5]))), **counts(v)}
        if loo:
            r["largest_p_without_one_model"] = dict(zip(("p", "mean", "without"), max(loo)))
        return r

    held = lambda r: bool(r["mean_over_models"] < 0 and r["p"] < 0.05 and r["same_direction"])
    margin = largest(np.abs(m1), keep.sum())
    cover, risk = per(keep), 100 * (e1 * keep).sum(axis=(1, 2))[use] / np.maximum(keep.sum(axis=(1, 2))[use], 1)
    good = use[cover >= 50]
    kg = np.zeros_like(keep)
    kg[good] = keep[good]
    check = {"kept": rate(keep, on), "error_among_kept": rate(e1 * keep, keep), "upper_bound": upper(e1 * keep, keep), "mean_over_models": float(risk.mean()), "errors_flagged": float(100 * (1 - (e1 * keep).sum() / max(e1.sum(), 1))),
             "minus_margin": gap(e1 * keep, keep, e1 * margin, margin), "two-way_kept": list(map(float, np.percentile(two_way(keep, on), [2.5, 97.5]))), "two-way_upper_bound": float(np.percentile(two_way(e1 * keep, keep), 95)),
             "by_calibration": {n: {"kept": rate(one_calibration(keep, j), one_calibration(on, j)), "error_among_kept": rate(one_calibration(e1 * keep, j), one_calibration(keep, j)), "upper_bound": upper(one_calibration(e1 * keep, j), one_calibration(keep, j))} for j, n in enumerate(CALIBRATIONS)}}
    guard = {"rejected_models": [models[k] for k in use if k not in good]}
    if len(good):
        guard.update(kept=rate(kg, on), error_among_kept=rate(e1 * kg, kg), upper_bound=upper(e1 * kg, kg))
    q2 = (np.abs(m1 - m2) < np.abs(m2)) * on
    primary, slopes = against(e1, e0), against(e2, e1)
    constant = np.minimum(per(E["always Full"]), per(E["always S1"]))
    table = {"local_GGN": per(e0), "one_slope": per(e1), "two_slopes": per(e2), "better_constant": constant, "kept": cover, "error_among_kept": risk, "Full_worse": 100 - per(E["always Full"])}
    res = {"models": len(use), "comparisons": int(on.sum()), "zero_outcomes": int((on * (truth == 0)).sum()), "primary": primary, "check": check, "check_with_guard": guard, "two_slopes_minus_one": slopes,
           "errors": {k: rate(v, on) for k, v in E.items()}, "better_constant_mean": float(constant.mean()), "check_of_m2": {"kept": rate(q2, on), "error_among_kept": rate(e2 * q2, q2)},
           "counts": {"local_GGN": int(e0.sum()), "one_slope": int(e1.sum()), "two_slopes": int(e2.sum()), "repaired": int((e0 * (1 - e1)).sum()), "introduced": int((e1 * (1 - e0)).sum()), "kept": int(keep.sum()), "wrong_among_kept": int((e1 * keep).sum()),
                      "wrong_among_largest_margins": int((e1 * margin).sum()), "local_errors_that_favor_S1": int((e0 * (P0 < 0)).sum())},
           "by_model": {models[k]: {n: float(v[i]) for n, v in table.items()} for i, k in enumerate(use)}}
    if q["outer"]:
        res["outer_slopes_minus_two"] = against(E["outer slopes (m3)"], e2)
    res["SECONDARY"] = {"1_check": bool(check["kept"][0] >= SHARE and check["upper_bound"] < LIMIT), "2_two_slopes": held(slopes), "3_check_against_margin": bool(check["minus_margin"][2] < 0), "4_outer_slopes": held(res["outer_slopes_minus_two"]) if q["outer"] else None}
    n = {"1_slope_beats_local_GGN": int((per(e1) < per(e0)).sum()), "2_two_slopes_no_worse_than_one": int((per(e2) <= per(e1)).sum()), "3_slope_beats_the_better_constant": int((per(e1) < constant).sum()), "4_check_keeps_at_least_half": int((cover >= 50).sum())}
    res["EXPECTED"] = {k: [v, bool(v >= 10)] for k, v in n.items()}
    return res


def test(data):
    N = next(iter(data.values()))["N"]
    rng = np.random.default_rng(SEED)
    W = np.concatenate([rng.multinomial(N, np.full(N, 1 / N), size=500) for _ in range(DRAWS // 500)]).astype(float)
    res = {g: {"main": analyse(q, W)} for g, q in data.items()}
    order, running = sorted(res, key=lambda g: res[g]["main"]["primary"]["p"]), 0.0
    for i, g in enumerate(order):          # Holm
        p = res[g]["main"]["primary"]
        running = max(running, min(1.0, (len(order) - i) * p["p"]))
        p["p_holm"] = running
        p["SUPPORTED"] = bool(running < 0.05 and p["mean_over_models"] < 0 and p["same_direction"])
    for g, q in data.items():
        m, t = q["models"], q["rays"]
        gain = last_doubling(t)
        res[g]["rays"] = {"factor": float(t.factor.iloc[0]), "missing_models": [k for k in MODELS if k not in m], "added_by_the_last_doubling": gain.to_dict(), "rise_of_the_development_loss": {"%s_%s" % (s, c): (t["dev_%s_%s" % (s, c)] - t.clean_dev_ce).to_dict() for s in RAYS for c in CALIBRATIONS}, "loss_change_over_integrated_slope": dict(zip(m, map(float, q["fit"])))}
        res[g]["audited_rays"], res[g]["failed_audits"] = q["X"]["audited"], int(q["X"]["failed"].sum())
        settled = [i for i, k in enumerate(m) if gain[k] <= 0.03]
        if 2 < len(settled) < len(m):
            res[g]["only_settled_searches"] = analyse(q, W, use=settled)
        if len(set(HARD) & set(m)):
            res[g]["without_BEiT-B_and_Swin_V2-T"] = analyse(q, W, use=[i for i, k in enumerate(m) if k not in HARD])
        if q["X"]["failed"].any():
            res[g]["without_failed_audits"] = analyse(q, W, on=(~q["X"]["failed"]).astype(float))
    return res


def summary(res):
    f = lambda v: "%.2f [%.2f, %.2f]" % tuple(v)
    for g, r in res.items():
        a = r["main"]
        p, c, e = a["primary"], a["check"], a["errors"]
        print("\n%s: %d models, %d comparisons" % (g, a["models"], a["comparisons"]))
        print("  errors: local GGN %s, m1 %s, m2 %s" % (f(e["local GGN"]), f(e["slope at 1/2 (m1)"]), f(e["two slopes (m2)"])))
        print("  PRIMARY m1 - local GGN: %.2f points over models, p = %.5f, Holm %.5f, better on %d of %d -> %s" % (p["mean_over_models"], p["p"], p["p_holm"], p["better"], a["models"], "SUPPORTED" if p["SUPPORTED"] else "NOT SUPPORTED"))
        print("  check: kept %s, wrong %s, upper bound %.2f" % (f(c["kept"]), f(c["error_among_kept"]), c["upper_bound"]))
        print("  secondary:", a["SECONDARY"], "\n  expected:", a["EXPECTED"])


def main():
    rehearsal = "--rehearsal" in sys.argv
    command, cases, rays, *output = [x for x in sys.argv[1:] if x != "--rehearsal"]
    assert command in ("check", "gates", "test")
    first = command == "gates" or (command == "check" and set(pd.read_csv(rays).model) <= set(PILOT))
    data = read(cases, rays, PILOT if first else MODELS, 256 if first else 1024, rehearsal)
    for g, q in data.items():
        missing = [k for k in (PILOT if first else MODELS) if k not in q["models"]]
        assert rehearsal or not missing or (not first and len(missing) <= 2), "group %s cannot be interpreted, missing: %s" % (g, missing)
        print("%s: %d models, %d images, %s, factor %g, audited rays %d, missing models: %s" % (g, len(q["models"]), q["N"], "six positions" if q["outer"] else "four positions", q["rays"].factor.iloc[0], q["X"]["audited"], missing if not rehearsal else "-"))
    if command == "check":
        return print("The format and the design are in order.")
    res = gates(data) if command == "gates" else test(data)
    with open(output[0], "w") as f:
        json.dump(res, f, indent=1, allow_nan=False)
    print(json.dumps(res, indent=1)) if command == "gates" else summary(res)


if __name__ == "__main__":
    main()
