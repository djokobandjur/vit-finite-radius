#!/usr/bin/env python3
"""Frozen analysis of the mid-ray slope rule on E3. Fixed on 23 December 2026,
before any slope from the E3 records was read.

Usage: python e3_frozen_analysis.py E3_slopes.csv.gz candidate.json RESULT.json

candidate.json holds the selectors D0-D3 frozen on E2 (SHA-256 252d62b5...).

PRIMARY    Rule: the ray with the larger loss slope at t = 1/2 is the more damaging one.
           Comparator: local GGN, sign(L_0 + G_0 / 2).
           Outcome: wrong-ordering rate of the rule minus that of local GGN, all rows.
           Interval: 95% percentile, 10,000 resamples of the images, seed 20261224.
           Confirmed when the upper limit is below zero.
SECONDARY  (a) rule minus integrated GGN, PASS rows only
           (b) local GGN with its sign flipped where D3 risk > 0.5, minus the rule
           (c) both error rates for each checkpoint
           (d) error of the slope rule at every t = j/16
           (e) D0 and D3 at their frozen cutoffs, at 80% coverage, and E-AURC
Nothing else computed on E3 counts as confirmatory.
"""
import hashlib
import json
import sys

import numpy as np
import pandas as pd

EPS = 1e-15
SEED, DRAWS = 20261224, 10000


def mag(a):
    return np.log10(np.maximum(np.abs(np.asarray(a, float)), EPS))


def features(d, depth):
    """Feature contract of the frozen selectors: nodes t = 0, 1/8, 1/4, 1/2."""
    p = d.L_0 + d.G_0 / 2
    h = d.L_0 + d.H_0 / 2
    f = [mag(p), mag(d.clean_ce), mag(d.L_0), mag(d.G_0), mag(h - p) - mag(p), (p * h < 0).to_numpy(float)]
    for j in (2, 4, 8)[:depth]:
        u, v, w = d["L_%d" % j], d["G_%d" % j], d["H_%d" % j]
        f += [mag(u - d.L_0) - mag(p), (u * p < 0).to_numpy(float), mag(v - d.G_0) - mag(p),
              mag(w - v) - mag(p), ((w - v) * p < 0).to_numpy(float)]
    return np.column_stack(f)


def risk(d, m):
    z = m["a"] + ((features(d, m["depth"]) - np.array(m["mu"])) / np.array(m["sd"])) @ np.array(m["w"])
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def wrong(prediction, d):
    return (np.sign(np.asarray(prediction, float)) != np.sign(d.D.to_numpy())).astype(float)


def interval(value, images):
    """Mean of value in percent with an image-cluster percentile interval."""
    g = pd.factorize(images)[0]
    n = g.max() + 1
    total, size = np.bincount(g, weights=value, minlength=n), np.bincount(g, minlength=n).astype(float)
    rng = np.random.default_rng(SEED)
    out = []
    for _ in range(DRAWS // 100):
        w = rng.multinomial(n, np.full(n, 1 / n), size=100).astype(float)
        out.append(100 * (w @ total) / (w @ size))
    lo, hi = np.percentile(np.concatenate(out), [2.5, 97.5])
    return [round(float(x), 3) for x in (100 * value.mean(), lo, hi)]


def eaurc(score, y):
    n = np.arange(1, len(y) + 1)
    order = np.argsort(score, kind="stable")
    return float(1000 * ((np.cumsum(y[order]) / n).mean() - (np.cumsum(np.sort(y)) / n).mean()))


def main(source, candidate, output):
    raw = open(candidate, "rb").read()
    assert hashlib.sha256(raw).hexdigest().startswith("252d62b5"), "not the frozen candidate"
    sel = json.loads(raw)["p6"]
    d = pd.read_csv(source, float_precision="round_trip")
    assert not d.duplicated(["model", "index", "metric"]).any() and (d.D != 0).all()
    local = d.L_0 + d.G_0 / 2
    e_local, e_slope = wrong(local, d), wrong(d.L_8, d)
    ok = (d.status == "PASS").to_numpy()
    r = {k: risk(d, sel["P0_" + k]) for k in ("D0", "D3")}
    e_flip = wrong(np.where(r["D3"] > .5, -local, local), d)
    primary = interval(e_slope - e_local, d.path)
    res = {
        "rows": len(d), "pass_rows": int(ok.sum()), "models": int(d.model.nunique()), "images": int(d.path.nunique()),
        "local_GGN_error": [int(e_local.sum())] + interval(e_local, d.path),
        "slope_error": [int(e_slope.sum())] + interval(e_slope, d.path),
        "PRIMARY_slope_minus_local_GGN_pp": primary,
        "PRIMARY_confirmed": bool(primary[2] < 0),
        "integrated_GGN_error_PASS": interval(wrong(d.P, d)[ok], d.path[ok]),
        "a_slope_minus_integrated_GGN_PASS_pp": interval((e_slope - wrong(d.P, d))[ok], d.path[ok]),
        "D3_flip_error": [int(e_flip.sum())] + interval(e_flip, d.path),
        "b_D3_flip_minus_slope_pp": interval(e_flip - e_slope, d.path),
        "c_by_model_percent": {m: [round(100 * float(e_local[i].mean()), 2), round(100 * float(e_slope[i].mean()), 2)]
                               for m, i in ((m, (d.model == m).to_numpy()) for m in sorted(d.model.unique()))},
        "d_slope_error_by_t_percent": {"%d/16" % j: round(100 * float(wrong(d["L_%d" % j], d).mean()), 2) for j in range(17)},
        "e_selectors": {},
    }
    for k in ("D0", "D3"):
        keep = r[k] <= sel["P0_" + k]["cut"]
        top = np.argsort(r[k], kind="stable")[: len(d) * 4 // 5]
        res["e_selectors"][k] = {"kept": int(keep.sum()), "coverage_percent": round(100 * float(keep.mean()), 2),
                                 "wrong_kept": int(e_local[keep].sum()), "risk_percent": round(100 * float(e_local[keep].mean()), 2),
                                 "wrong_at_80": int(e_local[top].sum()), "EAURC_x1000": round(eaurc(r[k], e_local), 2)}
    with open(output, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
