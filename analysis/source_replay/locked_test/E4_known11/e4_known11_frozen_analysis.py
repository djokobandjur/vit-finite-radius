#!/usr/bin/env python3
"""Frozen analysis of the mid-ray slope rule and its check on E4-Known11.

Fixed on 24 December 2026, while the run on the 11 known checkpoints was still in
progress and before any outcome of it had been read.

Usage: python e4_known11_frozen_analysis.py CASES.csv.gz RESULT.json [--rehearsal]

CASES.csv.gz is written by extract_e4_cases.py. --rehearsal accepts other
checkpoints and leaves out the statements about single checkpoints and the
forecasts. It was used on the six new checkpoints, whose results were known.

NOTATION   All contrasts are Full - S1 and l(t) is the slope contrast.
           m1 = l(1/2), m2 = [l(1/4) + l(3/4)] / 2, c = 4/3 (m2 - m1)
           Slope rule: the sign of m1. Check: keep this ordering if |c| < |m1|.

CONFIRMATORY, in this order. A statement counts only if all earlier ones hold.
  1  Check. The one-sided 95% upper bound of the error among kept orderings is
     below 2%, and at least two thirds of all comparisons are kept.
  2  Check against margin. The error among kept orderings minus the error among
     equally many comparisons with the largest |m1|: 95% interval below zero.
  3  Two slopes. Error of the sign of m2 minus error of the sign of m1: 95%
     interval below zero.
  4  One slope. Error of the sign of m1 minus error of local GGN: 95% interval
     below zero. This repeats the locked test on E3.

EXPECTED   Patterns seen on E2 and E3 that should return, and forecasts: 95%
           intervals for 1,024 new images derived from the 1,024 images of E2
           and E3 on the same checkpoints. Reported one by one as held or not.

Everything else in the output is descriptive.

RULES      All 22,528 comparisons enter, whatever the status of their reference
           integrals. Only integrated GGN uses the PASS cases. The analysis is run
           once, after all cases have arrived. Intervals come from 10,000
           resamples of the images, seed 20261225, and hold for these 11
           checkpoints. They say nothing about other checkpoints.
"""
import json
import sys

import numpy as np
import pandas as pd

SEED, DRAWS = 20261225, 10000
BEIT, SWIN2 = "beit_base_patch16_224.in22k_ft_in22k_in1k", "swinv2_tiny_window8_256.ms_in1k"
KNOWN = [BEIT, SWIN2, "beitv2_base_patch16_224.in1k_ft_in1k", "vit_base_patch16_rope_reg1_gap_256.sbb_in1k",
         "vit_betwixt_patch16_reg4_gap_256.sbb_in1k", "vit_betwixt_patch16_rope_reg4_gap_256.sbb_in1k",
         "vit_medium_patch16_reg1_gap_256.sbb_in1k", "vit_medium_patch16_rope_reg1_gap_256.sbb_in1k",
         "vit_mediumd_patch16_rope_reg1_gap_256.sbb_in1k", "vit_relpos_base_patch16_224.sw_in1k",
         "vit_relpos_medium_patch16_224.sw_in1k"]
FORECAST = {"local_GGN_error": (13.93, 15.51), "one_slope_error": (8.32, 9.39), "two_slopes_error": (4.73, 5.55),
            "kept_by_check": (79.12, 80.65), "error_among_kept": (0.82, 1.23), "BEiT-B_kept": (27.58, 33.06)}


class Images:
    """Percentile intervals from resampled images; every quantity uses the same draws."""

    def __init__(self, path):
        self.g = pd.factorize(path)[0]
        self.n = self.g.max() + 1
        rng = np.random.default_rng(SEED)
        self.w = np.concatenate([rng.multinomial(self.n, np.full(self.n, 1 / self.n), size=500) for _ in range(DRAWS // 500)]).astype(float)

    def draws(self, a, b):
        a, b = (np.bincount(self.g, weights=np.asarray(v, float), minlength=self.n) for v in (a, b))
        return 100 * (self.w @ a) / (self.w @ b)

    def two_sided(self, estimate, z):
        return [round(float(x), 3) for x in (estimate, *np.percentile(z, [2.5, 97.5]))]

    def rate(self, a, b=None):
        b = np.ones(len(a)) if b is None else b
        return self.two_sided(100 * a.sum() / b.sum(), self.draws(a, b))

    def difference(self, a, na, b, nb):
        return self.two_sided(100 * (a.sum() / na.sum() - b.sum() / nb.sum()), self.draws(a, na) - self.draws(b, nb))

    def upper(self, a, b):
        return round(float(np.percentile(self.draws(a, b), 95)), 3)


def main():
    rehearsal = "--rehearsal" in sys.argv
    source, output = [x for x in sys.argv[1:] if x != "--rehearsal"]
    d = pd.read_csv(source, float_precision="round_trip")
    if not rehearsal:
        d = d[d.model.isin(KNOWN)]
        assert d.model.nunique() == 11 and len(d) == 22528 and d.path.nunique() == 1024, "the run is not complete"
    d = d.sort_values(["model", "index", "metric"], kind="stable").reset_index(drop=True)
    assert not d.duplicated(["model", "index", "metric"]).any()
    assert np.isfinite(d[["D", "L0", "L2", "L3", "L34", "G0", "H0", "H3", "CE50"]].to_numpy(float)).all() and np.isfinite(d.P[d.status == "PASS"]).all()
    truth, one = np.sign(d.D.to_numpy()), np.ones(len(d))
    wrong = lambda p: (np.sign(np.asarray(p, float)) != truth).astype(float)
    boot = Images(d.path)
    m1, m2 = d.L3.to_numpy(), ((d.L2 + d.L34) / 2).to_numpy()
    c = 4 / 3 * (m2 - m1)
    local = d.L0 + d.G0 / 2
    e1, e2, el = wrong(m1), wrong(m2), wrong(local)
    keep = (np.abs(c) < np.abs(m1)).astype(float)
    top = np.zeros(len(d))
    top[np.argsort(-np.abs(m1), kind="stable")[: int(keep.sum())]] = 1

    def confirmatory(mask):
        k, t = keep * mask, top * mask
        return {"kept": boot.rate(k, mask), "error_among_kept": boot.rate(e1 * k, k), "upper_bound": boot.upper(e1 * k, k),
                "check_minus_margin": boot.difference(e1 * k, k, e1 * t, t),
                "two_slopes_minus_one": boot.rate((e2 - e1) * mask, mask), "one_slope_minus_local_GGN": boot.rate((e1 - el) * mask, mask)}

    s = confirmatory(one)
    passed = [s["upper_bound"] < 2 and s["kept"][0] >= 200 / 3, s["check_minus_margin"][2] < 0, s["two_slopes_minus_one"][2] < 0, s["one_slope_minus_local_GGN"][2] < 0]
    names = ["1_check", "2_check_against_margin", "3_two_slopes", "4_one_slope"]
    res = {"rows": len(d), "checkpoints": int(d.model.nunique()), "images": int(d.path.nunique()), "status": {k: int(v) for k, v in d.status.value_counts().items()}, "zero_outcomes": int((truth == 0).sum()),
           "CONFIRMATORY": {n: {"holds": bool(p), "confirmed": bool(all(passed[: i + 1]))} for i, (n, p) in enumerate(zip(names, passed))},
           "numbers": s, "counts": {"kept": int(keep.sum()), "wrong_among_kept": int((e1 * keep).sum()), "wrong_among_largest_margins": int((e1 * top).sum()),
                                    "wrong_one_slope": int(e1.sum()), "wrong_two_slopes": int(e2.sum()), "wrong_local_GGN": int(el.sum())}}
    t = pd.DataFrame({"model": d.model, "n": one, "local_GGN": el, "one_slope": e1, "two_slopes": e2, "kept": keep, "wrong_kept": e1 * keep}).groupby("model").sum()
    share = pd.DataFrame({"local_GGN": 100 * t.local_GGN / t.n, "one_slope": 100 * t.one_slope / t.n, "two_slopes": 100 * t.two_slopes / t.n, "kept": 100 * t.kept / t.n, "error_among_kept": 100 * t.wrong_kept / t.kept})
    res["by_checkpoint"] = {m: {k: round(float(v), 2) for k, v in r.items()} for m, r in share.iterrows()}
    accepted = d.model.map(share.kept >= 50).to_numpy(float)
    k = keep * accepted
    mask = {m: (d.model == m).to_numpy(float) for m in share.index[share.kept >= 50]}
    mean = np.mean([boot.draws(e1 * k * v, k * v) for v in mask.values()], axis=0)
    res["with_guard"] = {"rejected_checkpoints": sorted(share.index[share.kept < 50]), "kept": boot.rate(k), "error_among_kept": boot.rate(e1 * k, k), "upper_bound_pooled": boot.upper(e1 * k, k),
                         "mean_over_checkpoints": round(float(share.error_among_kept[share.kept >= 50].mean()), 3), "upper_bound_mean": round(float(np.percentile(mean, 95)), 3)}
    if not rehearsal:
        res["EXPECTED_patterns"] = {
            "BEiT-B is the only checkpoint with less than half of its comparisons kept": res["with_guard"]["rejected_checkpoints"] == [BEIT],
            "more than 10% of the kept orderings of BEiT-B are wrong": bool(share.error_among_kept[BEIT] > 10),
            "less than 2% of the kept orderings of Swin V2-T are wrong": bool(share.error_among_kept[SWIN2] < 2),
            "one slope beats local GGN on every checkpoint except Swin V2-T": sorted(share.index[share.one_slope >= share.local_GGN]) == [SWIN2],
            "with the guard both upper bounds are below 2% and two thirds are kept": bool(res["with_guard"]["upper_bound_pooled"] < 2 and res["with_guard"]["upper_bound_mean"] < 2 and res["with_guard"]["kept"][0] >= 200 / 3)}
        value = {"local_GGN_error": 100 * el.mean(), "one_slope_error": 100 * e1.mean(), "two_slopes_error": 100 * e2.mean(), "kept_by_check": s["kept"][0], "error_among_kept": s["error_among_kept"][0], "BEiT-B_kept": share.kept[BEIT]}
        res["EXPECTED_forecasts"] = {q: {"value": round(float(value[q]), 3), "forecast": list(f), "held": bool(f[0] <= value[q] <= f[1])} for q, f in FORECAST.items()}
    ok = (d.status == "PASS").to_numpy(float)
    h = {"always Full": one, "clean slope": d.L0, "local GGN": local, "local Hessian": d.L0 + d.H0 / 2, "integrated GGN, PASS only": d.P, "loss at 1/2": d.CE50,
         "quadratic model at 1/2": d.CE50 + d.L3 / 2 + d.H3 / 8, "one slope": m1, "two slopes": m2, "m1 + c": m1 + c, "two second-order steps": d.L0 / 2 + d.H0 / 8 + d.L3 / 2 + d.H3 / 8}
    res["errors"] = {q: boot.rate(wrong(p) * ok, ok) if "PASS" in q else boot.rate(wrong(p)) for q, p in h.items()}
    q = (np.abs(m1 - m2) < np.abs(m2)).astype(float)
    z = np.abs(d.H0) / (2 * np.abs(d.L0))
    res["other_checks"] = {"two slopes kept if |m1 - m2| < |m2|": {"kept": boot.rate(q), "error": boot.rate(e2 * q, q)}}
    for cut in (1, .3):
        a = (z < cut).to_numpy(float)
        res["other_checks"]["clean slope kept if the score of Zhang and Wang is below %g" % cut] = {"kept": boot.rate(a), "error": boot.rate(wrong(d.L0) * a, a)}
    a = {k: d["keep_" + k].to_numpy(float) for k in ("D0", "D1", "D2", "D3")}
    res["selectors_at_frozen_cutoffs"] = {k: {"kept": boot.rate(v), "error": boot.rate(el * v, v)} for k, v in a.items()}
    res["selectors_at_frozen_cutoffs"]["D3_minus_D0"] = {"kept": boot.rate(a["D3"] - a["D0"]), "error": boot.difference(el * a["D3"], a["D3"], el * a["D0"], a["D0"])}
    res["by_calibration"] = {g: confirmatory((d.metric == g).to_numpy(float)) for g in ("raw", "centered")}
    with open(output, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
