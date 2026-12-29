#!/usr/bin/env python3
"""Supplementary analysis of E5-B at the full targets: the same weight rays, lengthened from factor 1/4 to 1.

Usage     python e5b_full_targets.py SHORT_CASES.csv.gz SHORT_RAYS.csv LONG_CASES.csv.gz LONG_RAYS.csv OUT.json
          The option --rehearsal marks the output as a trial on invented data.

STATUS    Fixed together with PLAN_E5B_puni_ciljevi.md before any outcome at the full targets was read.
          The criteria are those of e5b_analysis.py, which is used unchanged: first
              python e5b_analysis.py test LONG_CASES.csv.gz LONG_RAYS.csv RESULT.json
          This program adds the comparison with the short rays. It decides nothing except the wording (item 1).

SHORT     tables of the fourth locked test (factor 1/4). LONG: the new tables (factor 1).

OUTPUT    for each group of weights (error = percent of misordered comparisons, 95% intervals over images)
  1  wording      is the whole interval of the error of local GGN above 5%
  2  curve        error and median absolute error of local GGN and of the mid-ray slope at 1/16, 1/8 and 1/4 of the
                  full target (short rays) and at 1/4, 1/2 and 1 (long rays), and the exponents of the median error
  3  growth       error at the full target minus error at a quarter of it, for the same images
  4  integration  GGN integrated along the ray (estimate from four positions): errors, corrected and introduced
  5  size         errors among comparisons with |D| above 0.001 and 0.01 CE
  6  rise         mean change of the loss on E6 and on A by model, calibration and ray, and the errors separately for the
                  models and calibrations in which neither ray raises the mean loss on E6 by more than 0.08 CE and for the others
  7  overlap      a quarter of the long ray against the whole short ray: agreement of the sign of D and ratio of |D|
"""
import importlib.util
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("e5b_analysis", str(HERE / "e5b_analysis.py"))
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)
WORDING, RISE = 5.0, 0.08


def main():
    rehearsal = "--rehearsal" in sys.argv
    short_cases, short_rays, long_cases, long_rays, output = [x for x in sys.argv[1:] if x != "--rehearsal"]
    short, long_ = (A.read(c, r, A.MODELS, 1024, False) for c, r in ((short_cases, short_rays), (long_cases, long_rays)))
    names = [sorted(A.pd.read_csv(c, usecols=["image_id"]).image_id.unique()) for c in (short_cases, long_cases)]
    assert names[0] == names[1], "the two tables do not hold the same images"
    clean = [A.pd.read_csv(c, usecols=["model", "image_id", "CE0"], float_precision="round_trip").groupby(["model", "image_id"]).CE0.first() for c in (short_cases, long_cases)]
    common = clean[0].index.intersection(clean[1].index)
    assert len(common) == len(clean[1]) and (clean[0][common] - clean[1][common]).abs().max() <= 1e-9, "the clean losses differ"
    level = A.pd.read_csv(long_cases, usecols=["model", "group", "calibration", "ray", "CE0", "CE1"], float_precision="round_trip")
    level["rise"] = level.CE1 - level.CE0
    level = level.groupby(["group", "model", "calibration", "ray"]).rise.mean()

    N = 1024
    rng = np.random.default_rng(A.SEED)
    W = np.concatenate([rng.multinomial(N, np.full(N, 1 / N), size=500) for _ in range(A.DRAWS // 500)]).astype(float)
    result = {"rehearsal": rehearsal}
    for g, q in long_.items():
        s, models = short[g], q["models"]
        at = [s["models"].index(m) for m in models]
        for column in ("weights_sha256", "S1_sha256", "Full_sha256"):
            assert (q["rays"][column] == s["rays"].loc[models, column]).all(), "not the same %s in group %s" % (column, g)
        assert float(q["rays"].factor.iloc[0]) == 1.0 and float(s["rays"].factor.iloc[0]) == 0.25, "factors"
        old, new = (t.loc[models, ["dev_%s_%s" % (r, k) for r in A.RAYS for k in A.CALIBRATIONS]].to_numpy(float) for t in (s["rays"], q["rays"]))
        assert np.isfinite(new).all() and not (new == old).any(), "the losses on A were not measured again at the new length"
        X, S = q["X"], {k: v[at] for k, v in s["X"].items() if isinstance(v, np.ndarray)}
        # the loss at t = 1/4 is not among the contrasts of e5b_analysis.py, so it is read here
        quarter = []
        for path in (short_cases, long_cases):
            d = A.pd.read_csv(path, usecols=A.KEYS + ["CE0", "CE25"], float_precision="round_trip")
            d = d[(d.group == g) & d.model.isin(models)]
            d["y"] = d.CE25 - d.CE0
            w = d.pivot_table(index=["model", "image_id", "calibration"], columns="ray", values="y")
            v = (w.Full - w.S1).unstack("calibration")[list(A.CALIBRATIONS)]
            quarter.append(np.stack([v.loc[m].sort_index().to_numpy() for m in models]))
        S["CE25"], X["CE25"] = quarter

        images = lambda a: a.sum(axis=(0, 2))
        draws = lambda a, b: 100 * (W @ images(a)) / np.maximum(W @ images(b), 1e-300)
        two = lambda x, z: [float(x), *map(float, np.percentile(z, [2.5, 97.5]))]
        one = np.ones_like(X["D"])
        rate = lambda a, b=one: two(100 * a.sum() / b.sum(), draws(a.astype(float), b.astype(float))) if b.sum() else None
        wrong = lambda p, t: (np.sign(p) != np.sign(t)) | (t == 0)

        # contrasts on a fraction f of a ray: local GGN f l(0) + f^2 g(0)/2, slope f l(f/2), truth from the loss at f
        points = []
        for Y, base in ((S, 0.25), (X, 1.0)):
            for f, node, end in ((0.25, "L125", "CE25"), (0.5, "L25", "CE50"), (1.0, "L50", "D")):
                if node in Y:
                    points.append((base * f, "short" if base < 1 else "long", f * Y["L0"] + f * f * Y["G0"] / 2, f * Y[node], Y[end]))
        curve = [{"part_of_the_full_target": lam, "rays": which, "local_GGN": rate(wrong(P, t)), "slope": rate(wrong(m, t)),
                  "median_error_local_GGN": float(np.median(np.abs(P - t))), "median_error_slope": float(np.median(np.abs(m - t)))} for lam, which, P, m, t in points]
        fit = lambda rows, key: float(np.polyfit(np.log([r["part_of_the_full_target"] for r in rows]), np.log([r[key] for r in rows]), 1)[0])
        exponents = {n: {k: fit(rows, "median_error_" + k) for k in ("local_GGN", "slope")} for n, rows in (("long rays", [r for r in curve if r["rays"] == "long"]), ("1/16 to 1", [r for r in curve if r["rays"] == "long" or r["part_of_the_full_target"] < 0.25]))}

        P0, m1, D = X["L0"] + X["G0"] / 2, X["L50"], X["D"]
        Q0, n1, E = S["L0"] + S["G0"] / 2, S["L50"], S["D"]
        c = 4 * ((X["L25"] + X["L75"]) / 2 - m1) / 3
        keep = np.abs(c) < np.abs(m1)
        e0, e1 = wrong(P0, D), wrong(m1, D)
        P = X["L0"] + (X["G0"] + 3 * X["G25"] + X["G50"] + X["G75"]) / 12
        ep, V, B = wrong(P, D), P - P0, D - P
        above = {str(x): {"share": rate(np.abs(D) > x), "local_GGN": rate(e0 & (np.abs(D) > x), np.abs(D) > x), "slope": rate(e1 & (np.abs(D) > x), np.abs(D) > x)} for x in (0.001, 0.01)}
        largest = np.array([[max(level[(g, m, k, r)] for r in A.RAYS) for k in A.CALIBRATIONS] for m in models])
        small = np.broadcast_to((largest <= RISE)[:, None, :], D.shape)
        part = lambda z: {"cells": int((largest <= RISE).sum() if z is small else (largest > RISE).sum()), "local_GGN": rate(e0 & z, z), "slope": rate(e1 & z, z), "kept": rate(keep & z, z), "wrong_among_kept": rate(e1 & keep & z, keep & z)}
        large = ~small
        local = rate(e0)
        grow = lambda a, b: two(100 * (a.mean() - b.mean()), draws(a.astype(float), one) - draws(b.astype(float), one))
        result[g] = {
            "models": len(models), "comparisons": int(D.size), "missing_models": [m for m in A.MODELS if m not in models],
            "1_wording": {"local_GGN": local, "slope": rate(e1), "whole_interval_above_5_percent": bool(local[1] > WORDING)},
            "2_curve": curve, "2_exponents": exponents,
            "3_growth": {"local_GGN": grow(e0, wrong(Q0, E)), "slope": grow(e1, wrong(n1, E))},
            "4_integration": {"error": rate(ep), "local_errors": int(e0.sum()), "corrected": int((e0 & ~ep).sum()), "introduced": int((ep & ~e0).sum()), "median_absB_over_absV": float(np.median(np.abs(B)) / np.median(np.abs(V)))},
            "5_size": above,
            "6_rise": {"on E6": {m: {k: {r: float(level[(g, m, k, r)]) for r in A.RAYS} for k in A.CALIBRATIONS} for m in models},
                       "on A": {m: {k: {r: float(q["rays"]["dev_%s_%s" % (r, k)][m] - q["rays"].clean_dev_ce[m]) for r in A.RAYS} for k in A.CALIBRATIONS} for m in models},
                       "at most 0.08 CE on E6": part(small), "above 0.08 CE on E6": part(large)},
            "7_overlap": {"same_sign_percent": float(100 * np.mean(np.sign(X["CE25"]) == np.sign(E))), "median_ratio_of_absD": float(np.median(np.abs(X["CE25"][E != 0]) / np.abs(E[E != 0])))},
        }
    with open(output, "w") as f:
        json.dump(result, f, indent=1, allow_nan=False)
    show = lambda v: "-" if v is None else "%.2f [%.2f, %.2f]" % tuple(v)
    for g, r in result.items():
        if g == "rehearsal":
            continue
        print("\n%s: %d models, %d comparisons%s" % (g, r["models"], r["comparisons"], "  (REHEARSAL, invented data)" if rehearsal else ""))
        print("  1 local GGN wrong %s, slope %s, local GGN above 5%%: %s" % (show(r["1_wording"]["local_GGN"]), show(r["1_wording"]["slope"]), r["1_wording"]["whole_interval_above_5_percent"]))
        for p in r["2_curve"]:
            print("  2 %-6s %.4f  local GGN %s  slope %s" % (p["rays"], p["part_of_the_full_target"], show(p["local_GGN"]), show(p["slope"])))
        print("    exponents", {k: {n: round(x, 2) for n, x in v.items()} for k, v in r["2_exponents"].items()})
        print("  3 growth from a quarter: local GGN %s, slope %s" % (show(r["3_growth"]["local_GGN"]), show(r["3_growth"]["slope"])))
        i = r["4_integration"]
        print("  4 integrated GGN wrong %s, corrected %d of %d, introduced %d, |B|/|V| %.1f" % (show(i["error"]), i["corrected"], i["local_errors"], i["introduced"], i["median_absB_over_absV"]))
        for x, v in r["5_size"].items():
            print("  5 |D| > %s: share %s, local GGN %s, slope %s" % (x, show(v["share"]), show(v["local_GGN"]), show(v["slope"])))
        for k in ("at most 0.08 CE on E6", "above 0.08 CE on E6"):
            v = r["6_rise"][k]
            print("  6 %s: %d of %d cells, local GGN %s, slope %s, kept %s, wrong among kept %s" % (k, v["cells"], 2 * r["models"], *(show(v[n]) for n in ("local_GGN", "slope", "kept", "wrong_among_kept"))))
        print("  7 overlap: same sign %.2f%%, ratio of |D| %.3f" % (r["7_overlap"]["same_sign_percent"], r["7_overlap"]["median_ratio_of_absD"]))


if __name__ == "__main__":
    main()
