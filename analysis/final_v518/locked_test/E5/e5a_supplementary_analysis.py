#!/usr/bin/env python3
"""Supplementary analysis of E5-A: the slope rule and its check on checkpoints on which neither had been evaluated.

Usage: python e5a_supplementary_analysis.py CASES.csv.gz RESULT.json [--rehearsal]

STATUS    The primary analysis of E5-A is analyze.py in the code folder of the experiment
          (SHA-256 c52854a4e18563e3061b1a032d2d4c7bc8198bc150fbde0e9ef69b926aa27059). It
          was fixed together with the measurement code before the first image was run. Its
          primary outcome is an exact sign test over the 18 checkpoints, its secondary
          outcome the check: upper bound of the error among kept orderings below 2%, with
          at least two thirds of the comparisons kept. That file is run first, unchanged.
          The present file was written after the runs, on 25 December 2026, and before any
          outcome was read. It adds what the draft plan of 24 December had asked for and
          the four criteria of the test on the 11 known checkpoints. It cannot replace a
          primary outcome that is not met.

NOTATION  All contrasts are Full - S1 and l(t) is the slope contrast.
          m1 = l(1/2), m2 = [l(1/4) + l(3/4)] / 2, c = 4/3 (m2 - m1)
          Slope rule: the sign of m1. Check: keep this ordering if |c| < |m1|.
          Guard: a checkpoint is rejected as a whole if the check keeps fewer than half of
          its comparisons. Rejected comparisons count as not kept.

PANELS    all18   every checkpoint of the experiment, as in the primary analysis
          main16  without Swin-B P6 and the public Swin-B with RoPE-Mixed, whose Full rays had
                  not met the convergence criterion of the earlier experiments (draft plan)
          full15  also without the public DeiT-L with learned positions, for the same reason

CRITERIA, evaluated on all18 and on main16
  A  Check with guard. The one-sided 95% upper bounds of the pooled error among kept
     orderings and of its mean over checkpoints are both below 2%, and at least two thirds
     of all comparisons are kept.
  B  One slope against local GGN. The mean over checkpoints of the difference in error is
     below zero with p < 0.05 in the exact two-sided sign-flip test over checkpoints, and
     it is below zero among the public and among our own checkpoints.
  C  Two slopes against one. The same test and the same two groups, m2 minus m1.
  D  Check against margin. The error among kept orderings (without guard) minus the error
     among equally many comparisons with the largest |m1|: 95% interval below zero.

EXPECTED  Patterns that held on 22 or all of the 23 earlier checkpoints, reported one by one
          as held or not:
  1  one slope beats local GGN on at least 16 of the 18 checkpoints
  2  m2 errs no more often than m1 on at least 16 of the 18
  3  the check keeps more than 70% of the comparisons on at least 16 of the 18
  4  wherever the check keeps at least half of the comparisons, fewer than 2% of the kept
     orderings are wrong

Everything else in the output is descriptive.

RULES     Every comparison enters. A predicted or measured difference of exactly zero counts
          as an error. Run once. Intervals: 10,000 resamples of the 1,024 images, the same
          draws for all checkpoints, seed 20261225; they hold for these checkpoints. Intervals
          marked "two-way" resample checkpoints as well, and "t bound" treats the checkpoints
          as a sample. Both describe what to expect of similar checkpoints, but the 12 of our
          own share their training recipes, so neither is a statement about a population.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

SEED, DRAWS = 20261225, 10000
PUBLIC = ["deit_large_patch16_LS", "rope_axial_ape_deit_large", "rope_axial_deit_large", "rope_mixed_deit_large", "rope_mixed_ape_deit_base", "swin_rope_mixed_base"]
OWN = ["deit_P%d" % i for i in range(1, 7)] + ["swin_P%d" % i for i in range(1, 7)]
OUT16, OUT15 = ["swin_P6", "swin_rope_mixed_base"], ["swin_P6", "swin_rope_mixed_base", "deit_large_patch16_LS"]
MODES = ["raw", "centered"]
r3 = lambda v: [round(float(x), 3) for x in v] if np.ndim(v) else round(float(v), 3)


def main():
    rehearsal = "--rehearsal" in sys.argv
    source, output = [x for x in sys.argv[1:] if x != "--rehearsal"]
    d = pd.read_csv(source, float_precision="round_trip")
    models = PUBLIC + OWN if not rehearsal else sorted(d.model.unique())
    public = PUBLIC if not rehearsal else models[:5]
    K, N = len(models), d["index"].nunique()
    assert set(d.model) == set(models) and len(d) == K * N * 2 and not d.duplicated(["model", "index", "metric"]).any(), "the run is not complete"
    assert rehearsal or (K == 18 and N == 1024)
    d = d.assign(k=pd.Categorical(d.model, models).codes, g=pd.Categorical(d.metric, MODES).codes).sort_values(["k", "index", "g"], kind="stable")
    X = {c: d[c].to_numpy(float).reshape(K, N, 2) for c in ("D", "L0", "L25", "L50", "L75", "G0", "G50", "CE50")}
    assert all(np.isfinite(v).all() for v in X.values())
    rng = np.random.default_rng(SEED)
    W = np.concatenate([rng.multinomial(N, np.full(N, 1 / N), size=500) for _ in range(DRAWS // 500)]).astype(float)          # images
    truth, one = np.sign(X["D"]), np.ones((K, N, 2))
    wrong = lambda p: ((np.sign(p) != truth) | (truth == 0)).astype(float)
    m1, m2 = X["L50"], (X["L25"] + X["L75"]) / 2
    c, local = 4 / 3 * (m2 - m1), X["L0"] + X["G0"] / 2
    e1, e2, el = wrong(m1), wrong(m2), wrong(local)
    check = (np.abs(c) < np.abs(m1)).astype(float)

    img = lambda a: a.sum(axis=(0, 2))          # sums per image
    draw = lambda a, b: 100 * (W @ img(a)) / (W @ img(b))
    two = lambda x, z: r3([x, *np.percentile(z, [2.5, 97.5])])
    rate = lambda a, b: two(100 * a.sum() / b.sum(), draw(a, b))
    gap = lambda a, na, b, nb: two(100 * (a.sum() / na.sum() - b.sum() / nb.sum()), draw(a, na) - draw(b, nb))
    upper = lambda a, b: r3(np.percentile(draw(a, b), 95))
    share = lambda a, b: 100 * a.sum(axis=(1, 2)) / np.maximum(b.sum(axis=(1, 2)), 1)          # one value per checkpoint

    def largest(score, k, mask):
        t = np.zeros(K * N * 2)
        idx = np.flatnonzero(mask.ravel())
        t[idx[np.argsort(-score.ravel()[idx], kind="stable")[: int(k)]]] = 1
        return t.reshape(K, N, 2)

    def flips(v):          # exact two-sided sign-flip test of the mean
        s = 1 - 2 * ((np.arange(2 ** len(v))[:, None] >> np.arange(len(v))) & 1)
        return float((np.abs(s @ v) >= np.abs(v.sum()) - 1e-9).mean())

    def sign_test(v):
        a, b = int((v < 0).sum()), int((v > 0).sum())
        return {"better": a, "worse": b, "equal": len(v) - a - b, "p": float(stats.binomtest(a, a + b).pvalue) if a + b else 1.0}

    def two_way(a, b, use):          # checkpoints and images resampled together
        A, B, gen, out = a.sum(axis=2)[use], b.sum(axis=2)[use], np.random.default_rng(SEED + 1), []
        for s in range(0, DRAWS, 500):
            u = gen.multinomial(len(use), np.full(len(use), 1 / len(use)), size=500).astype(float)
            w = W[s: s + 500]
            out.append(100 * ((u @ A) * w).sum(axis=1) / np.maximum(((u @ B) * w).sum(axis=1), 1))
        return np.concatenate(out)

    def panel(use):
        use = np.asarray(use)
        on = np.zeros((K, N, 2))
        on[use] = 1
        k = check * on
        cover = share(check, one)
        good = [j for j in use if cover[j] >= 50]
        ok = np.zeros((K, N, 2))
        ok[good] = 1
        kg = check * ok
        risk = share(e1 * check, check)
        mean = np.mean([100 * (W @ (e1 * check)[j].sum(axis=1)) / np.maximum(W @ check[j].sum(axis=1), 1) for j in good], axis=0)
        t = largest(np.abs(m1), k.sum(), on)
        curve = largest(-np.abs(X["L75"] - X["L25"]) / np.maximum(np.abs(m2), 1e-300), k.sum(), on)
        v1, v2 = share(e1 - el, one), share(e2 - e1, one)
        pub, own = [j for j in use if models[j] in public], [j for j in use if models[j] not in public]
        same = lambda v: bool(v[pub].mean() < 0 and v[own].mean() < 0)
        g = {"rejected_checkpoints": [models[j] for j in use if j not in good], "kept": rate(kg, on), "error_among_kept": rate(e1 * kg, kg), "upper_bound_pooled": upper(e1 * kg, kg),
             "mean_over_checkpoints": r3(risk[good].mean()), "upper_bound_mean": r3(np.percentile(mean, 95)), "t_bound_mean": r3(risk[good].mean() + stats.t.ppf(.95, len(good) - 1) * risk[good].std(ddof=1) / np.sqrt(len(good)))}
        cm = gap(e1 * k, k, e1 * t, t)
        res = {"checkpoints": len(use), "comparisons": int(on.sum()), "zero_outcomes": int((on * (truth == 0)).sum()),
               "CRITERIA": {"A_check_with_guard": bool(g["upper_bound_pooled"] < 2 and g["upper_bound_mean"] < 2 and g["kept"][0] >= 200 / 3), "B_one_slope": bool(v1[use].mean() < 0 and flips(v1[use]) < .05 and same(v1)),
                            "C_two_slopes": bool(v2[use].mean() < 0 and flips(v2[use]) < .05 and same(v2)), "D_check_against_margin": bool(cm[2] < 0)},
               "with_guard": g,
               "check": {"kept": rate(k, on), "error_among_kept": rate(e1 * k, k), "upper_bound": upper(e1 * k, k), "mean_over_checkpoints": r3(risk[use].mean()), "check_minus_margin": cm, "errors_flagged": r3(100 * (1 - (e1 * k).sum() / (e1 * on).sum()))},
               "one_slope_minus_local_GGN": {"pooled": rate((e1 - el) * on, on), "mean_public": r3(v1[pub].mean()), "mean_own": r3(v1[own].mean()), "p_sign_flip": flips(v1[use]), **sign_test(v1[use]), "two-way": r3(np.percentile(two_way(e1 - el, one, use), [2.5, 97.5]))},
               "two_slopes_minus_one": {"pooled": rate((e2 - e1) * on, on), "mean_public": r3(v2[pub].mean()), "mean_own": r3(v2[own].mean()), "p_sign_flip": flips(v2[use]), **sign_test(v2[use]), "two-way": r3(np.percentile(two_way(e2 - e1, one, use), [2.5, 97.5]))},
               "two-way": {"kept": r3(np.percentile(two_way(check, one, use), [2.5, 97.5])), "error_among_kept": r3(np.percentile(two_way(e1 * check, check, use), [2.5, 97.5])), "upper_bound_error_among_kept": r3(np.percentile(two_way(e1 * check, check, use), 95))},
               "counts": {"local_GGN": int((el * on).sum()), "one_slope": int((e1 * on).sum()), "two_slopes": int((e2 * on).sum()), "kept": int(k.sum()), "wrong_among_kept": int((e1 * k).sum()), "wrong_among_largest_margins": int((e1 * t).sum()),
                          "wrong_among_flattest_slopes": int((e1 * curve).sum()), "repaired": int((el * (1 - e1) * on).sum()), "introduced": int((e1 * (1 - el) * on).sum())}}
        rules = {"always Full": one, "clean slope": X["L0"], "local GGN": local, "loss at 1/2": X["CE50"], "one slope": m1, "two slopes": m2, "m1 + c": m1 + c}
        res["errors"] = {q: rate(wrong(p) * on, on) for q, p in rules.items()}
        q = (np.abs(m1 - m2) < np.abs(m2)) * on
        res["m2_kept_if_|m1-m2|<|m2|"] = {"kept": rate(q, on), "error": rate(e2 * q, q)}
        a = (np.sign(local) == np.sign(m1)) * on
        n80 = int(np.ceil(.8 * on.sum()))
        res["local_GGN_kept_if_the_slope_agrees"] = {"kept": rate(a, on), "error": rate(el * a, a), "wrong_at_80_percent_by_-l(1/2)/P0": int((el * largest(m1 / np.where(local == 0, np.nan, local), n80, on)).sum()), "wrong_at_80_percent_by_|P0|": int((el * largest(np.abs(local), n80, on)).sum()), "kept_at_80_percent": n80}
        res["by_calibration"] = {}
        for i, name in enumerate(MODES):
            z = np.zeros((K, N, 2))
            z[..., i] = on[..., i]
            res["by_calibration"][name] = {"local_GGN": rate(el * z, z), "one_slope": rate(e1 * z, z), "two_slopes": rate(e2 * z, z), "kept": rate(k * z, z), "error_among_kept": rate(e1 * k * z, k * z), "upper_bound": upper(e1 * k * z, k * z)}
        return res

    everything = list(range(K))
    res = {"all18" if not rehearsal else "all": panel(everything)}
    if not rehearsal:
        res["main16"] = panel([j for j in everything if models[j] not in OUT16])
        res["full15"] = panel([j for j in everything if models[j] not in OUT15])
        for name, group in (("public", PUBLIC), ("own DeiT-B", OWN[:6]), ("own Swin-B", OWN[6:])):
            x = [models.index(m) for m in group]
            on = np.zeros((K, N, 2))
            on[x] = 1
            k = check * on
            res[name] = {"checkpoints": len(x), "local_GGN": rate(el * on, on), "one_slope": rate(e1 * on, on), "two_slopes": rate(e2 * on, on), "kept": rate(k, on), "error_among_kept": rate(e1 * k, k), "upper_bound": upper(e1 * k, k)}
    cover, risk = share(check, one), share(e1 * check, check)
    s = {"local_GGN": share(el, one), "one_slope": share(e1, one), "two_slopes": share(e2, one), "better_constant": np.minimum(share(wrong(one), one), share(wrong(-one), one)), "kept": cover, "error_among_kept": risk}
    counts = {"local_GGN": el, "one_slope": e1, "two_slopes": e2, "kept": check, "wrong_kept": e1 * check}
    res["by_checkpoint"] = {m: {**{q: round(float(v[j]), 2) for q, v in s.items()}, "counts": {q: int(v[j].sum()) for q, v in counts.items()}} for j, m in enumerate(models)}
    need = 16 if not rehearsal else K - 2
    res["EXPECTED"] = {"1 one slope beats local GGN on at least %d checkpoints" % need: [int((s["one_slope"] < s["local_GGN"]).sum()), bool((s["one_slope"] < s["local_GGN"]).sum() >= need)],
                       "2 m2 errs no more often than m1 on at least %d" % need: [int((s["two_slopes"] <= s["one_slope"]).sum()), bool((s["two_slopes"] <= s["one_slope"]).sum() >= need)],
                       "3 the check keeps more than 70%% on at least %d" % need: [int((cover > 70).sum()), bool((cover > 70).sum() >= need)],
                       "4 fewer than 2% of the kept are wrong wherever half or more is kept": [round(float(risk[cover >= 50].max()), 2), bool((risk[cover >= 50] < 2).all())]}
    with open(output, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
