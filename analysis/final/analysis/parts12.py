"""Fifth and sixth locked test: shares of the parts of a change, 12 checkpoints and the images of E7 (CPU only).

Run from the folder that holds this file:  python parts12.py     (about six minutes)
Input : ../data/E7_parts_cases.csv.gz, one row per image, checkpoint, group of weights, calibration and ray: summed absolute errors
        of the 12 shares under each rule, sum of the absolute shares, block with the largest share under each rule,
        ../data/E7_parts_pairs.csv.gz, Full against S1 within each block, counted by image,
        ../data/E7_timing.csv, time and memory of each rule,
        ../data/E8_edits_cases.csv.gz and ../data/E8_edits.csv, the two edits: shares and estimates of all 12 blocks
Output: parts12_numbers.json and parts12_by_checkpoint.csv next to this file.

The numbers of the two tests are computed again from these tables and compared with the results of the locked programs. Three rules
are added: Simpson's rule as in loss-change allocation (LCA) and m1 + c (m1c), both with three gradients, and the gradient at 1 alone
(end). A fourth one, for the edits only, is the GGN term without the gradient (term). For the edits the program also asks which rule tells best what a restored block gives back. The error of a rule is the sum over the blocks of |estimate - share| relative to the sum of |share|, in percent.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for f in (ROOT / "locked_test/E7", ROOT / "locked_test/E8", HERE):
    sys.path.insert(0, str(f))
import e7_analysis as A7  # noqa: E402
import e8_analysis as A8  # noqa: E402
import result_from_table  # noqa: E402
from weights12 import NAMES, sign_flip  # noqa: E402

GROUPS, CALIBRATIONS = ("qkv", "mlp"), ("layer", "output")
RULES = ("start", "GGN", "Hessian", "m1", "m2", "m4", "k2", "k4", "k8", "k16", "LCA", "m1c", "end")          # LCA: Simpson's rule with the gradients at 0, 1/2 and 1; m1c: m1 + c from the three positions of the check; end: the gradient at 1
LOCKED = {"start": "start", "GGN": "GGN", "Hessian": "Hessian", "k8": "IG5", "m1": "m1", "m2": "m2"}          # names in e7_result_*.json; k8 stands where the plan had k/5
MODELS = A8.MODELS
close = lambda a, b, tol=2e-4: np.allclose(np.ravel(a), np.ravel(b), rtol=tol, atol=1e-6)


def draws(seed, n):
    """The resamples of the locked programs: counts of the images."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.multinomial(n, np.full(n, 1 / n), size=500) for _ in range(A7.DRAWS // 500)]).astype(float)


def ratio(by, a, b):
    v = np.log([by[m][a] / by[m][b] for m in MODELS])
    return {"ratio_of_medians": float(np.exp(v.mean())), "p": sign_flip(v), "better_on": int((v < 0).sum())}


def rays(x, pairs, n, W):
    """Fifth test, one group of weights, first n images."""
    x, pairs = x[x.image < n], pairs[pairs.image < n]
    ok = x.resolved == 1
    e = {r: 100 * x["error_" + r] / x["size"] for r in RULES}
    pct = lambda v: list(map(float, np.percentile(v, [2.5, 97.5])))
    per = lambda v, i: np.bincount(i, weights=v, minlength=n)          # sum by image
    share = lambda a, i, b, j: [float(100 * a.sum() / b.sum()), *pct(100 * (W @ per(a, i)) / (W @ per(b, j)))]
    im = x.image.to_numpy()
    out = {"cases": len(x), "unresolved": int((~ok).sum()), "unresolved_by_checkpoint": {NAMES[m]: int(v) for m, v in (~ok).groupby(x.model).sum().items() if v}}
    out["median_error"] = {r: [float(v[ok].median()), *pct(A7.weighted_median(v[ok].to_numpy(), im[ok], W))] for r, v in e.items()}
    by = {m: {r: float(e[r][ok & (x.model == m)].median()) for r in RULES} for m in MODELS}
    out["by_checkpoint"] = by
    out["tests"] = {a + " against " + b: ratio(by, a, b) for a, b in (("m1", "GGN"), ("m1", "Hessian"), ("m1", "start"), ("m1", "k4"), ("m1", "k8"), ("m1", "k16"), ("m2", "m1"), ("m2", "k4"), ("m4", "k4"), ("m1", "LCA"), ("m2", "LCA"), ("LCA", "GGN"), ("m1", "end"))}
    o = ok.to_numpy(float)
    out["largest_block_named"] = {r: share((x["largest_" + r] == x.largest_share).to_numpy() * o, im, o, im) for r in RULES}
    own, small = 100 * x.halving / x.size_m1, None
    small = (ok & (own < 10)).to_numpy(float)
    bad = (e["m1"] > 10).to_numpy()
    out["own_estimate_below_10"] = {"share_of_cases": share(small, im, o, im), "error_above_10_among_them": share(small * bad, im, small, im), "error_above_10_in_all": share(o * bad, im, o, im)}
    b, i = pairs.blocks.to_numpy(float), pairs.image.to_numpy()
    kept, wrong = pairs.kept.to_numpy(float), pairs.wrong_kept.to_numpy(float)
    out["two_changes_in_a_block"] = {"comparisons": int(b.sum()), "errors": {r: share(pairs["wrong_" + r].to_numpy(float), i, b, i) for r in ("GGN", "Hessian", "m1", "m2")}, "kept": share(kept, i, b, i), "error_among_kept": share(wrong, i, kept, i),
                                     "bound": float(np.percentile(100 * (W @ per(wrong, i)) / (W @ per(kept, i)), 95)), "wrong_among_kept": int(wrong.sum()), "number_kept": int(kept.sum())}
    return out


def same_as_locked(r, locked):
    a = locked["main"]
    assert r["cases"] == a["cases"] and r["unresolved"] == a["unresolved"]
    for k, q in LOCKED.items():
        assert close(r["median_error"][k], a["median_error"][q]) and close(r["largest_block_named"][k], a["largest_block_named"][q]), k
        assert all(close(r["by_checkpoint"][m][k], a["by_model"][m][q]) for m in MODELS), k
    for k, q in (("m1 against GGN", "primary"), ("m1 against Hessian", "m1_against_Hessian"), ("m1 against k8", "m1_against_IG5"), ("m2 against m1", "m2_against_m1")):
        assert close(r["tests"][k]["ratio_of_medians"], a[q]["ratio_of_medians"]) and r["tests"][k]["better_on"] == a[q]["better_on"] and close(r["tests"][k]["p"], a[q]["p"]), k
    p, q = r["two_changes_in_a_block"], a["two_changes_in_a_block"]
    assert all(p[k] == q[k] for k in ("comparisons", "number_kept", "wrong_among_kept")) and close([p["errors"][k] for k in ("GGN", "Hessian", "m1", "m2")], [q["errors"][k] for k in ("GGN", "Hessian", "m1", "m2")]) and close(p["kept"], q["kept"]) and close(p["bound"], q["upper_bound"])
    p, q = r["own_estimate_below_10"], a["own_error_estimate_below_10"]
    assert close(p["share_of_cases"], q["share_of_cases"]) and close(p["error_above_10_among_them"], q["error_of_m1_above_10_among_them"]) and close(p["error_above_10_in_all"], q["error_of_m1_above_10_in_all"])


def plan_of_the_run(x):
    """The first analysis of the fifth test (locked_test/E7/run): mean difference of the relative errors of m1 or m2 and local GGN, with its own resamples."""
    rng, out = np.random.default_rng(331), {}
    locked = json.loads((ROOT / "locked_test/E7/run/main_inference.json").read_text())
    for g in GROUPS:
        d = x[(x.group == g)]
        ok, im = d.resolved.to_numpy(float), d.image.to_numpy()
        for r in ("m1", "m2"):
            v = ((d["error_" + r] - d.error_GGN) / d["size"]).to_numpy() * ok
            a, b = np.bincount(im, weights=v, minlength=1024), np.bincount(im, weights=ok, minlength=1024)
            means = [a[i].sum() / b[i].sum() for i in (rng.integers(1024, size=1024) for _ in range(10000))]
            by = [v[(d.model == m).to_numpy()].sum() / ok[(d.model == m).to_numpy()].sum() for m in MODELS]
            q, k = locked[g + "_" + r], g + ", " + r
            out[k] = {"difference_in_points": [100 * float(v.sum() / ok.sum()), *(100 * float(t) for t in np.quantile(means, [.025, .975]))], "better_on": int((np.array(by) < 0).sum()), "p": .5 ** 12, "p_holm": q["holm_p"]}
            assert close(out[k]["difference_in_points"], [100 * q["mean_paired_error_difference"], *(100 * t for t in q["ci95"])]) and out[k]["better_on"] == q["wins"] == 12 and q["sign_p"] == .5 ** 12 and q["holm_p"] == 4 * .5 ** 12
    return out


def further_rules(data, locked):
    """Not part of the locked programs: four more rules on the edits, with the resamples of the locked analysis. LCA is Simpson's rule at
    0, 1/2 and 1, as loss-change allocation takes it, m1c is m1 + c, end is the gradient at 1, which is 2 k2 - m1, and term is local GGN
    without its gradient, the quadratic model of criteria that take the gradient of a trained network to be zero."""
    W, out = draws(A8.SEED, A8.IMAGES), {}
    assert A7.DRAWS == A8.DRAWS
    for g in GROUPS:
        D = sorted((d for d in data if d["group"] == g), key=lambda d: MODELS.index(d["model"]))
        for j, e in enumerate(A8.EDITS):
            c, ok = np.stack([d["c"][:, j] for d in D]), np.stack([d["ok"][:, j] for d in D])
            s = {r: np.stack([d["est"][r][:, j] for d in D]) for r in ("start", "GGN", "m1", "m2", "k2")}
            s.update(LCA=(s["start"] + 3 * s["m1"] + 2 * s["k2"]) / 6, m1c=(4 * s["m2"] - s["m1"]) / 3, end=2 * s["k2"] - s["m1"], term=s["GGN"] - s["start"])
            err = {r: 100 * np.abs(v - c).sum(-1) / np.abs(c).sum(-1) for r, v in s.items()}
            im = np.broadcast_to(np.arange(A8.IMAGES)[None, :], ok.shape)
            med = {r: [float(np.median(err[r][ok])), *map(float, np.percentile(A8.weighted_median(err[r][ok], im[ok], W), [2.5, 97.5]))] for r in ("m1", "LCA", "m1c", "end", "term")}
            assert close(med.pop("m1"), locked[g + "/" + e]["main"]["median_error"]["m1"], 1e-3)
            by = {m: {r: float(np.median(v[k][ok[k]])) for r, v in err.items()} for k, m in enumerate(MODELS)}
            out[g + "/" + e] = {"median_error": med, "by_checkpoint": {m: {r: by[m][r] for r in ("LCA", "m1c", "end")} for m in MODELS},
                                "tests": {a + " against " + b: ratio(by, a, b) for a, b in (("m1", "LCA"), ("m2", "LCA"), ("LCA", "GGN"), ("m1", "end"), ("GGN", "term"))}}
    return out


def restoring(data, locked, splits=1000):
    """Which rule tells what a block gives back when it alone gets its old weights again? The locked program answers this for its own rules.
    Added here are the gradient at 1 (end), the GGN term without the gradient (term), the tests of the mean of the gradients at 1/2 and 1 (the rule k2), the loss above the best
    choice, the shares of the mean loss without the unresolved images, the agreement of the measured falls between halves of the images,
    and how well a block chosen on one half does on the other."""
    W, out, rng = draws(A8.SEED, A8.IMAGES), {}, np.random.default_rng(A8.SEED)
    centred = lambda v: A8.rankdata(v, axis=-1) - (v.shape[-1] + 1) / 2
    corr = lambda a, b: (centred(a) * centred(b)).sum(-1) / np.sqrt((centred(a) ** 2).sum(-1) * (centred(b) ** 2).sum(-1))
    pct = lambda v: list(map(float, np.percentile(v, [2.5, 97.5])))
    half = np.stack([rng.permutation(A8.IMAGES)[:A8.IMAGES // 2] for _ in range(splits)])
    side = np.zeros((splits, A8.IMAGES))
    np.put_along_axis(side, half, 1, axis=1)
    for g in GROUPS:
        D = sorted((d for d in data if d["group"] == g), key=lambda d: MODELS.index(d["model"]))
        for j, e in enumerate(A8.EDITS):
            c, ok, fall = (np.stack([d[k][:, j] for d in D]) for k in ("c", "ok", "gain"))
            s = {r: np.stack([d["est"][r][:, j] for d in D]) for r in ("start", "GGN", "Hessian", "m1", "m2", "k2", "k5")}
            s["end"], s["term"], s["exact"] = 2 * s["k2"] - s["m1"], s["GGN"] - s["start"], c
            rho, first = {r: corr(v, fall) for r, v in s.items()}, {r: v.argmax(-1) for r, v in s.items()}          # [checkpoint, image]
            old, x = locked[g + "/" + e]["main"], {}
            for r in s:          # the locked numbers for its rules
                if r not in ("end", "term"):
                    assert close(rho[r].mean(), old["restoring_one_block"]["rank_correlation"][r][0]) and close(100 * (first[r] == fall.argmax(-1)).mean(), old["restoring_one_block"]["best_block_named"][r][0], 1e-3), r
            x["rank_correlation"] = {"end": [float(rho["end"].mean()), *pct((W @ rho["end"].sum(0)) / (len(D) * W.sum(1)))]}
            hit = (first["end"] == fall.argmax(-1)).astype(float)
            x["best_block_named"] = {"end": [100 * float(hit.mean()), *pct(100 * (W @ hit.sum(0)) / (len(D) * W.sum(1)))]}
            x["rank_correlation_by_model"] = {m: {r: float(rho[r][k].mean()) for r in ("end", "k2")} for k, m in enumerate(MODELS)}
            x["tests"] = {}
            for a, b in (("end", "GGN"), ("end", "m1"), ("k2", "GGN"), ("k2", "m1"), ("k2", "end"), ("k2", "k5"), ("k2", "exact")):
                v = (rho[a] - rho[b]).mean(1)
                x["tests"][a + " minus " + b] = {"mean_over_models": float(v.mean()), "p": sign_flip(v), "above_zero_on": int((v > 0).sum())}
            best = fall.max(-1)
            x["loss_above_the_best_choice"] = {r: float((best - np.take_along_axis(fall, f[..., None], -1)[..., 0]).mean()) for r, f in first.items()}
            drop, mean = fall.mean(1), {r: v.mean(1) for r, v in s.items()}
            x["one_block_for_the_model"] = {r: {"rank_correlation": float(corr(mean[r], drop).mean()), "best_block_named_on": int((mean[r].argmax(1) == drop.argmax(1)).sum()), "part_of_the_best_drop": float(np.mean([drop[k][mean[r][k].argmax()] / drop[k].max() for k in range(len(D))]))} for r in ("end", "term")}
            off = lambda r, use: float(np.median([100 * np.abs(s[r][k][use[k]].mean(0) - c[k][use[k]].mean(0)).sum() / np.abs(c[k][use[k]].mean(0)).sum() for k in range(len(D))]))
            everyone = np.ones_like(ok)
            assert all(close(off(r, everyone), old["error_of_the_mean"][r], 1e-3) for r in ("GGN", "m1"))
            x["error_of_the_mean"], x["error_of_the_mean, resolved images"] = {r: off(r, everyone) for r in ("end", "term")}, {r: off(r, ok) for r in ("GGN", "m1", "end")}
            a, b = (np.einsum("si,kib->skb", w / w.sum(1, keepdims=True), fall) for w in (side, 1 - side))          # [split, checkpoint, block]
            x["measured_falls_of_two_halves"] = {"rank_correlation": float(corr(a, b).mean()), "same_best_block": 100 * float((a.argmax(-1) == b.argmax(-1)).mean())}
            chosen = {}          # the block that comes first on one half of the images, judged by the measured falls on the other half
            for r in ("GGN", "m1", "end", "k2", "fall"):
                u = [np.einsum("si,kib->skb", w / w.sum(1, keepdims=True), fall if r == "fall" else s[r]).argmax(-1) for w in (side, 1 - side)]
                q = [(100 * (f == t.argmax(-1)), t.max(-1) - np.take_along_axis(t, f[..., None], -1)[..., 0]) for f, t in zip(u, (b, a))]
                chosen[r] = {"best_block_of_the_other_half": float(np.mean([v for v, _ in q])), "loss_above_the_best_choice": float(np.mean([v for _, v in q]))}
            x["block_chosen_on_half_of_the_images"] = chosen
            x["mean_loss_falls_on"] = int((np.stack([d["change"][:, j] for d in D]).mean(1) < 0).sum())
            out[g + "/" + e] = x
    return out


def cost():
    """Time and additional memory of each rule relative to one gradient: median by job, geometric mean over the 24 jobs."""
    t = pd.read_csv(ROOT / "data/E7_timing.csv")
    s, b = (t.groupby(["job", "rule"])[c].agg(f).unstack() for c, f in (("seconds", "median"), ("extra_peak_bytes", "max")))
    assert len(s) == 24
    return {"time": {r: float(np.exp(np.log(s[r] / s.m1).mean())) for r in s}, "memory": {r: float(np.exp(np.log(b[r] / b.m1).mean())) for r in b}}


def main():
    x, pairs = (pd.read_csv(ROOT / "data" / f) for f in ("E7_parts_cases.csv.gz", "E7_parts_pairs.csv.gz"))
    images = json.loads((ROOT / "data/E7_images.json").read_text())
    assert [r["image_id"] for r in images] == list(x[(x.model == "beit_base") & (x.group == "mlp") & (x.calibration == "layer") & (x.ray == "S1")].image_id)
    out = {"rays": {}, "rays, first 512 images": {}, "classes on E7": len({r["label"] for r in images}), "classes on the first 256": len({r["label"] for r in images[:256]})}
    for n, k in ((512, "rays, first 512 images"), (1024, "rays")):
        locked, W = json.loads((ROOT / ("locked_test/E7/e7_result_%d.json" % n)).read_text()), draws(A7.SEED, n)
        for g in GROUPS:
            out[k][g] = rays(x[x.group == g], pairs[pairs.group == g], n, W)
            same_as_locked(out[k][g], locked[g])
            p = locked[g]["main"]
            out[k][g]["locked"] = {"p_holm": p["primary"]["p_holm"], "by_calibration": p["primary"]["by_calibration"], "largest_p_without_one_model": p["primary"]["largest_p_without_one_model"], "largest_block_m1_minus_GGN": p["largest_block_m1_minus_GGN"], "secondary": p["SECONDARY"],
                                   "order_in_a_block": p["two_changes_in_a_block"]["m1_minus_GGN"], "without two": {q: locked[g]["without_BEiT-B_and_Swin_V2-T"]["primary"][q] for q in ("ratio_of_medians", "p", "better_on")}}
    out["plan of the run"], out["cost"] = plan_of_the_run(x), cost()
    # sixth test: the locked analysis on the case table, then the stored result
    data = result_from_table.load(ROOT / "data/E8_edits_cases.csv.gz", ROOT / "data/E8_edits.csv")
    again = json.loads(json.dumps(A8.test(data)))
    locked = json.loads((ROOT / "locked_test/E8/e8_result.json").read_text())
    more, back = further_rules(data, locked), restoring(data, locked)
    out["edits, largest relative difference to the locked result"] = float("%.1g" % result_from_table.differences(again, locked)[0])
    assert out["edits, largest relative difference to the locked result"] < 1e-3
    out["edits"] = {k: {**{q: v for q, v in r["main"].items() if q != "models"}, "controls": r["controls"], "failed_controls": r["failed_controls"],
                        "without two": {q: r["without_BEiT-B_and_Swin_V2-T"]["primary"][q] for q in ("ratio_of_medians", "p", "better_on")},
                        "without unresolved": {q: r["without_models_with_more_than_5_percent_unresolved"][q] for q in ("models", "median_error", "primary", "SECONDARY")} if "without_models_with_more_than_5_percent_unresolved" in r else None,
                        "further rules": more[k], "restoring, further": back[k]} for k, r in locked.items()}
    med = {**{"rays, " + g: {r: out["rays"][g]["median_error"][r][0] for r in ("GGN", "m1", "LCA")} for g in GROUPS}, **{k: {**{r: v["median_error"][r][0] for r in ("GGN", "m1")}, "LCA": v["further rules"]["median_error"]["LCA"][0]} for k, v in out["edits"].items()}}
    out["part of the gain of LCA over GGN that m1 brings"] = {k: 100 * (v["GGN"] - v["m1"]) / (v["GGN"] - v["LCA"]) for k, v in med.items()}
    rows = [{"change": "S1 and Full", "group": g, "checkpoint": NAMES[m], "unresolved": out["rays"][g]["unresolved_by_checkpoint"].get(NAMES[m], 0), **out["rays"][g]["by_checkpoint"][m]} for g in GROUPS for m in NAMES]
    for e in A8.EDITS:
        for g in GROUPS:
            a = out["edits"][g + "/" + e]
            rows += [{"change": e, "group": g, "checkpoint": NAMES[m], "unresolved": a["unresolved_by_model"][m], "relative_size": a["relative_size"][m], "mean_loss_change": a["mean_loss_change"][m], **a["by_model"][m], **a["further rules"]["by_checkpoint"][m], **{"units_" + r: a["by_model_units"][m][r] for r in ("GGN", "m1")},
                      **{"restoring_" + r: a["restoring_one_block"]["rank_correlation_by_model"][m][r] for r in ("GGN", "m1", "exact")}, **{"restoring_" + r: a["restoring, further"]["rank_correlation_by_model"][m][r] for r in ("end", "k2")}} for m in NAMES]
    pd.DataFrame(rows).to_csv(HERE / "parts12_by_checkpoint.csv", index=False, float_format="%.6g")
    (HERE / "parts12_numbers.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
    print("written parts12_numbers.json and parts12_by_checkpoint.csv")
