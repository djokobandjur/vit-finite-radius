#!/usr/bin/env python3
"""Locked analysis of E7: which blocks carry the loss change of a weight perturbation, and how well one gradient tells.

Usage     python e7_analysis.py check FOLDER            format, controls and reference; shows no outcome
          python e7_analysis.py test  FOLDER OUT.json   the test: 12 models, two groups of weights, 512 images of E7
          The option --rehearsal accepts any models and images. Its output is not the test.
          FOLDER holds one file MODEL_GROUP.npz for each model and group, and E7_zraci.csv (the table of the rays).

STATUS    Fixed together with PLAN_E7.md before the first image of E7 is measured. "test" is run once.

NOTATION  v is a calibrated ray of E6 at its full size, v_i its part in block i, t the position on the ray.
          f_i(t) = <v_i, grad_i CE(theta + t v)>, so that the f_i add up to the slope of the loss.
          c_i    = integral of f_i over [0, 1], the contribution of block i. The c_i add up to CE(theta + v) - CE(theta).
          Rules  start    f_i(0)                               gradient at the clean model
                 GGN      f_i(0) + <v_i, (G v)_i> / 2          local GGN (G at the clean model)
                 Hessian  f_i(0) + f_i'(0) / 2                 local Hessian, f_i'(0) by central difference
                 IG5      mean of f_i(k/5), k = 1..5           integrated gradients with five steps
                 m1       f_i(1/2)                             one gradient at mid-ray
                 m2       [f_i(1/4) + f_i(3/4)] / 2            two gradients
          Error of a rule for one image and ray: 100 * sum_i |estimate_i - c_i| / sum_i |c_i|, in percent.

REFERENCE Composite Simpson rule on 16 intervals. A case is resolved if the sum over blocks of the change from 8 to 16
          intervals is at most 1% of sum_i |c_i| and the c_i add up to the measured loss change within
          1e-9 + 1e-3 * sum_i |c_i|. Other cases are measured on 64 intervals and judged in the same way (32 to 64).
          Cases that stay unresolved are counted and left out.

PRIMARY   One test per group of weights. For each model the median error of m1 and that of GGN over images,
          calibrations and rays. Exact two-sided sign-flip test of the mean over models of log(median m1 / median GGN),
          Holm's correction over the two groups. Supported: corrected p < 0.05, mean below zero, and mean below zero in
          each calibration.

SECONDARY for each group, read as confirmed only if its primary test is supported
  1  m1 against the local Hessian, the same test, p < 0.05 and below zero in each calibration
  2  m1 against integrated gradients with five steps, the same test
  3  m2 against m1, the same test
  4  Largest block. The share of cases in which a rule names the block with the largest c_i: m1 minus GGN, sign-flip
     test over models, p < 0.05, above zero in each calibration
  5  Two changes within one block. Rule and check of the paper, unchanged, order Full and S1 by the contribution of
     each block. (a) m1 errs less often than local GGN, sign-flip test over models. (b) The check |c| < |m1| with
     c = 4 (m2 - m1) / 3 keeps at least two thirds of the comparisons, and the one-sided 95% upper bound of the error
     among them is below 2%.

Everything else in the output is descriptive. Intervals: 10,000 resamples of the images, the same draws for all models,
seed 20261228.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED, DRAWS, IMAGES, LIMIT, SHARE = 20261228, 10000, 512, 2.0, 200 / 3
MODELS = ("augreg_vit_small", "deit_base", "swin_tiny", "swinv2_tiny", "beit_base", "beitv2_base", "relpos_small", "medium_reg1", "moco_v3_base", "dinov2_small_reg4",
          "rope_mixed_deit_base", "own_deit_P1")
GROUPS, CALIBRATIONS, RAYS, BLOCKS = ("qkv", "mlp"), ("layer", "output"), ("S1", "Full"), 12
STEP = 1 / 1024
POSITIONS = [k / 16 for k in range(17)] + [0.2, 0.4, 0.6, 0.8, -STEP, STEP]          # order of the 23 positions in f and ce
FINE = [k / 64 for k in range(65) if k % 4]                                          # order of the 48 positions in fine_f
RULES = ("start", "GGN", "Hessian", "IG5", "m1", "m2")
HARD = ("beit_base", "swinv2_tiny")


# ------------------------------------------------------------------------------------------------ reading
def simpson(f, axis):
    """Composite Simpson rule on [0, 1] for equally spaced values."""
    n = f.shape[axis] - 1
    w = np.ones(n + 1)
    w[1:-1:2], w[2:-1:2] = 4, 2
    return np.tensordot(w / (3 * n), f, (0, axis))


def read_one(path, rays, rehearsal):
    z = np.load(path, allow_pickle=False)
    model, group = str(z["model"]), str(z["group"])
    assert path.stem == model + "_" + group, "%s holds %s, %s" % (path.name, model, group)
    ids, f, ce, ggn, jvp, started = [str(i) for i in z["image_id"]], z["f"], z["ce"], z["ggn"], z["jvp"], str(z["started_utc"])
    N = len(ids)
    for name, a, shape in (("f", f, (N, 2, 2, 23, BLOCKS)), ("ce", ce, (N, 2, 2, 23)), ("ggn", ggn, (N, 2, 2, BLOCKS)), ("jvp", jvp, (N, 2, 2, 4))):
        assert a.shape == shape and a.dtype == np.float64, "%s: %s has shape %s and type %s" % (path.name, name, a.shape, a.dtype)
        assert name == "jvp" or np.isfinite(a).all(), "%s: a value of %s is missing or not finite" % (path.name, name)
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", started), "%s: started_utc has to look like 2027-01-05T09:30:00Z" % path.name
    assert len(set(ids)) == N and len(z["blocks"]) == BLOCKS and np.ptp(ce[..., 0], axis=(1, 2)).max() <= 1e-9, "%s: images, blocks or clean losses" % path.name
    if not rehearsal:
        r = rays.loc[(model, group)]
        assert [str(z[k]) for k in ("weights_sha256", "S1_sha256", "Full_sha256")] == [r.weights_sha256, r.S1_sha256, r.Full_sha256], "%s: digests of weights or vectors" % path.name
        want = np.array([[r["alpha_%s_%s" % (s, c)] for s in RAYS] for c in CALIBRATIONS])
        assert np.allclose(z["alpha"], want, rtol=1e-9, atol=0), "%s: these are not the calibrated rays of E6" % path.name
    # controls: the parts add up to the slope and to the GGN curvature that the forward-mode code of E6 gives
    done = np.isfinite(jvp).all(axis=-1)
    total = np.stack([f[..., 0, :].sum(-1), f[..., 8, :].sum(-1), f[..., 16, :].sum(-1), ggn.sum(-1)], axis=-1)
    good = (np.abs(total - jvp) <= 1e-9 + 1e-6 * np.abs(jvp)).all(axis=-1) | ~done
    assert rehearsal or done[::32].all(), "%s: every 32nd image needs its controls in jvp" % path.name
    # reference
    c16, c8 = simpson(f[..., :17, :], 3), simpson(f[..., :17:2, :], 3)
    change = ce[..., 16] - ce[..., 0]
    size = np.abs(c16).sum(-1)
    judge = lambda fine, coarse, d: (np.abs(fine - coarse).sum(-1) <= 0.01 * np.abs(fine).sum(-1)) & (np.abs(fine.sum(-1) - d) <= 1e-9 + 1e-3 * np.abs(fine).sum(-1))
    ok, c = judge(c16, c8, change), c16.copy()
    asked = ~ok
    seen = np.zeros_like(ok)
    for (i, j, s), g in zip(z["fine_case"].reshape(-1, 3).astype(int), z["fine_f"].reshape(-1, 48, BLOCKS)):
        full = np.empty((65, BLOCKS))
        full[::4], full[[k for k in range(65) if k % 4]] = f[i, j, s, :17], g
        a, b = simpson(full, 0), simpson(full[::2], 0)
        seen[i, j, s], ok[i, j, s], c[i, j, s] = True, judge(a, b, change[i, j, s]), a
    slope = (f[..., 22, :] - f[..., 21, :]) / (2 * STEP)
    at = lambda t: f[..., POSITIONS.index(t), :]
    est = {"start": at(0.0), "GGN": at(0.0) + ggn / 2, "Hessian": at(0.0) + slope / 2, "IG5": (at(0.2) + at(0.4) + at(0.6) + at(0.8) + at(1.0)) / 5, "m1": at(0.5), "m2": (at(0.25) + at(0.75)) / 2}
    return dict(model=model, group=group, ids=ids, started=started, c=c, est=est, ok=ok, asked=asked, seen=seen, change=change, controls=int(done.sum()), failed=int((~good).sum()), blocks=[str(b) for b in z["blocks"]])


def read(folder, rehearsal):
    folder = Path(folder)
    rays = pd.read_csv(folder / "E7_zraci.csv", float_precision="round_trip").set_index(["model", "group"]) if not rehearsal else None
    data = [read_one(p, rays, rehearsal) for p in sorted(folder.glob("*.npz"))]
    assert data and all(d["ids"] == data[0]["ids"] for d in data), "no files, or different images or another order of the images"
    if not rehearsal:
        assert len(data[0]["ids"]) == IMAGES, "%d images instead of %d" % (len(data[0]["ids"]), IMAGES)
        used = {x.strip() for x in open(folder / "E7_ranije_koriscene.txt")}
        assert len(used) == 14096 and not used & set(data[0]["ids"]), "an image of E7 was used before"
        missing = sorted({(m, g) for m in MODELS for g in GROUPS} - {(d["model"], d["group"]) for d in data})
        assert not missing and len(data) == 24, "missing: %s" % missing
    return data


def check(data, folder):
    todo = []
    for d in data:
        open_, left = d["asked"] & ~d["seen"], d["seen"] & ~d["ok"]
        print("%-22s %-4s images %d, controls %d, failed %d; to be measured on 64 intervals %d, unresolved on 64 intervals %d" % (d["model"], d["group"], len(d["ids"]), d["controls"], d["failed"], open_.sum(), left.sum()))
        assert d["failed"] <= 0.1 * max(d["controls"], 1), "more than 10%% of the controls of %s, %s failed: measure this file again" % (d["model"], d["group"])
        todo += [[d["model"], d["group"], int(i), int(j), int(s)] for i, j, s in np.argwhere(open_)]
    with open(Path(folder) / "refine.json", "w") as h:
        json.dump({"columns": ["model", "group", "image index", "calibration (0 layer, 1 output)", "ray (0 S1, 1 Full)"], "positions": FINE, "cases": todo}, h)
    print("First image of this folder measured at", min(d["started"] for d in data))
    print("The format and the design are in order." if not todo else "%d cases are still to be measured at the 48 positions listed in refine.json." % len(todo))
    return not todo


# ------------------------------------------------------------------------------------------------ statistics
def flips(v):
    """Exact two-sided sign-flip test of the mean over models."""
    s = 1 - 2 * ((np.arange(2 ** len(v))[:, None] >> np.arange(len(v))) & 1)
    return float((np.abs(s @ v) >= np.abs(v.sum()) - 1e-12).mean())


def weighted_median(x, image, W):
    """Median of x for every resample; image[k] is the image of value k, W the counts of the images."""
    order = np.argsort(x, kind="stable")
    x, image, out = x[order], image[order], np.empty(len(W))
    for a in range(0, len(W), 200):
        cum = np.cumsum(W[a:a + 200][:, image], axis=1)
        out[a:a + 200] = x[(cum >= cum[:, -1:] / 2).argmax(axis=1)]
    return out


def analyse(D, W, use=None):
    """All quantities for one group; D is the list of its files in the order of the models."""
    D = D if use is None else [D[k] for k in use]
    names, K, N = [d["model"] for d in D], len(D), len(D[0]["ids"])
    c, ok = np.stack([d["c"] for d in D]), np.stack([d["ok"] for d in D])                      # [model, image, calibration, ray(, block)]
    est = {r: np.stack([d["est"][r] for d in D]) for r in RULES}
    size = np.abs(c).sum(-1)
    err = {r: 100 * np.abs(est[r] - c).sum(-1) / size for r in RULES}
    image = np.broadcast_to(np.arange(N)[None, :, None, None], ok.shape)
    pct = lambda z: list(map(float, np.percentile(z, [2.5, 97.5])))
    med = lambda e, k, sel=slice(None): np.median(e[k][:, sel][ok[k][:, sel]])
    res = {"models": names, "cases": int(ok.size), "unresolved": int((~ok).sum()), "unresolved_by_model": {n: int((~o).sum()) for n, o in zip(names, ok)}}
    res["median_error"] = {r: [float(np.median(e[ok])), *pct(weighted_median(e[ok], image[ok], W))] for r, e in err.items()}
    share = lambda a, b: [float(100 * a.sum() / b.sum()), *pct(100 * (W @ a.sum(axis=tuple(k for k in range(a.ndim) if k != 1))) / (W @ b.sum(axis=tuple(k for k in range(b.ndim) if k != 1))))]
    res["error_in_total"] = {r: share(np.abs(est[r] - c).sum(-1) * ok, size * ok) for r in RULES}
    res["by_model"] = {n: {r: float(med(err[r], k)) for r in RULES} for k, n in enumerate(names)}

    def ratio(a, b):
        by = np.array([[np.log(med(err[a], k, j) / med(err[b], k, j)) for k in range(K)] for j in ([0, 1], [0], [1])])
        v = by[0]
        out = {"ratio_of_medians": float(np.exp(v.mean())), "p": flips(v), "better_on": int((v < 0).sum()), "by_calibration": {n: float(np.exp(by[1 + j].mean())) for j, n in enumerate(CALIBRATIONS)}, "same_direction": bool((by[1:].mean(axis=1) < 0).all())}
        if K > 2:
            out["largest_p_without_one_model"] = max((flips(np.delete(v, i)), names[i]) for i in range(K))
        out["held"] = bool(out["p"] < 0.05 and v.mean() < 0 and out["same_direction"])
        return out

    res["primary"] = ratio("m1", "GGN")
    res["m1_against_Hessian"], res["m1_against_IG5"], res["m2_against_m1"], res["m1_against_start"], res["m2_against_IG5"] = ratio("m1", "Hessian"), ratio("m1", "IG5"), ratio("m2", "m1"), ratio("m1", "start"), ratio("m2", "IG5")

    def points(a, b, on):          # difference of two shares in percentage points, one value per model; positive where a is larger
        ax = tuple(range(1, a.ndim))
        part = lambda j: 100 * (a - b)[:, :, j].sum(axis=ax) / on[:, :, j].sum(axis=ax)
        v, by = part([0, 1]), [part([0]), part([1])]
        return {"mean_over_models": float(v.mean()), "p": flips(v), "by_calibration": {n: float(x.mean()) for n, x in zip(CALIBRATIONS, by)}, "positive_on": int((v > 0).sum()), "negative_on": int((v < 0).sum())}

    best = c.argmax(-1)
    hit = {r: ((est[r].argmax(-1) == best) & ok).astype(float) for r in RULES}
    res["largest_block_named"] = {r: share(h, ok.astype(float)) for r, h in hit.items()}
    top = points(hit["m1"], hit["GGN"], ok.astype(float))
    top["held"] = bool(top["p"] < 0.05 and top["mean_over_models"] > 0 and all(x > 0 for x in top["by_calibration"].values()))
    res["largest_block_m1_minus_GGN"] = top
    # pairs of blocks within one ray, descriptive
    a, b = np.triu_indices(BLOCKS, 1)
    truth = np.sign(c[..., a] - c[..., b])
    on2 = np.repeat(ok[..., None], len(a), axis=-1).astype(float)
    res["pairs_of_blocks_misordered"] = {r: share((np.sign(est[r][..., a] - est[r][..., b]) != truth) * on2, on2) for r in RULES}
    # Full against S1 within one block
    both = ok.all(axis=3)
    on = np.repeat(both[..., None], BLOCKS, axis=-1).astype(float)
    d = c[..., 1, :] - c[..., 0, :]
    L = {r: est[r][..., 1, :] - est[r][..., 0, :] for r in RULES}
    wrong = {r: ((np.sign(x) != np.sign(d)) | (d == 0)) * on for r, x in L.items()}
    cc = 4 * (L["m2"] - L["m1"]) / 3
    keep = (np.abs(cc) < np.abs(L["m1"])) * on
    rate = share(wrong["m1"] * keep, keep)
    draws = 100 * (W @ (wrong["m1"] * keep).sum(axis=(0, 2, 3))) / (W @ keep.sum(axis=(0, 2, 3)))
    order = points(wrong["m1"], wrong["GGN"], on)
    order["held"] = bool(order["p"] < 0.05 and order["mean_over_models"] < 0 and all(x < 0 for x in order["by_calibration"].values()))
    kept = share(keep, on)
    res["two_changes_in_a_block"] = {"comparisons": int(on.sum()), "errors": {r: share(x, on) for r, x in wrong.items()}, "m1_minus_GGN": order, "kept": kept, "error_among_kept": rate, "upper_bound": float(np.percentile(draws, 95)),
                                     "wrong_among_kept": int((wrong["m1"] * keep).sum()), "number_kept": int(keep.sum()), "check_held": bool(kept[0] >= SHARE and np.percentile(draws, 95) < LIMIT)}
    # does the estimated error of m1 tell where the attribution is poor? descriptive
    own = 100 * np.abs(4 * (est["m2"] - est["m1"]) / 3).sum(-1) / np.abs(est["m1"]).sum(-1)
    small = ok & (own < 10)
    res["own_error_estimate_below_10"] = {"share_of_cases": share(small.astype(float), ok.astype(float)), "error_of_m1_above_10_among_them": share((small & (err["m1"] > 10)).astype(float), small.astype(float)) if small.any() else None,
                                          "error_of_m1_above_10_in_all": share((ok & (err["m1"] > 10)).astype(float), ok.astype(float))}
    res["SECONDARY"] = {"1_m1_beats_Hessian": res["m1_against_Hessian"]["held"], "2_m1_beats_IG5": res["m1_against_IG5"]["held"], "3_m2_beats_m1": res["m2_against_m1"]["held"], "4_largest_block": top["held"], "5a_order_in_a_block": order["held"], "5b_check_in_a_block": res["two_changes_in_a_block"]["check_held"]}
    return res


def test(data, rehearsal):
    N = len(data[0]["ids"])
    rng = np.random.default_rng(SEED)
    W = np.concatenate([rng.multinomial(N, np.full(N, 1 / N), size=500) for _ in range(DRAWS // 500)]).astype(float)
    known = list(MODELS) + sorted({d["model"] for d in data} - set(MODELS))
    res = {}
    for g in GROUPS:
        D = sorted((d for d in data if d["group"] == g), key=lambda d: known.index(d["model"]))
        if not D:
            continue
        res[g] = {"main": analyse(D, W), "controls": sum(d["controls"] for d in D), "failed_controls": sum(d["failed"] for d in D)}
        rest = [k for k, d in enumerate(D) if d["model"] not in HARD]
        if 2 < len(rest) < len(D):
            res[g]["without_BEiT-B_and_Swin_V2-T"] = analyse(D, W, rest)
        fine = [k for k, d in enumerate(D) if (~d["ok"]).mean() <= 0.05]
        if 2 < len(fine) < len(D):
            res[g]["without_models_with_more_than_5_percent_unresolved"] = analyse(D, W, fine)
    order, running = sorted(res, key=lambda g: res[g]["main"]["primary"]["p"]), 0.0
    for i, g in enumerate(order):          # Holm
        p = res[g]["main"]["primary"]
        running = max(running, min(1.0, (len(order) - i) * p["p"]))
        p["p_holm"], p["SUPPORTED"] = running, bool(running < 0.05 and p["ratio_of_medians"] < 1 and p["same_direction"])
    return res


def summary(res):
    f = lambda v: "%.2f [%.2f, %.2f]" % tuple(v)
    for g, r in res.items():
        a = r["main"]
        p, b = a["primary"], a["two_changes_in_a_block"]
        print("\n%s: %d models, %d cases, unresolved %d, failed controls %d of %d" % (g, len(a["models"]), a["cases"], a["unresolved"], r["failed_controls"], r["controls"]))
        for k in RULES:
            print("  %-8s median error %s %%, largest block named %s %%, pairs of blocks misordered %s %%" % (k, f(a["median_error"][k]), f(a["largest_block_named"][k]), f(a["pairs_of_blocks_misordered"][k])))
        print("  PRIMARY m1 against GGN: ratio of medians %.3f, p = %.5f, Holm %.5f, better on %d of %d -> %s" % (p["ratio_of_medians"], p["p"], p["p_holm"], p["better_on"], len(a["models"]), "SUPPORTED" if p["SUPPORTED"] else "NOT SUPPORTED"))
        for k in ("m1_against_Hessian", "m1_against_IG5", "m2_against_m1"):
            print("  %-20s ratio %.3f, p = %.5f, better on %d" % (k, a[k]["ratio_of_medians"], a[k]["p"], a[k]["better_on"]))
        print("  Full against S1 in a block: GGN %s, m1 %s; kept %s, wrong among kept %s, bound %.2f" % (f(b["errors"]["GGN"]), f(b["errors"]["m1"]), f(b["kept"]), f(b["error_among_kept"]), b["upper_bound"]))
        print("  secondary:", a["SECONDARY"])


def main():
    rehearsal = "--rehearsal" in sys.argv
    command, folder, *output = [x for x in sys.argv[1:] if x != "--rehearsal"]
    assert command in ("check", "test")
    data = read(folder, rehearsal)
    done = check(data, folder)
    if command == "test":
        assert done, "first measure the cases in refine.json"
        res = test(data, rehearsal)
        with open(output[0], "w") as h:
            json.dump(res, h, indent=1, allow_nan=False)
        summary(res)


if __name__ == "__main__":
    main()
