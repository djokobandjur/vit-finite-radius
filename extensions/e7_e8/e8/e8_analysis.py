#!/usr/bin/env python3
"""Locked analysis of E8: how well few gradients attribute the loss change of two real edits of the weights.

Usage     python e8_analysis.py check FOLDER            format, controls and reference; shows no outcome
          python e8_analysis.py test  FOLDER OUT.json   the test: 12 models, two groups of weights, two edits, 256 images
          The option --rehearsal accepts any models and images. Its output is not the test.
          FOLDER holds one file MODEL_GROUP.npz for each model and group, and E7_zraci.csv (digests of the weights).
          The measurement code imports POSITIONS, DENSE and unit_summary from this file.

STATUS    Fixed together with PLAN_E8.md before the first image is measured on these edits. "test" is run once.

EDITS     q4   each output row of a weight matrix rounded to multiples of its largest absolute value / 7 (4 bits)
          p20  the 20% of the entries of each weight matrix with the smallest absolute value set to zero
          v = new minus old weights, all 12 blocks at once, QKV and MLP matrices separately.

NOTATION  f_i(t) = <v_i, grad_i CE(theta + t v)> for part i, c_i = integral of f_i over [0, 1]. The c_i add up to the
          change of the loss. Parts are blocks, or units: attention heads (QKV) and hidden neurons (MLP).
          Rules  start    f_i(0)                            GGN   f_i(0) + <v_i, (G v)_i> / 2
                 Hessian  f_i(0) + f_i'(0) / 2              m1, m2, m4   mean of f_i at 1, 2, 4 midpoints
                 k2, k4, k5   mean of f_i(k/m), k = 1..m, as in integrated gradients
          Error of a rule for one image and edit: 100 * sum_i |estimate_i - c_i| / sum_i |c_i|, in percent.

REFERENCE Composite Simpson rule on 32 intervals. A case (image and edit) is resolved if the change from 16 to 32
          intervals, summed over the parts, is at most 2% of sum_i |c_i|, over blocks and over units, and the c_i add up
          to the measured loss change within 1e-9 + 0.005 * sum_i |c_i|. Other cases are measured on 128 intervals and
          judged in the same way (64 to 128). Cases that stay unresolved are counted and left out.

PRIMARY   Four tests, group by edit. For each model the median error of m1 and that of GGN over the images. Exact
          two-sided sign-flip test of the mean over models of log(median m1 / median GGN), Holm's correction over the
          four tests. Supported: corrected p < 0.05 and mean below zero.

SECONDARY for each group and edit, read as confirmed only if its primary test is supported; p < 0.05 and mean below zero
  1  m1 against start             2  m1 against the local Hessian
  3  midpoints against the usual steps: (a) m2 against k2, (b) m4 against k4, (c) m2 against k5
  4  units: m1 against GGN
  5  Restoring one block, a direct measurement without any integral. For each image the rank correlation over the 12
     blocks between the estimate and the measured drop of its loss when that block gets its old weights back, averaged
     over all images of a model: m1 minus GGN, mean over models above zero.

Everything else in the output is descriptive. Intervals: 10,000 resamples of the images, the same draws for all models,
seed 20261229.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

SEED, DRAWS, IMAGES = 20261229, 10000, 256
MODELS = ("augreg_vit_small", "deit_base", "swin_tiny", "swinv2_tiny", "beit_base", "beitv2_base", "relpos_small", "medium_reg1", "moco_v3_base", "dinov2_small_reg4",
          "rope_mixed_deit_base", "own_deit_P1")
GROUPS, EDITS, BLOCKS = ("qkv", "mlp"), ("q4", "p20"), 12
STEP = 1 / 1024
OTHERS = [0.2, 0.4, 0.6, 0.8, -STEP, STEP]
POSITIONS = [k / 32 for k in range(33)] + OTHERS          # order of the 39 positions in f and ce
DENSE = [k / 128 for k in range(129)] + OTHERS            # order of the 135 positions in fine_f
RULES = ("start", "GGN", "Hessian", "m1", "m2", "m4", "k2", "k4", "k5")
SUMMARY = ("total", "size", "change") + tuple("error_" + r for r in RULES) + tuple("top_" + r for r in RULES)
HARD = ("beit_base", "swinv2_tiny")


# ------------------------------------------------------------------------------------------------ rules and reference
def simpson(f, axis):
    """Composite Simpson rule on [0, 1] for equally spaced values."""
    n = f.shape[axis] - 1
    w = np.ones(n + 1)
    w[1:-1:2], w[2:-1:2] = 4, 2
    return np.tensordot(w / (3 * n), f, (0, axis))


def rules(f, ggn):
    """Estimates of all rules, the reference, and the reference on half the intervals. f [..., position, part], ggn [..., part]."""
    n = {39: 32, 135: 128}[f.shape[-2]]
    at = lambda t: f[..., int(round(t * n)), :]
    mid = lambda m: sum(at((2 * k + 1) / (2 * m)) for k in range(m)) / m
    end = lambda m: sum(at((k + 1) / m) for k in range(m)) / m
    fifths = sum(f[..., n + 1 + k, :] for k in range(4))
    slope = (f[..., -1, :] - f[..., -2, :]) / (2 * STEP)
    est = {"start": at(0), "GGN": at(0) + ggn / 2, "Hessian": at(0) + slope / 2, "m1": mid(1), "m2": mid(2), "m4": mid(4), "k2": end(2), "k4": end(4), "k5": (fifths + at(1)) / 5}
    axis = f.ndim - 2
    grid = f[..., :n + 1, :]
    return est, simpson(grid, axis), simpson(grid[..., ::2, :], axis)


def unit_summary(f, ggn):
    """The 21 numbers of SUMMARY for one case. f: numpy array [39 or 135, units], positions as in POSITIONS or DENSE; ggn: [units]."""
    est, c, half = rules(np.asarray(f, np.float64), np.asarray(ggn, np.float64))
    k = max(1, int(round(0.05 * c.size)))          # the 5% of the units that raise the loss most
    top = lambda a: set(np.argsort(-a, kind="stable")[:k].tolist())
    best = top(c)
    return np.array([c.sum(), np.abs(c).sum(), np.abs(c - half).sum()] + [np.abs(est[r] - c).sum() for r in RULES] + [100 * len(best & top(est[r])) / k for r in RULES])


# ------------------------------------------------------------------------------------------------ reading
def read_one(path, digests, rehearsal):
    z = np.load(path, allow_pickle=False)
    model, group = str(z["model"]), str(z["group"])
    assert path.stem == model + "_" + group, "%s holds %s, %s" % (path.name, model, group)
    ids, started = [str(i) for i in z["image_id"]], str(z["started_utc"])
    f, ce, ggn, jvp, unit, back = (z[k] for k in ("f", "ce", "ggn", "jvp", "unit", "back"))
    N = len(ids)
    for name, a, shape in (("f", f, (N, 2, 39, BLOCKS)), ("ce", ce, (N, 2, 39)), ("ggn", ggn, (N, 2, BLOCKS)), ("jvp", jvp, (N, 2, 4)), ("unit", unit, (N, 2, len(SUMMARY))), ("back", back, (N, 2, BLOCKS))):
        assert a.shape == shape and a.dtype == np.float64, "%s: %s has shape %s and type %s" % (path.name, name, a.shape, a.dtype)
        assert name == "jvp" or np.isfinite(a).all(), "%s: a value of %s is missing or not finite" % (path.name, name)
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", started), "%s: started_utc has to look like 2027-01-05T09:30:00Z" % path.name
    assert len(set(ids)) == N and len(z["blocks"]) == BLOCKS and np.abs(ce[:, 0, 0] - ce[:, 1, 0]).max() <= 1e-9, "%s: images, blocks or clean losses" % path.name
    if not rehearsal:
        assert str(z["weights_sha256"]) == digests.loc[(model, group)], "%s: digest of the weights" % path.name
    # controls: the parts add up to the slope and to the GGN curvature that the forward-mode code of E6 gives
    done = np.isfinite(jvp).all(axis=-1)
    total = np.stack([f[..., 0, :].sum(-1), f[..., 16, :].sum(-1), f[..., 32, :].sum(-1), ggn.sum(-1)], axis=-1)
    good = (np.abs(total - jvp) <= 1e-9 + 1e-6 * np.abs(jvp)).all(axis=-1) | ~done
    assert rehearsal or done[::32].all(), "%s: every 32nd image needs its controls in jvp" % path.name
    # one case is stored with all units: it has to give the summary of the same case and the values of the blocks
    uf, ug, where = z["unit_f"], z["unit_ggn"], z["unit_block"].astype(int)
    assert uf.shape == (39, len(where)) and ug.shape == where.shape and set(where) == set(range(BLOCKS)), "%s: unit_f, unit_ggn or unit_block" % path.name
    by_block = lambda a: np.stack([a[..., where == b].sum(-1) for b in range(BLOCKS)], axis=-1)
    near = lambda a, b, tol: np.abs(a - b).max() <= 1e-9 + tol * np.abs(b).max()
    assert near(by_block(uf), f[0, 0], 1e-6) and near(by_block(ug), ggn[0, 0], 1e-6), "%s: the units of the first image and q4 do not add up to its blocks" % path.name
    assert near(unit_summary(uf, ug), unit[0, 0], 1e-6), "%s: unit_summary of the stored case differs from unit[0, 0]" % path.name
    # reference
    est, c, half = rules(f, ggn)
    change = ce[..., 32] - ce[..., 0]
    judge = lambda fine, coarse, d, u: ((np.abs(fine - coarse).sum(-1) <= 0.02 * np.abs(fine).sum(-1)) & (u[..., 2] <= 0.02 * u[..., 1])
                                        & (np.abs(fine.sum(-1) - d) <= 1e-9 + 0.005 * np.abs(fine).sum(-1)))
    ok, unit = judge(c, half, change, unit), unit.copy()
    asked, seen = ~ok, np.zeros_like(ok)
    for (i, j), g, u in zip(z["fine_case"].reshape(-1, 2).astype(int), z["fine_f"].reshape(-1, len(DENSE), BLOCKS), z["fine_unit"].reshape(-1, len(SUMMARY))):
        _, a, b = rules(g, ggn[i, j])
        seen[i, j], ok[i, j], c[i, j], unit[i, j] = True, judge(a, b, change[i, j], u), a, u
    assert (np.abs(unit[..., 0] - c.sum(-1)) <= 1e-9 + 1e-6 * np.abs(c).sum(-1)).all(), "%s: the units do not add up to the blocks" % path.name
    return dict(model=model, group=group, ids=ids, started=started, c=c, est=est, ok=ok, asked=asked, seen=seen, unit=unit, units=len(where), gain=ce[..., 32][..., None] - back, change=change,
                controls=int(done.sum()), failed=int((~good).sum()), relative=[float(v) for v in z["relative_size"]])


def read(folder, rehearsal):
    folder = Path(folder)
    digests = pd.read_csv(folder / "E7_zraci.csv").set_index(["model", "group"])["weights_sha256"] if not rehearsal else None
    data = [read_one(p, digests, rehearsal) for p in sorted(folder.glob("*.npz"))]
    assert data and all(d["ids"] == data[0]["ids"] for d in data), "no files, or different images or another order of the images"
    if not rehearsal:
        assert len(data[0]["ids"]) == IMAGES, "%d images instead of %d" % (len(data[0]["ids"]), IMAGES)
        missing = sorted({(m, g) for m in MODELS for g in GROUPS} - {(d["model"], d["group"]) for d in data})
        assert not missing and len(data) == 24, "missing: %s" % missing
    return data


def check(data, folder):
    todo = []
    for d in data:
        open_, left = d["asked"] & ~d["seen"], d["seen"] & ~d["ok"]
        print("%-22s %-4s images %d, units %d, relative size of the edits %.6f %.6f, controls %d, failed %d; to be measured on 128 intervals %d, unresolved on 128 intervals %d" % (
            d["model"], d["group"], len(d["ids"]), d["units"], *d["relative"], d["controls"], d["failed"], open_.sum(), left.sum()))
        assert d["failed"] <= 0.1 * max(d["controls"], 1), "more than 10%% of the controls of %s, %s failed: measure this file again" % (d["model"], d["group"])
        todo += [[d["model"], d["group"], int(i), int(j)] for i, j in np.argwhere(open_)]
    with open(Path(folder) / "refine.json", "w") as h:
        json.dump({"columns": ["model", "group", "image index", "edit (0 q4, 1 p20)"], "positions": DENSE, "cases": todo}, h)
    print("First image of this folder measured at", min(d["started"] for d in data))
    print("The format and the design are in order." if not todo else "%d cases are still to be measured at the 135 positions listed in refine.json." % len(todo))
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


def rank_correlation(a, b):
    a, b = rankdata(a), rankdata(b)
    return float(np.corrcoef(a, b)[0, 1])


def analyse(D, e, W, use=None):
    """All quantities for one group and edit e; D is the list of the files of the group in the order of the models."""
    D = D if use is None else [D[k] for k in use]
    names, K, N = [d["model"] for d in D], len(D), len(D[0]["ids"])
    c, ok = np.stack([d["c"][:, e] for d in D]), np.stack([d["ok"][:, e] for d in D])          # [model, image(, block)]
    est, gain, unit = {r: np.stack([d["est"][r][:, e] for d in D]) for r in RULES}, np.stack([d["gain"][:, e] for d in D]), np.stack([d["unit"][:, e] for d in D])
    size = np.abs(c).sum(-1)
    err = {r: 100 * np.abs(est[r] - c).sum(-1) / size for r in RULES}
    err_unit = {r: 100 * unit[..., 3 + k] / unit[..., 1] for k, r in enumerate(RULES)}
    top_unit = {r: unit[..., 3 + len(RULES) + k] for k, r in enumerate(RULES)}
    image = np.broadcast_to(np.arange(N)[None, :], ok.shape)
    pct = lambda z: list(map(float, np.percentile(z, [2.5, 97.5])))
    share = lambda a, b: [float(100 * a.sum() / b.sum()), *pct(100 * (W @ a.sum(axis=0)) / (W @ b.sum(axis=0)))]
    res = {"models": names, "cases": int(ok.size), "unresolved": int((~ok).sum()), "unresolved_by_model": {n: int((~o).sum()) for n, o in zip(names, ok)}}
    res["mean_loss_change"] = {n: float(d["change"][:, e].mean()) for n, d in zip(names, D)}
    res["relative_size"], res["units"] = {n: d["relative"][e] for n, d in zip(names, D)}, {n: d["units"] for n, d in zip(names, D)}
    res["median_error"] = {r: [float(np.median(v[ok])), *pct(weighted_median(v[ok], image[ok], W))] for r, v in err.items()}
    res["median_error_units"] = {r: [float(np.median(v[ok])), *pct(weighted_median(v[ok], image[ok], W))] for r, v in err_unit.items()}
    res["top_5_percent_of_units_found"] = {r: float(v[ok].mean()) for r, v in top_unit.items()}
    res["by_model"] = {n: {r: float(np.median(err[r][k][ok[k]])) for r in RULES} for k, n in enumerate(names)}
    res["by_model_units"] = {n: {r: float(np.median(err_unit[r][k][ok[k]])) for r in RULES} for k, n in enumerate(names)}

    def ratio(a, b, table=err):
        v = np.array([np.log(np.median(table[a][k][ok[k]]) / np.median(table[b][k][ok[k]])) for k in range(K)])
        out = {"ratio_of_medians": float(np.exp(v.mean())), "p": flips(v), "better_on": int((v < 0).sum())}
        if K > 2:
            out["largest_p_without_one_model"] = max((flips(np.delete(v, i)), names[i]) for i in range(K))
        out["held"] = bool(out["p"] < 0.05 and v.mean() < 0)
        return out

    res["primary"] = ratio("m1", "GGN")
    for a, b in (("m1", "start"), ("m1", "Hessian"), ("m2", "k2"), ("m4", "k4"), ("m1", "k2"), ("m1", "k4"), ("m1", "k5"), ("m2", "k4"), ("m2", "k5"), ("m2", "m1")):
        res["%s_against_%s" % (a, b)] = ratio(a, b)
    res["units_m1_against_GGN"], res["units_m1_against_start"], res["units_m2_against_k2"] = ratio("m1", "GGN", err_unit), ratio("m1", "start", err_unit), ratio("m2", "k2", err_unit)
    best = c.argmax(-1)
    res["largest_block_named"] = {r: share(((est[r].argmax(-1) == best) & ok).astype(float), ok.astype(float)) for r in RULES}
    # restoring one block: a direct measurement, all images, no reference needed
    table = {**est, "exact": c}
    centred = lambda x: rankdata(x, axis=-1) - (x.shape[-1] + 1) / 2
    y = centred(gain)
    rho = {r: (centred(x) * y).sum(-1) / np.sqrt((centred(x) ** 2).sum(-1) * (y ** 2).sum(-1)) for r, x in table.items()}          # [model, image]
    everyone = np.ones(ok.shape)
    named = {r: share((x.argmax(-1) == gain.argmax(-1)).astype(float), everyone) for r, x in table.items()}
    v = (rho["m1"] - rho["GGN"]).mean(1)
    res["restoring_one_block"] = {"rank_correlation": {r: [float(x.mean()), *pct((W @ x.sum(0)) / (K * W.sum(1)))] for r, x in rho.items()}, "best_block_named": named,
                                  "rank_correlation_by_model": {n: {r: float(rho[r][k].mean()) for r in rho} for k, n in enumerate(names)},
                                  "m1_minus_GGN": {"mean_over_models": float(v.mean()), "p": flips(v), "above_zero_on": int((v > 0).sum()), "held": bool(flips(v) < 0.05 and v.mean() > 0)}}
    # one block for the whole model: mean estimates against the drop of the mean loss, descriptive
    drop, mean = gain.mean(1), {r: x.mean(1) for r, x in table.items()}
    res["one_block_for_the_model"] = {r: {"rank_correlation": float(np.mean([rank_correlation(mean[r][k], drop[k]) for k in range(K)])), "best_block_named_on": int(sum(mean[r][k].argmax() == drop[k].argmax() for k in range(K))),
                                          "part_of_the_best_drop": float(np.mean([drop[k][mean[r][k].argmax()] / drop[k].max() for k in range(K)]))} for r in table}
    # error of the mean over the images, descriptive
    res["error_of_the_mean"] = {r: float(np.median([100 * np.abs(mean[r][k] - mean["exact"][k]).sum() / np.abs(mean["exact"][k]).sum() for k in range(K)])) for r in RULES}
    # step halving: does the estimated error of m1 tell where the attribution is poor? descriptive
    own = 100 * np.abs(4 * (est["m2"] - est["m1"]) / 3).sum(-1) / np.abs(est["m1"]).sum(-1)
    small = ok & (own < 10)
    res["own_error_estimate_below_10"] = {"share_of_cases": share(small.astype(float), ok.astype(float)), "error_of_m1_above_10_among_them": share((small & (err["m1"] > 10)).astype(float), small.astype(float)) if small.any() else None,
                                          "error_of_m1_above_10_in_all": share((ok & (err["m1"] > 10)).astype(float), ok.astype(float)), "median_error_of_m1_among_them": float(np.median(err["m1"][small])) if small.any() else None}
    res["SECONDARY"] = {"1_m1_beats_start": res["m1_against_start"]["held"], "2_m1_beats_Hessian": res["m1_against_Hessian"]["held"], "3a_m2_beats_k2": res["m2_against_k2"]["held"], "3b_m4_beats_k4": res["m4_against_k4"]["held"], "3c_m2_beats_k5": res["m2_against_k5"]["held"],
                        "4_units": res["units_m1_against_GGN"]["held"], "5_restoring": res["restoring_one_block"]["m1_minus_GGN"]["held"]}
    return res


def test(data):
    N = len(data[0]["ids"])
    rng = np.random.default_rng(SEED)
    W = np.concatenate([rng.multinomial(N, np.full(N, 1 / N), size=500) for _ in range(DRAWS // 500)]).astype(float)
    known = list(MODELS) + sorted({d["model"] for d in data} - set(MODELS))
    res = {}
    for g in GROUPS:
        D = sorted((d for d in data if d["group"] == g), key=lambda d: known.index(d["model"]))
        for e, edit in enumerate(EDITS):
            if not D:
                continue
            r = res[g + "/" + edit] = {"main": analyse(D, e, W), "controls": sum(d["controls"] for d in D), "failed_controls": sum(d["failed"] for d in D)}
            rest = [k for k, d in enumerate(D) if d["model"] not in HARD]
            if 2 < len(rest) < len(D):
                r["without_BEiT-B_and_Swin_V2-T"] = analyse(D, e, W, rest)
            fine = [k for k, d in enumerate(D) if (~d["ok"][:, e]).mean() <= 0.05]
            if 2 < len(fine) < len(D):
                r["without_models_with_more_than_5_percent_unresolved"] = analyse(D, e, W, fine)
    order, running = sorted(res, key=lambda k: res[k]["main"]["primary"]["p"]), 0.0
    for i, k in enumerate(order):          # Holm
        p = res[k]["main"]["primary"]
        running = max(running, min(1.0, (len(order) - i) * p["p"]))
        p["p_holm"], p["SUPPORTED"] = running, bool(running < 0.05 and p["ratio_of_medians"] < 1)
    return res


def summary(res):
    f = lambda v: "%.2f [%.2f, %.2f]" % tuple(v)
    for k, r in res.items():
        a = r["main"]
        p, b = a["primary"], a["restoring_one_block"]
        print("\n%s: %d models, %d cases, unresolved %d, failed controls %d of %d" % (k, len(a["models"]), a["cases"], a["unresolved"], r["failed_controls"], r["controls"]))
        for q in RULES:
            print("  %-8s median error: blocks %s %%, units %s %%; largest block named %s %%; restoring: rank correlation %s, best block named %s %%" % (
                q, f(a["median_error"][q]), f(a["median_error_units"][q]), f(a["largest_block_named"][q]), f(b["rank_correlation"][q]), f(b["best_block_named"][q])))
        print("  PRIMARY m1 against GGN: ratio of medians %.3f, p = %.5f, Holm %.5f, better on %d of %d -> %s" % (p["ratio_of_medians"], p["p"], p["p_holm"], p["better_on"], len(a["models"]), "SUPPORTED" if p["SUPPORTED"] else "NOT SUPPORTED"))
        for q in ("m1_against_start", "m1_against_Hessian", "m2_against_k2", "m4_against_k4", "m2_against_k5", "units_m1_against_GGN"):
            print("  %-22s ratio %.3f, p = %.5f, better on %d" % (q, a[q]["ratio_of_medians"], a[q]["p"], a[q]["better_on"]))
        print("  restoring, m1 minus GGN: %+.3f, p = %.5f" % (b["m1_minus_GGN"]["mean_over_models"], b["m1_minus_GGN"]["p"]))
        print("  secondary:", a["SECONDARY"])


def main():
    rehearsal = "--rehearsal" in sys.argv
    command, folder, *output = [x for x in sys.argv[1:] if x != "--rehearsal"]
    assert command in ("check", "test")
    data = read(folder, rehearsal)
    done = check(data, folder)
    if command == "test":
        assert done, "first measure the cases in refine.json"
        res = test(data)
        with open(output[0], "w") as h:
            json.dump(res, h, indent=1, allow_nan=False)
        summary(res)


if __name__ == "__main__":
    main()
