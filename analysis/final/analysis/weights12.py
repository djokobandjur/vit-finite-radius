"""Fourth locked test and its follow-up: the slope rule and its check on attention and MLP weights, 12 checkpoints and the images of E6 (CPU only).

Run from the folder that holds this file:  python weights12.py
Input : ../data/E6_weights_cases.csv.gz and ../data/E6_weights_rays.csv, the unchanged input of the locked test (a quarter of the targets),
        ../data/E6_weights_full_cases.csv.gz and ../data/E6_weights_full_rays.csv, the same for its follow-up (the full targets),
        ../data/E6_weights_half_contrasts.csv.gz, contrasts at half the targets, which belong to no plan,
        ../data/E6_weights_scales.csv, the factors that bring the vectors S1 and Full to each target,
        and the positional panels for the comparison with positional rays
Output: weights12_numbers.json, weights12_by_checkpoint.csv and weights12_full_by_checkpoint.csv next to this file.

One row of the input is one image, checkpoint, group of weights, calibration and ray. It holds the loss CE, its slope L and
its GGN curvature G at t = 0, 1/8, 1/4, 1/2, 3/4 and 7/8 and the loss at t = 1. The contrasts formed here are Full - S1.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import midray  # noqa: E402
from later18 import simpson  # noqa: E402
from midray import Boot, wrong  # noqa: E402

SEED = 20261226          # that of the locked analysis
GROUPS, CALIBRATIONS = ("qkv", "mlp"), ("layer", "output")
NAMES = {"beit_base": "BEiT-B", "beitv2_base": "BEiT v2-B", "swinv2_tiny": "Swin V2-T", "medium_reg1": "Medium APE", "deit_base": "DeiT-B", "moco_v3_base": "MoCo v3 ViT-B", "dinov2_small_reg4": "DINOv2 APE",
         "augreg_vit_small": "AugReg ViT-S", "relpos_small": "RelPos-S", "swin_tiny": "Swin-T-RPB", "rope_mixed_deit_base": "RoPE-Mixed-B", "own_deit_P1": "Own DeiT-B, seed 1"}
WHERE = {**{k: "11/E3" for k in ("beit_base", "beitv2_base", "swinv2_tiny", "medium_reg1")}, **{k: "ext/E2" for k in ("deit_base", "moco_v3_base", "dinov2_small_reg4")},
         **{k: "new/E4" for k in ("augreg_vit_small", "relpos_small", "swin_tiny", "rope_mixed_deit_base")}}          # positional panel used for the comparison; own_deit_P1: later/E5
RULES = {"always Full": lambda d: np.ones(len(d)), "clean slope": lambda d: d.L0, "local GGN": lambda d: d.P0, "integrated GGN, estimate": lambda d: d.Q4, "loss at 1/2": lambda d: d.CE50, "slope at 1/4": lambda d: d.L25,
         "one slope": lambda d: d.M1, "slope at 3/4": lambda d: d.L75, "two slopes": lambda d: d.M2, "m1 + c": lambda d: d.M1 + d.c, "outer slopes": lambda d: d.far}


def load(name="E6_weights_cases.csv.gz"):
    x = midray.read(midray.ROOT / "data" / name)
    values = [c for c in x.columns if c[:2] == "CE" or c[0] in "LG"]
    p = x.pivot(index=["model", "group", "calibration", "image_id"], columns="ray", values=values)
    d = pd.DataFrame({c: p[c]["Full"] - p[c]["S1"] for c in values})
    d["D"] = d.CE1 - d.CE0
    for c in ("125", "25", "50", "75", "875"):
        d["CE" + c] -= d.CE0
    for r in ("S1", "Full"):
        d["d" + r] = p["CE1"][r] - p["CE0"][r]
    d["clean_ce"] = p["CE0"]["S1"]
    d = d.reset_index()
    d["model"] = pd.Categorical(d.model, list(NAMES))
    d = d.sort_values(["group", "model", "image_id", "calibration"], kind="stable").reset_index(drop=True)
    d["path"], d["name"] = d.image_id, d.model.map(NAMES).astype(str)
    d["P0"], d["M1"], d["M2"] = d.L0 + d.G0 / 2, d.L50, (d.L25 + d.L75) / 2
    d["c"], d["far"], d["Q4"] = 4 / 3 * (d.M2 - d.M1), (8 * d.L125 + 11 * d.L50 + 8 * d.L875) / 27, simpson(d.L0, d.G0, d.G25, d.G50, d.G75)
    assert len(d) == 2 * 12 * 1024 * 2 and (d.D != 0).all() and (p["CE0"]["S1"] == p["CE0"]["Full"]).all()
    return d


def sign_flip(v):
    """Exact two-sided sign-flip test of the mean over checkpoints."""
    v = np.asarray(v, float)
    s = np.array(list(itertools.product((1, -1), repeat=len(v))))
    return float((np.abs(s @ v) >= abs(v.sum()) - 1e-9).mean())


def shortened(d):
    """The rays cut to a fraction of their length. The slope at the middle of the cut ray exists for 1/4, 1/2 and 1."""
    out = {}
    for s, end, mid in ((.25, d.CE25, d.L125), (.5, d.CE50, d.L25), (1, d.D, d.L50)):
        pred = {"local_GGN": s * d.L0 + s ** 2 * d.G0 / 2, "slope": s * mid}
        out[str(s)] = {k: {"wrong": float(100 * (np.sign(v) != np.sign(end)).mean()), "median_abs_error": float((v - end).abs().median())} for k, v in pred.items()}
    out["exponent"] = {k: float(np.polyfit(np.log2((.25, .5, 1)), np.log2([out[s][k]["median_abs_error"] for s in ("0.25", "0.5", "1")]), 1)[0]) for k in ("local_GGN", "slope")}
    return out


def group(d):
    boot = Boot(d.path, SEED)
    e = {k: wrong(f(d), d) for k, f in RULES.items()}
    keep, y, e0 = (d.c.abs() < d.M1.abs()).to_numpy(float), e["one slope"], e["local GGN"]
    top = np.argsort(-d.M1.abs().to_numpy(), kind="stable")[: int(keep.sum())]
    by = lambda v: 100 * pd.Series(v).groupby(d.name.to_numpy()).mean()
    test = lambda a, b: {"mean": float((by(e[a]) - by(e[b])).mean()), "p": sign_flip(by(e[a]) - by(e[b])), "better": int((by(e[a]) < by(e[b])).sum()), "worse": int((by(e[a]) > by(e[b])).sum())}
    size = d.D.abs()
    return {"comparisons": len(d), "errors": {k: boot(v) for k, v in e.items()}, "counts": {k: int(v.sum()) for k, v in e.items()}, "median_over_checkpoints": {k: float(by(e[k]).median()) for k in ("local GGN", "one slope", "two slopes")},
            "slope_minus_GGN": boot(y - e0), "slope_minus_integrated_GGN": boot(y - e["integrated GGN, estimate"]), "two_minus_one": boot(e["two slopes"] - y), "outer_minus_two": boot(e["outer slopes"] - e["two slopes"]),
            "tests": {"slope against local GGN": test("one slope", "local GGN"), "two slopes against one": test("two slopes", "one slope"), "outer slopes against two": test("outer slopes", "two slopes")},
            "repaired": int((e0 * (1 - y)).sum()), "introduced": int(((1 - e0) * y).sum()), "kept": boot(keep), "risk": boot(y * keep, keep), "n_kept": int(keep.sum()), "n_wrong_kept": int((y * keep).sum()),
            "bounds": boot.upper(y * keep, keep, d.name.to_numpy()), "wrong_among_largest_margins": int(y[top].sum()), "median_absd": float(size.median()), "median_absd_of_local_errors": float(size[e0 == 1].median()),
            "size": {str(c): {"n": int(q.sum()), "local_GGN": float(100 * e0[q].mean()), "slope": float(100 * y[q].mean())} for c in (0, 1e-4, 1e-3, 1e-2) for q in [(size > c).to_numpy()]},
            "calibration": {c: {"local_GGN": float(100 * e0[q].mean()), "slope": float(100 * y[q].mean()), "two_slopes": float(100 * e["two slopes"][q].mean()), "kept": float(100 * keep[q].mean()), "wrong_kept": int((y * keep)[q].sum())} for c in CALIBRATIONS for q in [(d.calibration == c).to_numpy()]},
            "integration": {"corrected": int((e0 * (1 - e["integrated GGN, estimate"])).sum()), "introduced": int(((1 - e0) * e["integrated GGN, estimate"]).sum()), "median_absB_over_absV": float((d.D - d.Q4).abs().median() / (d.Q4 - d.P0).abs().median())},
            "radius": shortened(d)}


def checkpoints(d, rays):
    rows = []
    for (g, m), x in d.groupby(["group", "model"], observed=True, sort=False):
        e, r = {k: wrong(f(x), x) for k, f in RULES.items()}, rays.loc[(m, g)]
        keep = (x.c.abs() < x.M1.abs()).to_numpy()
        rows.append({"group": g, "checkpoint": NAMES[m], "comparisons": len(x), "better_constant": int(min((x.D < 0).sum(), (x.D > 0).sum())), **{k.replace(" ", "_").replace(",", ""): int(e[k].sum()) for k in ("local GGN", "integrated GGN, estimate", "one slope", "two slopes", "outer slopes")},
                     "kept": int(keep.sum()), "wrong_kept": int(e["one slope"][keep].sum()), "radius": float(r.R),
                     **{"%s_%s_%s" % (where, s, c): float(r["dev_%s_%s" % (s, c)] - r.clean_dev_ce) if where == "A" else float(x[x.calibration == c]["d" + s].mean()) for c in CALIBRATIONS for where in ("A", "E6") for s in ("S1", "Full")}, "median_absd": float(x.D.abs().median())})
    return pd.DataFrame(rows)


def positional(P, late):
    """Positional rays of the same checkpoints, cut to a quarter and a half of their length and whole: errors of local GGN and of the slope, in percent."""
    out = {}
    for m, name in NAMES.items():
        p = WHERE.get(m, "later/E5")
        x = late[late.name == name] if p == "later/E5" else P[p][P[p].name == name]
        end = {.25: x.dCE_4 if p in ("11/E3", "ext/E2") else x.CE25, .5: x.CE50 if p == "later/E5" else x.d50, 1: x.D}
        mid = {.25: None if p == "later/E5" else x.L1, .5: x.L25 if p == "later/E5" else x.L2, 1: x.M1}          # the slope at 1/8 was not stored on E5
        differ = lambda a, b: float(100 * (np.sign(a) != np.sign(b)).mean())
        out[name] = {"panel": p, "local_GGN": {str(s): differ(s * x.L0 + s ** 2 * x.G0 / 2, end[s]) for s in end}, "slope": {str(s): differ(mid[s], end[s]) if mid[s] is not None else None for s in end}}
    mean = lambda k, s: float(np.mean([v[k][s] for v in out.values() if v[k][s] is not None]))
    return {"by_checkpoint": out, "mean": {k: {s: mean(k, s) for s in ("0.25", "0.5", "1")} for k in ("local_GGN", "slope")}}


def rises(t, d):
    """Change of the mean loss at the endpoints, and the errors where neither ray raises it by more than 0.08 CE on E6."""
    rise = lambda where, s: t[["%s_%s_%s" % (where, s, c) for c in CALIBRATIONS]].to_numpy().ravel()
    out = {"largest on A": float(max(rise("A", s).max() for s in ("S1", "Full"))), "largest on E6": float(max(rise("E6", s).max() for s in ("S1", "Full"))), "median on A, Full": float(np.median(rise("A", "Full"))), "median on E6, Full": float(np.median(rise("E6", "Full"))),
           "median ratio A over E6, Full": float(np.median(rise("A", "Full") / rise("E6", "Full")))}
    top = d.groupby(["group", "model", "calibration"], observed=True)[["dS1", "dFull"]].transform("mean").max(axis=1)
    for g in GROUPS:
        q = d[(d.group == g) & (top <= .08)]
        out["at most 0.08 on E6, " + g] = {"cells": len(q) // 1024, "of": int((d.group == g).sum()) // 1024, "local_GGN": float(100 * wrong(q.P0, q).mean()), "slope": float(100 * wrong(q.M1, q).mean())}
    out["above 0.08 on E6"] = sorted({"%s, %s" % (r.checkpoint, r.group) for r in t.itertuples() if max(getattr(r, "E6_%s_%s" % (s, c)) for s in ("S1", "Full") for c in CALIBRATIONS) > .08})
    return out


def between(s, x, S, X):
    """The two sizes together, for one group: s and x are the contrasts at a quarter of the targets and at the full targets (same rows), S and X their results."""
    assert (s[["group", "path", "calibration", "name"]].to_numpy() == x[["group", "path", "calibration", "name"]].to_numpy()).all() and np.allclose(s.clean_ce, x.clean_ce, rtol=0, atol=1e-9)
    curve = [{"part": part * float(f), "rays": which, **{"%s_%s" % (k, v): R["radius"][f][k][v] for k in ("local_GGN", "slope") for v in ("wrong", "median_abs_error")}} for which, part, R in (("quarter", .25, S), ("full", 1, X)) for f in ("0.25", "0.5", "1")]
    line = [r for r in curve if r["rays"] == "full" or r["part"] < .25]
    boot = Boot(x.path, SEED)
    return {"curve": curve, "exponents_from_a_sixteenth": {k: float(np.polyfit(np.log([r["part"] for r in line]), np.log([r[k + "_median_abs_error"] for r in line]), 1)[0]) for k in ("local_GGN", "slope")},
            "growth": {k: boot(wrong(RULES[k](x), x) - wrong(RULES[k](s), s)) for k in ("local GGN", "one slope")},
            "overlap": {"same_sign": float(100 * (np.sign(x.CE25) == np.sign(s.D)).mean()), "median_ratio": float((x.CE25.abs() / s.D.abs()).median())}}


def two_signs(name, resample):
    """Part of no plan. The slope at mid-ray and local GGN predict the change of the loss on each ray and, by their difference, the order of the two.
    How often is the order wrong although both signs are right? And what is left of the wrong orders of m1 when as many pairs are kept as by the check,
    chosen by the largest |m1| (margin), by the smaller of the two reliabilities |c_j / L_j(1/2)| of the single changes (each), by
    (|c_S| + |c_F|) / |m1| (no signs) or by |c| / |m1| (difference, the check of the paper)?"""
    t = midray.read(midray.ROOT / "data" / name)
    t["model"] = pd.Categorical(t.model, list(NAMES))
    out = {}
    for g in GROUPS:
        a, b = (t[(t.group == g) & (t.ray == r)].sort_values(["image_id", "model", "calibration"], kind="stable").reset_index(drop=True) for r in ("S1", "Full"))
        assert (a[["image_id", "model", "calibration"]].astype(str).to_numpy() == b[["image_id", "model", "calibration"]].astype(str).to_numpy()).all() and len(a) == 24576
        two = lambda f: np.stack([f(a).to_numpy(), f(b).to_numpy()])
        D, m, p = two(lambda x: x.CE1 - x.CE0), two(lambda x: x.L50), two(lambda x: x.L0 + x.G0 / 2)
        c = 4 / 3 * (two(lambda x: (x.L25 + x.L75) / 2) - m)
        d, m1, whole, P0 = (v[1] - v[0] for v in (D, m, c, p))
        no = lambda x, y: np.sign(x) != np.sign(y)
        bad, keep, large = no(m1, d), np.abs(whole) < np.abs(m1), np.abs(d) > 1e-3
        right, right0 = ~no(m, D).any(0), ~no(p, D).any(0)
        score = {"margin": -np.abs(m1), "each": np.abs(c / m).max(0), "no signs": np.abs(c).sum(0) / np.abs(m1), "difference": np.abs(whole) / np.abs(m1)}
        order, k = {q: np.argsort(v, kind="stable") for q, v in score.items()}, int(keep.sum())
        assert (np.sort(order["difference"][:k]) == np.flatnonzero(keep)).all()
        out[g] = {"pairs": len(d), "wrong": int(bad.sum()), "wrong, both signs right": int((bad & right).sum()), "both signs right": int(right.sum()), "wrong above 0.001": int((bad & large).sum()), "wrong above 0.001, both signs right": int((bad & right & large).sum()),
                  "local GGN wrong": int(no(P0, d).sum()), "local GGN wrong, both signs right": int((no(P0, d) & right0).sum()), "kept": k, "wrong among as many": {q: int(bad[o[:k]].sum()) for q, o in order.items()}}
        if resample:          # images are drawn again; in every draw each score keeps as many pairs as the check does
            image, n = pd.factorize(a.image_id)[0], a.image_id.nunique()
            rng, gain = np.random.default_rng(SEED), {q: [] for q in ("margin", "each", "no signs")}
            K, E = (np.bincount(image, weights=v.astype(float), minlength=n) for v in (keep, keep & bad))
            for _ in range(100):
                w = rng.multinomial(n, np.full(n, 1 / n), size=100).astype(float)
                size, base = w @ K, w @ E
                for q, v in gain.items():
                    u = w[:, image[order[q]]]
                    room = np.clip(size[:, None] - (np.cumsum(u, axis=1) - u), 0, u)
                    v.append(100 * (room @ bad[order[q]].astype(float) - base) / size)
            out[g]["points above the check"] = {q: [100 * (out[g]["wrong among as many"][q] - int((keep & bad).sum())) / k, *map(float, np.percentile(np.concatenate(v), [2.5, 97.5]))] for q, v in gain.items()}
            models = {z: (a.model == z).to_numpy() for z in a.model.cat.categories}
            among = lambda q, v: int(bad[q][np.argsort(v[q], kind="stable")[:int((keep & q).sum())]].sum())          # wrong among as many as the check keeps in the part q of the pairs
            own = [int((keep & bad & q).sum()) for q in models.values()]
            out[g]["as many on every checkpoint"] = {n: {"wrong": sum(x), "more than the check on": sum(i > j for i, j in zip(x, own)), "fewer on": sum(i < j for i, j in zip(x, own))} for n in gain for x in [[among(q, score[n]) for q in models.values()]]}
            out[g]["points above the check, one checkpoint left out, least"] = {n: min((100 * (among(~q, score[n]) - int((keep & bad & ~q).sum())) / int((keep & ~q).sum()), z) for z, q in models.items()) for n in gain}
    return out


def half():
    """Half the targets: measured with the follow-up, part of no plan."""
    d = midray.read(midray.ROOT / "data/E6_weights_half_contrasts.csv.gz")
    d["M1"], d["M2"], d["P0"] = d.L50, (d.L25 + d.L75) / 2, d.L0 + d.G0 / 2
    out = {}
    for g in GROUPS:
        x = d[d.group == g]
        keep = 4 / 3 * (x.M2 - x.M1).abs() < x.M1.abs()
        out[g] = {"comparisons": len(x), **{k: int(wrong(x[c], x).sum()) for k, c in (("local_GGN", "P0"), ("one_slope", "M1"), ("two_slopes", "M2"))}, "kept": int(keep.sum()), "wrong_kept": int(wrong(x.M1, x)[keep.to_numpy()].sum())}
    return out


def main():
    import later18
    d, rays = load(), midray.read(midray.ROOT / "data/E6_weights_rays.csv").set_index(["model", "group"])
    out = {"groups": {g: group(d[d.group == g].reset_index(drop=True)) for g in GROUPS}, "factor": float(rays.factor.iloc[0]), "weights": [int(rays.dimension.min()), int(rays.dimension.max())]}
    assert rays.factor.nunique() == 1 and len(rays) == 24
    x, long_ = load("E6_weights_full_cases.csv.gz"), midray.read(midray.ROOT / "data/E6_weights_full_rays.csv").set_index(["model", "group"])
    assert (long_.factor == 1).all() and all((long_.loc[rays.index, c] == rays[c]).all() for c in ("weights_sha256", "S1_sha256", "Full_sha256", "R", "dimension"))          # the same rays, lengthened
    f = checkpoints(x, long_)
    f.to_csv(midray.HERE / "weights12_full_by_checkpoint.csv", index=False)
    out["full"] = {"groups": {g: group(x[x.group == g].reset_index(drop=True)) for g in GROUPS}, "factor": 1.0, "rise": rises(f, x)}
    out["between"] = {g: between(*(v[v.group == g].reset_index(drop=True) for v in (d, x)), out["groups"][g], out["full"]["groups"][g]) for g in GROUPS}
    out["half"] = half()
    out["two signs"] = {"quarter": two_signs("E6_weights_cases.csv.gz", False), "full": two_signs("E6_weights_full_cases.csv.gz", True)}
    scale = midray.read(midray.ROOT / "data/E6_weights_scales.csv").set_index(["factor", "model", "group"])
    ratio = (scale.loc[1.0] / scale.loc[.25]).to_numpy()
    out["norm at the full targets over norm at a quarter"] = [float(ratio.min()), float(ratio.max())]
    gain = (rays.best_200 - rays.best_100) / (rays.best_200 - rays.clean_dev_ce)
    second = (rays.second_100 - rays.clean_dev_ce) / (rays.best_100 - rays.clean_dev_ce)
    out["search"] = {"largest_share_added_by_the_last_100_steps": float(gain.max()), "smallest_second_best_start": float(second.min()), "gpu_hours": float(rays.seconds.sum() / 3600)}
    t = checkpoints(d, rays)
    t.to_csv(midray.HERE / "weights12_by_checkpoint.csv", index=False)
    rise = lambda where, s: t[["%s_%s_%s" % (where, s, c) for c in CALIBRATIONS]].to_numpy().ravel()
    out["rise"] = {"largest on A": float(max(rise("A", s).max() for s in ("S1", "Full"))), "median on A, Full": float(np.median(rise("A", "Full"))), "median on E6, Full": float(np.median(rise("E6", "Full"))), "median ratio A over E6, Full": float(np.median(rise("A", "Full") / rise("E6", "Full"))),
                   "above 0.08 on A": sorted({"%s, %s" % (r.checkpoint, r.group) for r in t.itertuples() if max(getattr(r, "A_%s_%s" % (s, c)) for s in ("S1", "Full") for c in CALIBRATIONS) > .08}), "largest on A without them": float(max(v for r in t.itertuples() for s in ("S1", "Full") for c in CALIBRATIONS for v in [getattr(r, "A_%s_%s" % (s, c))] if v <= .08))}
    out["positional"] = positional(midray.load(), later18.load())
    images = json.loads((midray.ROOT / "data/E6_candidate_v1.json").read_text())
    assert {r["image_id"] for r in images} == set(d.image_id)
    out["classes on E6"] = len({r["wnid"] for r in images})
    (midray.HERE / "weights12_numbers.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
    print("written weights12_numbers.json and weights12_by_checkpoint.csv")
