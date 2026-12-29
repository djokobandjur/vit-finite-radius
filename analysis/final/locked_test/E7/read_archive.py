"""Read the raw records of the fifth locked test, run the second plan on them and write the case tables of this package.

python read_archive.py ARCHIVE DATA_FOLDER

ARCHIVE is the unpacked folder of the run (24,576 files results/main/MODEL_GROUP/IMAGE.json, not part of this package). The
program e7_analysis.py was written for another file format. Its functions test() and analyse() are called here without a
change, on the values of the archive. NOTE_departures.md says what differs from its plan. Output:
  e7_result_512.json   the second plan: the first 512 images
  e7_result_1024.json  the same analysis on all 1,024 images
  DATA_FOLDER/E7_parts_cases.csv.gz and E7_parts_pairs.csv.gz, one row per image and ray and per image and pair of rays
  DATA_FOLDER/E7_timing.csv, the benchmark of the run: median of five repetitions for each rule on two images of A
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e7_analysis as A  # noqa: E402

GROUPS, KEYS = ("qkv", "mlp"), ("layer_S1", "layer_Full", "output_S1", "output_Full")
VALUES = ("clean", "ggn", "hessian", "m1", "m2", "reference")
read = lambda p: json.loads(Path(p).read_text())
z17 = [str(k / 16) for k in range(17)]


def load(archive):
    models, images = read(archive / "spec.json")["main_models"], read(archive / "E7_images.json")
    assert tuple(models) == A.MODELS and len(images) == 1024
    data = []
    for m in models:
        for g in GROUPS:
            f, v, change, last, ok, first = np.empty((1024, 4, 17, 12)), np.empty((1024, 4, len(VALUES), 12)), np.empty((1024, 4)), np.empty((1024, 4), int), np.empty((1024, 4), bool), []
            for i, row in enumerate(images):
                r = read(archive / "results/main" / (m + "_" + g) / ("%04d.json" % i))
                assert r["path"] == row["path"]
                first.append(r["first_measurement_utc"])
                for j, k in enumerate(KEYS):
                    a = r["rays"][k]
                    f[i, j], v[i, j] = [a["nodes"][t] for t in z17], [a["values"][n] for n in VALUES]
                    change[i, j], last[i, j], ok[i, j] = a["delta"], a["history"][-1]["n"], a["history"][-1]["ok"]
            data.append(dict(model=m, group=g, f=f, v={n: v[:, :, q] for q, n in enumerate(VALUES)}, change=change, last=last, ok=ok, started=min(first)))
    return data, [r["image_id"] for r in images]


def second_plan(data, ids, n):
    """The input of e7_analysis.py. Its rule IG5 (t = k/5) was not measured, so the average over t = k/8 takes its place."""
    out = []
    for d in data:
        cut = lambda a: a[:n].reshape((n, 2, 2) + a.shape[2:])
        est = {"start": cut(d["v"]["clean"]), "GGN": cut(d["v"]["ggn"]), "Hessian": cut(d["v"]["hessian"]), "IG5": cut(d["f"])[..., 2:17:2, :].mean(-2), "m1": cut(d["v"]["m1"]), "m2": cut(d["v"]["m2"])}
        ok = cut(d["ok"])
        out.append(dict(model=d["model"], group=d["group"], ids=ids[:n], started=d["started"], c=cut(d["v"]["reference"]), est=est, ok=ok, asked=~ok, seen=~ok, change=cut(d["change"]), controls=0, failed=0, blocks=[str(b) for b in range(12)]))
    return A.test(out, True)


def tables(data, ids):
    cases, pairs = [], []
    for d in data:
        f, c = d["f"], d["v"]["reference"]
        at = lambda t: f[:, :, int(round(16 * t))]
        mid = lambda m: sum(at((2 * k + 1) / (2 * m)) for k in range(m)) / m
        end = lambda m: sum(at((k + 1) / m) for k in range(m)) / m
        est = {"start": at(0), "GGN": d["v"]["ggn"], "Hessian": d["v"]["hessian"], "m1": mid(1), "m2": mid(2), "m4": mid(4), "k2": end(2), "k4": end(4), "k8": end(8), "k16": end(16),
               "LCA": (at(0) + 4 * at(1 / 2) + at(1)) / 6, "m1c": (4 * mid(2) - mid(1)) / 3, "end": at(1)}          # in neither plan: Simpson's rule as in loss-change allocation, m1 + c, and the gradient at 1
        for j, k in enumerate(KEYS):
            cal, ray = k.split("_")
            t = {"model": d["model"], "group": d["group"], "calibration": cal, "ray": ray, "image": np.arange(1024), "image_id": ids, "resolved": d["ok"][:, j].astype(int), "intervals": d["last"][:, j], "change": d["change"][:, j], "size": np.abs(c[:, j]).sum(-1)}
            t.update({"error_" + r: np.abs(e[:, j] - c[:, j]).sum(-1) for r, e in est.items()})
            t.update({"largest_" + r: 1 + e[:, j].argmax(-1) for r, e in {"share": c, **est}.items()})
            t["size_m1"], t["halving"] = np.abs(est["m1"][:, j]).sum(-1), np.abs(4 * (est["m2"] - est["m1"])[:, j] / 3).sum(-1)
            cases.append(pd.DataFrame(t))
        for cal, a, b in (("layer", 0, 1), ("output", 2, 3)):          # Full minus S1 within each block
            on, truth = (d["ok"][:, a] & d["ok"][:, b])[:, None], np.sign(c[:, b] - c[:, a])
            L = {r: est[r][:, b] - est[r][:, a] for r in ("GGN", "Hessian", "m1", "m2")}
            wrong, keep = {r: ((np.sign(x) != truth) | (truth == 0)) & on for r, x in L.items()}, (np.abs(4 * (L["m2"] - L["m1"]) / 3) < np.abs(L["m1"])) & on
            pairs.append(pd.DataFrame({"model": d["model"], "group": d["group"], "calibration": cal, "image": np.arange(1024), "image_id": ids, "blocks": 12 * on[:, 0], **{"wrong_" + r: w.sum(1) for r, w in wrong.items()}, "kept": keep.sum(1), "wrong_kept": (keep & wrong["m1"]).sum(1)}))
    return pd.concat(cases, ignore_index=True), pd.concat(pairs, ignore_index=True)


def timing(archive):
    rows = []
    for d in sorted((archive / "results/benchmark").iterdir()):
        for p in sorted(d.glob("[0-9]*.json")):
            for ray, r in read(p)["rays"].items():
                rows += [{"job": d.name, "image": int(p.stem), "ray": ray, "rule": k, "seconds": v["median"], "extra_peak_bytes": max(v["extra_peak_bytes"])} for k, v in r.items()]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    archive, folder = Path(sys.argv[1]), Path(sys.argv[2])
    where = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE          # another folder for the two results
    timing(archive).to_csv(folder / "E7_timing.csv", index=False, float_format="%.6g")
    data, ids = load(archive)
    for n in (512, 1024):
        (where / ("e7_result_%d.json" % n)).write_text(json.dumps(second_plan(data, ids, n), indent=1, allow_nan=False))
    for x, name in zip(tables(data, ids), ("E7_parts_cases.csv.gz", "E7_parts_pairs.csv.gz")):
        x.to_csv(folder / name, index=False, float_format="%.6g", compression={"method": "gzip", "mtime": 0})
        print(name, len(x), "rows")
