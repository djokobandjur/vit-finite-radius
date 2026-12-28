#!/usr/bin/env python3
"""Copy the stored E4 cases into one table, without looking at any outcome.

Usage (Python 3.8+, standard library only, no GPU):

  python extract_e4_cases.py SOURCE MANIFEST REGISTRY OUTPUT.csv.gz

SOURCE    the results folder of the E4 run or a tar archive of it
MANIFEST  E4_candidate_v1.json, the frozen list of the 1,024 images
REGISTRY  data/registry.csv of the source package (digests of the S1 and Full rays)

Every case consists of 01_early.json (derivatives up to mid-ray), 02_B.json,
03_reference.json and result.json. The script verifies the digest chain of the
four files, the image list, the frozen selectors and the digests of the four
rays, and copies stored values. It neither computes nor prints how often a rule
is right, so the analysis stays blind until it is run.

All contrasts are Full - S1. L, G and H are the slope, the GGN curvature and the
full Hessian curvature of the loss at t = 0, 1/8, 1/4, 1/2 (suffix 0 to 3),
L34 is the slope at t = 3/4, and CE25 and CE50 are loss differences at 1/4 and 1/2.
"""
import csv
import gzip
import hashlib
import json
import os
import re
import sys
import tarfile

FILES = ("01_early.json", "02_B.json", "03_reference.json", "result.json")
NAME = re.compile(r"(?:^|/)([^/]+)/(\d{4})_(raw|centered)/(01_early|02_B|03_reference|result)\.json$")
MANIFEST = "1b4566b8ed3b712a7326b15f574d399b1f090dd8f0585daa08fc377e7954d3ae"
CANDIDATE = "252d62b5c153ca2a604bd65a509d7a318619e181d25f7539dcfeb17e6a165ecd"
RAYS = ("S1_raw", "S1_centered", "Full_raw", "Full_centered")


def files(source):
    if os.path.isdir(source):
        for root, dirs, names in os.walk(source):
            dirs.sort()
            for name in sorted(names):
                path = os.path.join(root, name).replace(os.sep, "/")
                if NAME.search(path):
                    with open(path, "rb") as f:
                        yield path, f.read()
    else:
        with tarfile.open(source, "r|*") as tar:
            for member in tar:
                if member.isfile() and NAME.search(member.name):
                    yield member.name, tar.extractfile(member).read()


def cases(source):
    """Yield the four files of each case as soon as all of them have been read."""
    waiting = {}
    for path, data in files(source):
        folder, name = path.rsplit("/", 1)
        waiting.setdefault(folder, {})[name] = data
        if len(waiting[folder]) == 4:
            yield folder, waiting.pop(folder)
    if waiting:
        sys.exit("%d cases are incomplete, for example %s" % (len(waiting), sorted(waiting)[0]))


def row_from(folder, raw, images, rays):
    model, index, metric = NAME.search(folder + "/result.json").group(1, 2, 3)
    early, b, ref, res = (json.loads(raw[k]) for k in FILES)
    if res["phase"] != "E4":
        return None  # pilot cases on E2 images
    digest = {k: hashlib.sha256(raw[k]).hexdigest() for k in FILES[:3]}
    assert res["receipts"] == digest and b["previous"] == digest[FILES[0]] and ref["previous"] == digest[FILES[1]], folder
    assert (res["model"], res["index"], res["metric"]) == (model, int(index), metric), folder
    assert res["manifest"] == early["key"]["manifest_sha256"] == MANIFEST and early["candidate"] == CANDIDATE, folder
    assert early["key"]["model"] == model and early["key"]["metric"] == metric and early["key"]["image_id"] == images[int(index)], folder
    assert all(res["pins"][k] == rays[model][k] for k in RAYS), "other rays than in the registry: " + folder
    node = {(q["ray"], float(q["t"])): q for q in b["B"]["observed_nodes"]}
    f = early["features"]
    row = {"model": model, "index": int(index), "metric": metric, "path": images[int(index)], "status": res["status"],
           "P": ref["P"], "D": ref["D"], "clean_ce": f["clean_ce"]}
    for q in "LGH":
        for i in range(4):
            row["%s%d" % (q, i)] = f["%s%d" % (q, i)]
    row["L34"] = node[1, .75]["L"] - node[0, .75]["L"]
    for name, t in (("CE25", .25), ("CE50", .5)):
        row[name] = (node[1, t]["CE"] - node[1, 0.]["CE"]) - (node[0, t]["CE"] - node[0, 0.]["CE"])
    for k in ("D0", "D1", "D2", "D3"):
        row["risk_" + k], row["keep_" + k] = early["scores"]["P0_" + k]["risk"], int(early["scores"]["P0_" + k]["retain"])
    # the two stages read the same slopes at 0, 1/4 and 1/2
    gap = max(abs(node[1, t]["L"] - node[0, t]["L"] - row[k]) for t, k in ((0., "L0"), (.25, "L2"), (.5, "L3")))
    return row, gap


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    source, manifest, registry, output = sys.argv[1:]
    raw = open(manifest, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == MANIFEST, "not the frozen image list"
    images = [x["path"] for x in json.loads(raw)]
    with open(registry, newline="") as f:
        rays = {r["identifier"]: {k: r["sha256_" + k] for k in RAYS} for r in csv.DictReader(f)}
    rows, gap = {}, 0.0
    for folder, data in cases(source):
        out = row_from(folder, data, images, rays)
        if out is None:
            continue
        row, g = out
        key = (row["model"], row["index"], row["metric"])
        assert key not in rows, "case stored twice: %s" % (key,)
        rows[key], gap = row, max(gap, g)
        if len(rows) % 2048 == 0:
            print(len(rows), "cases read", flush=True)
    if not rows:
        sys.exit("No E4 cases were found in " + source)
    with gzip.open(output, "wt", newline="") as f:
        w = csv.DictWriter(f, list(next(iter(rows.values()))))
        w.writeheader()
        for key in sorted(rows):
            w.writerow(rows[key])
    count = {}
    for r in rows.values():
        count[r["status"]] = count.get(r["status"], 0) + 1
    print("models:", len({k[0] for k in rows}), "| images:", len({r["path"] for r in rows.values()}), "| rows:", len(rows), "| status:", count)
    print("largest difference between the slopes of the two stages: %.1e" % gap)


if __name__ == "__main__":
    main()
