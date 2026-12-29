#!/usr/bin/env python3
"""Verify the E5-A records and write one row per comparison.

Usage: python extract_e5a_cases.py ARCHIVE.tar.gz CASES.csv.gz

The script checks the code folder against its SHA256SUMS, every case against the image
list and the specification, and every stored derived value against the stored nodes. It
prints counts and digests and shows no outcome.

COLUMNS   All contrasts are Full - S1. D is the difference of the losses at the end of the
          rays, L0, L25, L50, L75 and G0, G25, G50, G75 are the slope and GGN contrasts at
          t = 0, 1/4, 1/2, 3/4, and CE25, CE50, CE75 the loss contrasts there. clean_ce is
          the loss of the unperturbed model, dS1 and dFull are the two loss increases.
"""
import collections
import csv
import gzip
import hashlib
import json
import math
import re
import sys
import tarfile

CODE = "DECOUPLING_E5A_Production_v1.0/"
SUMS = "38ca78cf3a117e8ea1a3a5a246c8150a6610bcca6661e9bad448ad1db4aed382"          # digest of SHA256SUMS in the code folder
CASE = re.compile(r"^DECOUPLING_E5A_Production_v1\.0_results/cases/([^/]+)/(\d{4})\.json$")
NODES, MODES = [0.0, 0.25, 0.5, 0.75], ("raw", "centered")


def main(source, output):
    code, cases = {}, {}
    with tarfile.open(source, "r|*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = CASE.match(member.name)
            if name:
                cases[name[1], int(name[2])] = tar.extractfile(member).read()
            elif member.name.startswith(CODE):
                code[member.name[len(CODE):]] = tar.extractfile(member).read()
    sha = lambda b: hashlib.sha256(b).hexdigest()
    assert sha(code["SHA256SUMS"]) == SUMS
    listed = dict(reversed(line.split("  ./")) for line in code["SHA256SUMS"].decode().splitlines())
    assert set(listed) | {"SHA256SUMS"} == set(code) and all(sha(code[k]) == v for k, v in listed.items())
    spec, images = json.loads(code["spec.json"]), json.loads(code["E5_candidate_v1.json"])
    assert sha(code["E5_candidate_v1.json"]) == spec["candidate_sha256"] and len(images) == 1024 and len(spec["models"]) == 18
    assert set(cases) == {(m, i) for m in spec["models"] for i in range(1024)}, "the run is not complete"
    count, rows = collections.Counter(), []
    for (model, index), raw in sorted(cases.items()):
        case = json.loads(raw)
        assert (case["model"], case["index"], case["image"], case["dataset_sha256"], case["version"]) == (model, index, images[index], spec["candidate_sha256"], spec["version"])
        count[case["status"]] += 1
        for mode in MODES:
            v = case["modes"][mode]
            s1, full = v["rays"]
            assert [n["t"] for n in s1["nodes"]] == NODES == [n["t"] for n in full["nodes"]] and s1["nodes"][0]["CE"] == full["nodes"][0]["CE"]
            dif = lambda k: [b[k] - a[k] for a, b in zip(s1["nodes"], full["nodes"])]
            slope, ggn, loss, clean = dif("L"), dif("G"), dif("CE"), s1["nodes"][0]["CE"]
            inc = [s1["endpoint"] - clean, full["endpoint"] - clean]
            d = inc[1] - inc[0]
            assert all(map(math.isfinite, [*slope, *ggn, *loss, *inc])) and v["D"] == d and v["mid"] == slope[2] and v["m2"] == (slope[1] + slope[3]) / 2
            assert v["P0"] == slope[0] + 0.5 * ggn[0] and v["accepted"] == (abs(v["correction"]) < abs(v["mid"])) and v["correction"] == (2 / 3) * (slope[1] - 2 * slope[2] + slope[3])
            if v["audit_performed"]:
                count["audited comparisons"] += 1
                assert v["numerical_ok"] is True
            rows.append([model, index, images[index]["image_id"], mode, case["status"], d, *slope, *ggn, *loss[1:], clean, *inc])
    with gzip.open(output, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow("model index image_id metric status D L0 L25 L50 L75 G0 G25 G50 G75 CE25 CE50 CE75 clean_ce dS1 dFull".split())
        w.writerows(rows)
    print(json.dumps({"archive": sha(open(source, "rb").read()), "comparisons": len(rows), "models": len(spec["models"]), "images": len(images), **count}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
