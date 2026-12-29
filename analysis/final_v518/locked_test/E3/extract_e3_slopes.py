#!/usr/bin/env python3
"""Extract slopes and curvatures along the stored E3 rays into one small CSV.

Usage (Python 3.8+, standard library only, no GPU):

  python extract_e3_slopes.py SOURCE OUTPUT.csv.gz

SOURCE is either
  - the archive DECOUPLING_P41_Full_E3_Originals.tar.gz, or
  - the folder DECOUPLING_P4_1_Prospective_E3_v1/results on the server.

The script only copies stored values. It does not compute or print the outcome
of any ranking rule, so the frozen E3 analysis stays blind until it is run.

One output row per model, image and calibration. All contrasts are Full - S1.
L_j, G_j, H_j are the slope, GGN curvature and full Hessian curvature at
t = j/16, and dCE_j is the loss change from t = 0 to t = j/16 (j = 0..16).
"""
import csv
import gzip
import json
import os
import re
import sys
import tarfile

NAME = re.compile(r"(?:^|/)([^/]+)/full/(\.legacy_staging/)?(\d{4})_(raw|centered)\.json$")
GRID = [j / 16 for j in range(17)]


def records(source):
    """Yield (model, index, metric, is_canonical, record) from a folder or a tar archive."""
    if os.path.isdir(source):
        for root, dirs, files in os.walk(source):
            dirs.sort()
            for name in sorted(files):
                path = os.path.join(root, name).replace(os.sep, "/")
                m = NAME.search(path)
                if m:
                    with open(path, "rb") as f:
                        yield m[1], int(m[3]), m[4], not m[2], json.loads(f.read())
    else:
        with tarfile.open(source, "r|*") as tar:
            for member in tar:
                m = NAME.search(member.name)
                if m and member.isfile():
                    yield m[1], int(m[3]), m[4], not m[2], json.loads(tar.extractfile(member).read())


def row_from(model, index, metric, rec):
    s1, full = rec["reference"]
    a = {float(q["t"]): q for q in s1["nodes"]}
    b = {float(q["t"]): q for q in full["nodes"]}
    row = {"model": model, "index": index, "metric": metric, "path": rec["path"], "status": rec["status"],
           "P": rec["P"], "D": rec["D"], "clean_ce": a[0.0]["CE"], "n_S1": s1["n"], "n_Full": full["n"]}
    for j, t in enumerate(GRID):
        x, y = a[t], b[t]
        row["L_%d" % j] = y["grad"] - x["grad"]
        row["G_%d" % j] = y["G"] - x["G"]
        row["H_%d" % j] = y["H"] - x["H"]
        row["dCE_%d" % j] = (y["CE"] - b[0.0]["CE"]) - (x["CE"] - a[0.0]["CE"])
    return row


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    source, output = sys.argv[1:]
    rows, canonical, duplicates, gap = {}, {}, 0, 0.0
    for count, (model, index, metric, is_canonical, rec) in enumerate(records(source), 1):
        key = (model, index, metric)
        if key in rows:
            duplicates += 1
            if canonical[key] or not is_canonical:
                continue  # the canonical record wins over its staging copy
        rows[key] = row_from(model, index, metric, rec)
        canonical[key] = is_canonical
        if count % 1000 == 0:
            print(count, "records read", flush=True)
    if not rows:
        sys.exit("No records named <model>/full/NNNN_raw.json or NNNN_centered.json were found in " + source)
    fields = ["model", "index", "metric", "path", "status", "P", "D", "clean_ce", "n_S1", "n_Full"]
    fields += ["%s_%d" % (q, j) for j in range(17) for q in ("L", "G", "H", "dCE")]
    with gzip.open(output, "wt", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for key in sorted(rows):
            w.writerow(rows[key])
            gap = max(gap, abs(rows[key]["D"] - rows[key]["dCE_16"]))
    status = {}
    for r in rows.values():
        status[r["status"]] = status.get(r["status"], 0) + 1
    print("models:", len({k[0] for k in rows}), "| images:", len({r["path"] for r in rows.values()}),
          "| rows:", len(rows), "| status:", status, "| duplicate copies skipped:", duplicates)
    print("largest |D - endpoint loss difference|: %.2e" % gap)
    print("written:", output, os.path.getsize(output), "bytes")
    print("Expected for E3: 11 models, 512 images, 11264 rows, PASS 11230, REVIEW 34, 72 duplicates.")


if __name__ == "__main__":
    main()
