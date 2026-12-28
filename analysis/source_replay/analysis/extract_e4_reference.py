"""Read from the E4 records of the 11 checkpoints how fine a grid each reference integral needed, and the adaptive estimate of the side study.

Usage:  python extract_e4_reference.py ARCHIVE.tar.gz ../data/E4_known11_reference.csv.gz

This is no part of the locked test. It was written afterwards for the column "Grid" of
the table by checkpoint and for Section J of the supplement. It copies stored values:
n_S1 and n_Full are the numbers of Simpson intervals at which each ray was resolved (or
the finest grid tried), B_P is the adaptive estimate of P and accept says whether the
adaptive rule answered.
"""
import csv
import gzip
import json
import re
import sys
import tarfile

NAME = re.compile(r"(?:^|/)([^/]+)/E4/\1/(\d{4})_(raw|centered)/(02_B|03_reference)\.json$")


def main(source, output):
    found = {}
    with tarfile.open(source, "r|*") as tar:
        for member in tar:
            name = NAME.search(member.name) if member.isfile() else None
            if name:
                found.setdefault((name[1], int(name[2]), name[3]), {})[name[4]] = json.loads(tar.extractfile(member).read())
    with gzip.open(output, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "index", "metric", "n_S1", "n_Full", "B_P", "accept"])
        for key in sorted(found):
            b, ref = found[key]["02_B"]["B"], found[key]["03_reference"]
            s1, full = ref["refs"]
            assert full["D"] - s1["D"] == ref["D"], key
            w.writerow([*key, s1["n"], full["n"], b["P"], int(b["accepted"])])
    print(len(found), "comparisons")


if __name__ == "__main__":
    main(*sys.argv[1:])
