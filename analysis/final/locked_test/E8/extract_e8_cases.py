"""Write the case table of the sixth locked test from its raw records.

python extract_e8_cases.py FOLDER ../../data/E8_edits_cases.csv.gz ../../data/E8_edits.csv

FOLDER is the folder of the 24 files MODEL_GROUP.npz with E7_zraci.csv in it. The raw records (277 MB) are not part of this
package. Shares and estimates come from read() of e8_analysis.py, the locked program, without a change.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e8_analysis as A  # noqa: E402

folder, cases, edits = sys.argv[1:]
rows, few = [], []
for d in sorted(A.read(folder, False), key=lambda d: (A.GROUPS.index(d["group"]), A.MODELS.index(d["model"]))):
    for e, edit in enumerate(A.EDITS):
        t = {"model": d["model"], "group": d["group"], "edit": edit, "image_id": d["ids"], "resolved": d["ok"][:, e].astype(int), "refined": d["asked"][:, e].astype(int), "change": d["change"][:, e]}
        for k, v in [("share", d["c"])] + [(r, d["est"][r]) for r in A.RULES] + [("fall", d["gain"])]:
            t.update({"%s_%d" % (k, b + 1): v[:, e, b] for b in range(A.BLOCKS)})
        t.update({"units_" + k: d["unit"][:, e, j] for j, k in enumerate(A.SUMMARY) if k not in ("total", "change")})
        rows.append(pd.DataFrame(t))
        few.append({"model": d["model"], "group": d["group"], "edit": edit, "relative_size": d["relative"][e], "units": d["units"], "controls": d["controls"], "failed_controls": d["failed"], "started_utc": d["started"], "mean_loss_change": d["change"][:, e].mean()})
x = pd.concat(rows, ignore_index=True)
x.to_csv(cases, index=False, float_format="%.7g", compression={"method": "gzip", "mtime": 0})
pd.DataFrame(few).to_csv(edits, index=False, float_format="%.12g")
print(len(x), "cases,", int((1 - x.resolved).sum()), "unresolved,", int(x.refined.sum()), "measured on the finer grid")
