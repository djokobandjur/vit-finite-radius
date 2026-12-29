"""Run the locked analysis of the sixth test on the case table of this package and compare the outcome with e8_result.json.

python result_from_table.py ../../data/E8_edits_cases.csv.gz ../../data/E8_edits.csv

The table holds the shares and estimates by block with seven digits. No median, rate or p-value of e8_result.json changes by more
than 0.05% of itself, the most being an error of 0.007%, which is a small difference of large numbers.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e8_analysis as A  # noqa: E402


def load(cases, edits):
    x, few = pd.read_csv(cases), pd.read_csv(edits).set_index(["model", "group", "edit"])
    data = []
    for (g, m), d in x.groupby(["group", "model"], sort=False):
        p = [d[d.edit == e] for e in A.EDITS]
        assert list(p[0].image_id) == list(p[1].image_id) and len(p[0]) == A.IMAGES
        both = lambda name: np.stack([q[["%s_%d" % (name, b + 1) for b in range(A.BLOCKS)]].to_numpy() for q in p], axis=1)
        unit = np.stack([np.stack([q["units_" + k].to_numpy() if "units_" + k in q else np.full(len(q), np.nan) for k in A.SUMMARY], axis=1) for q in p], axis=1)
        f = [few.loc[(m, g, e)] for e in A.EDITS]
        data.append(dict(model=m, group=g, ids=list(p[0].image_id), started=f[0].started_utc, c=both("share"), est={r: both(r) for r in A.RULES}, ok=np.stack([q.resolved.to_numpy() == 1 for q in p], axis=1), gain=both("fall"),
                         unit=unit, units=int(f[0].units), change=np.stack([q.change.to_numpy() for q in p], axis=1), controls=int(f[0].controls), failed=int(f[0].failed_controls), relative=[float(v.relative_size) for v in f]))
    assert len(data) == 24
    return data


def differences(a, b, path=""):
    """Largest relative difference between two results of the same form."""
    if isinstance(a, dict):
        assert set(a) == set(b), path
        return max((differences(a[k], b[k], path + "/" + str(k)) for k in a), default=(0, path))
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        return max((differences(p, q, path) for p, q in zip(a, b)), default=(0, path))
    if isinstance(a, (bool, str)) or a is None:
        assert a == b, (path, a, b)
        return 0, path
    return (0 if math.isclose(a, b, abs_tol=1e-9) else abs(a - b) / max(abs(a), abs(b))), path


if __name__ == "__main__":
    res = json.loads(json.dumps(A.test(load(*sys.argv[1:]))))
    print("largest relative difference to e8_result.json: %.1e at %s" % differences(res, json.loads((HERE / "e8_result.json").read_text())))
