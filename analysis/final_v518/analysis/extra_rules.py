"""Three exploratory comparisons on the stored records of all panels (CPU only).

Run after midray.py from the folder that holds this file:  python extra_rules.py
1. Which term repairs a wrong local ordering: the residual contrast B, the variation V of GGN, either, or only their sum.
2. Rules that read only losses along the ray, against the slope rules that read the ray equally far.
3. The average of slopes at t = k/m, k = 1..m, as integrated gradients take it, and Simpson's rule at 0, 1/2 and 1, as loss-change
   allocation (LCA) takes it, against slopes at midpoints.
In addition the reliability score of Zhang and Wang filters the ordering by m1 at the coverage of the check.
Output : extra_numbers.json next to this file and tables/{repairs,loss_rules,path_sums}.tex for the supplement.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import later18  # noqa: E402
import midray  # noqa: E402
import weights12  # noqa: E402

ORDER = {"11/E2": "11 checkpoints, E2", "11/E3": "11 checkpoints, E3", "11/E4": "11 checkpoints, E4", "ext/E2": "6 checkpoints, E2", "new/E4": "6 checkpoints, E4"}
LABELS = {"loss at 1/2": "Loss at $1/2$, $d(\\half)$ & 1/2 & 1 loss", "quadratic": "Quadratic, $6d(\\half)-8d(\\tfrac14)$ & 1/2 & 2 losses", "m1": "Slope at $1/2$, $m_1$ & 1/2 & 1 slope",
          "loss at 3/4": "Loss at $3/4$, $d(\\tfrac34)$ & 3/4 & 1 loss", "secant": "Secant, $2[d(\\tfrac34)-d(\\tfrac14)]$ & 3/4 & 2 losses", "cubic": "Cubic, $4d(\\tfrac34)-6d(\\half)+4d(\\tfrac14)$ & 3/4 & 3 losses", "m2": "Two slopes, $m_2$ & 3/4 & 2 slopes"}


def differs(a, d):
    return np.sign(np.asarray(a, float)) != np.sign(np.asarray(d, float))


def repairs(d):
    """Counts over the resolved comparisons of one panel."""
    r = d[d.status == "PASS"]
    V, B = r.P - r.P0, r.D - r.P
    local, onlyB, onlyV = differs(r.P0, r.D), ~differs(r.P0 + B, r.D), ~differs(r.P, r.D)
    return {"resolved": len(r), "errors": int(local.sum()), "B alone": int((local & onlyB & ~onlyV).sum()), "V alone": int((local & onlyV & ~onlyB).sum()), "either": int((local & onlyB & onlyV).sum()),
            "both": int((local & ~onlyB & ~onlyV).sum()), "introduced by B": int((~local & ~onlyB).sum()), "introduced by V": int((~local & ~onlyV).sum())}


def from_losses(D, c25, c50, c75, m1, m2):
    e = {"loss at 1/2": c50, "quadratic": 6 * c50 - 8 * c25, "m1": m1, "m2": m2}
    if c75 is not None:
        e.update({"loss at 3/4": c75, "secant": 2 * (c75 - c25), "cubic": 4 * c75 - 6 * c50 + 4 * c25})
    return {k: float(100 * differs(v, D).mean()) for k, v in e.items()}


def path_sums(d):
    L = d[["L_%d" % k for k in range(17)]].to_numpy()
    e = {"m1": L[:, 8], "m2": (L[:, 4] + L[:, 12]) / 2, "LCA": (L[:, 0] + 4 * L[:, 8] + L[:, 16]) / 6, **{"k/%d" % m: L[:, [16 * k // m for k in range(1, m + 1)]].mean(axis=1) for m in (1, 2, 4, 8, 16)}}
    return {k: {"wrong": float(100 * differs(v, d.D).mean()), "median_abs_error": float(np.median(np.abs(v - d.D)))} for k, v in e.items()}


def score_on_m1(d):
    """The score of Zhang and Wang, |H(0)| / (2 |L(0)|), decides which orderings by m1 are kept; as many as the check keeps."""
    k = int((d.c.abs() < d.M1.abs()).sum())
    first = np.argsort((d.H0.abs() / (2 * d.L0.abs())).to_numpy(), kind="stable")[:k]
    y = differs(d.M1, d.D)
    return {"kept": k, "wrong": int(y[first].sum()), "wrong, check": int(y[(d.c.abs() < d.M1.abs()).to_numpy()].sum())}


def main():
    P = midray.load()
    out = {"repairs": {p: repairs(P[p]) for p in ORDER}}
    out["repairs"]["all"] = {k: sum(out["repairs"][p][k] for p in ORDER) for k in out["repairs"]["11/E2"]}
    q = {}
    for p in ORDER:
        d = P[p]
        q[p] = from_losses(d.D, d.CE25 if "CE25" in d else d.dCE_4, d.d50, d.dCE_12 if "dCE_12" in d else None, d.M1, d.M2)
    d = later18.load()
    q["later/E5"] = from_losses(d.D, d.CE25, d.CE50, d.CE75, d.M1, d.M2)
    for size, file in (("1/4", "E6_weights_cases.csv.gz"), ("1", "E6_weights_full_cases.csv.gz")):
        d = weights12.load(file)
        for g in ("qkv", "mlp"):
            x = d[d.group == g]
            q["%s %s" % (g, size)] = from_losses(x.D, x.CE25, x.CE50, x.CE75, x.M1, x.M2)
    out["losses"], out["path sums"] = q, {p: path_sums(P[p]) for p in ("11/E2", "11/E3", "ext/E2")}
    out["score on m1"] = {p: score_on_m1(P[p]) for p in ORDER}
    (HERE / "extra_numbers.json").write_text(json.dumps(out, indent=1) + "\n")

    def table(name, rows):
        (HERE / "tables" / (name + ".tex")).write_text("\n".join(r if r.startswith("\\") else r + "\\\\" for r in rows) + "\n")

    n = lambda k: "{:,}".format(k)
    keys = ("errors", "B alone", "V alone", "either", "both", "introduced by B", "introduced by V")
    row = lambda name, r: " & ".join([name, *(n(r[k]) for k in keys[:5]), "%.1f" % (100 * r["B alone"] / r["errors"]), "%.1f" % (100 * r["V alone"] / r["errors"]), *(n(r[k]) for k in keys[5:])])
    table("repairs", [row(ORDER[p], out["repairs"][p]) for p in ORDER] + ["\\midrule", row("All", out["repairs"]["all"])])
    table("loss_rules", [r for k in LABELS for r in (["\\midrule"] if k == "loss at 3/4" else []) + [" & ".join([LABELS[k], *("%.2f" % v[k] if k in v else "--" for v in q.values())])]])
    s = out["path sums"]
    lab = {"m1": "Slope at $1/2$, $m_1$ & 1", "k/2": "Average over $k/m$, $m=2$ & 2", "m2": "Slopes at $1/4$ and $3/4$, $m_2$ & 2", "LCA": "Simpson's rule at $0$, $1/2$, $1$ (LCA) & 3", "k/4": "Average over $k/m$, $m=4$ & 4", "k/8": "Average over $k/m$, $m=8$ & 8", "k/16": "Average over $k/m$, $m=16$ & 16"}
    table("path_sums", [" & ".join([lab[k], *("%.2f" % s[p][k]["wrong"] for p in s), *("%.0f" % (1e6 * s[p][k]["median_abs_error"]) if s[p][k]["median_abs_error"] >= 9.95e-6 else "%.1f" % (1e6 * s[p][k]["median_abs_error"]) for p in s)]) for k in lab])
    print(json.dumps(out["repairs"]["all"]), json.dumps(out["score on m1"]))


if __name__ == "__main__":
    main()
