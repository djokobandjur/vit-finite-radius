import sys
import os
import json
import math
import hashlib
import fcntl
import subprocess
import traceback
from pathlib import Path

ROOT = Path.cwd().resolve()
OUT = ROOT / "FR_GPU_Replay_E4_v1"

TABLE = """
rope_axial_deit_small_patch16_LS - 69cd594512b3a6d4f4763a3cadcbfbb25e92bbe79b2ec89fa186c3f7e1269329
rope_mixed_deit_base_patch16_LS - ab963577c5c0c8e54da79ac31eda1d224e43f5d39099471bdfbab8032850bcd8
swin_tiny_patch4_window7_224.ms_in1k - 2044dec614e452730afcaacaf3999185adf7c650273cdf4d3f885916b8818eaa
vit_large_patch16_224.augreg_in21k_ft_in1k - c2258cdda7b71eea97f4c43a0c973f0fda500ab0e1796d9599d36e33d4d2c725
vit_relpos_small_patch16_224.sw_in1k - a339305fc7d888f05e1914cc0ce1db543d464f349ae13fc92eedd78b2b652d7c
vit_small_patch16_224.augreg_in1k - 313fdec5d0c6e111b08080a6dbccb65c4cb4079f0f56d4330cabe2978a396e20
beit_base_patch16_224.in22k_ft_in22k_in1k 166:centered a1beb4814e0bfbb23c8b44c5ad574db32e5e7bf5feb8c984cab4ea94e318e6f4
beitv2_base_patch16_224.in1k_ft_in1k 49:raw db028ca85f271ac92c0e1916babea0cf23812005a76753291b227254978a3c38
swinv2_tiny_window8_256.ms_in1k - 49639953680f8c7a574d2ff0c37886dcc26457005704ac79b20e27641bacae5b
vit_base_patch16_rope_reg1_gap_256.sbb_in1k - 1b13a77996bd144daec1b644be2f9cbfee08723759b4668fc5c6f6edb05a6be7
vit_betwixt_patch16_reg4_gap_256.sbb_in1k 109:raw d202425167172120f108df5d7c3bc251092c79f44515dc53d414265ed4afb1d7
vit_betwixt_patch16_rope_reg4_gap_256.sbb_in1k - a693bfac2627832dd952e54b863bfe625977d4fd1e93319962d7d8a403bcdb2c
vit_medium_patch16_reg1_gap_256.sbb_in1k - eb3dbf553b4a00fd5ab09839511b3a8367506d17212c356fd7a94cfe5d58f3cb
vit_medium_patch16_rope_reg1_gap_256.sbb_in1k - 9b2bed38a994cdff6e826664f811820a09a5923f9258b7e922a96360588952ae
vit_mediumd_patch16_rope_reg1_gap_256.sbb_in1k - 31b41974f99bb4a29d84134af0d2c0517ed79b39725876a72f8c33bd7ee6394b
vit_relpos_base_patch16_224.sw_in1k - ddcceecc3104abf690ca463f1300f2d868c620cf8e267c2ac95f1991f4540a15
vit_relpos_medium_patch16_224.sw_in1k - 6b31fdc9062891d31515dfff8a8a00722955658abc0fc8e7f73fe9b694cdc5fb
"""

JOBS = [line.split() for line in TABLE.strip().splitlines()]
assert len(JOBS) == 17

PINS = {
    "production.py": "33453486705f9953db9aac6ad1394eb8059abfc92da1ca897040105515ba6ac5",
    "naver_operator.py": "e96122639ed8fe8c39dd19a3bfe48f8838456f8920a7c68a389e7b5e6a3aabfb",
    "new_operator_source.py": "3df4166ac777e89d3a57c838d8139be90aff6f054670f37443953cef9c0ab76f",
    "numerics.py": "c41ae6315c8cdaac194639efd46435e59135e8b561fce55f9697dcbcb3be7a26",
    "stages.py": "d64ef08f9b0a3369980b49f1383078cade4c16336476bcb97c2c7f69ea37e95e",
    "trace_engine.py": "f7270901e6429955d1c4c7e8156cac5db7333d921f634c48511dfae5ff70a1a0",
    "policy.py": "f2b6cd41cd4c36530cb2cf9ab2256ee781a753faa2775a6afd105d0de31ac729",
    "output/candidate.json": "252d62b5c153ca2a604bd65a509d7a318619e181d25f7539dcfeb17e6a165ecd",
    "E4_candidate_v1.json": "1b4566b8ed3b712a7326b15f574d399b1f090dd8f0585daa08fc377e7954d3ae"
}

FILES = (
    "01_early.json",
    "02_B.json",
    "03_reference.json",
    "result.json"
)

SKIP = {
    "seconds",
    "peak_bytes",
    "incremental_peak_bytes",
    "previous",
    "receipts"
}

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()

def read(p):
    return json.loads(Path(p).read_text())

def save(p, obj):
    tmp = p.with_name(p.name + "." + str(os.getpid()) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.chmod(0o664)
    tmp.replace(p)

def compare(a, b, path, r):
    if isinstance(a, dict) and isinstance(b, dict):
        ka, kb = set(a) - SKIP, set(b) - SKIP

        if ka != kb:
            r["mismatches"].append(
                [path, "keys", sorted(ka), sorted(kb)]
            )

        for k in sorted(ka & kb):
            compare(a[k], b[k], path + "/" + k, r)

    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            r["mismatches"].append(
                [path, "length", len(a), len(b)]
            )

        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, path + "/" + str(i), r)

    elif type(a) is float and type(b) is float:
        assert math.isfinite(a) and math.isfinite(b)

        d = abs(a - b)
        tol = 1e-9 + 1e-6 * abs(b)

        r["numeric_values"] += 1
        r["exact_values"] += int(a == b)

        r["max_abs_error"] = max(
            r["max_abs_error"], d
        )

        r["max_error_over_tolerance"] = max(
            r["max_error_over_tolerance"], d / tol
        )

        if d > tol:
            r["mismatches"].append([path, a, b])

    elif type(a) is not type(b) or a != b:
        r["mismatches"].append([path, a, b])

def selected(extra):
    keys = {
        (i, metric)
        for i in (0, 64, 511, 1023)
        for metric in ("raw", "centered")
    }

    if extra != "-":
        i, metric = extra.split(":")
        keys.add((int(i), metric))

    return sorted(keys)

assert sum(len(selected(j[1])) for j in JOBS) == 139

def worker(model):
    j = next(i for i, row in enumerate(JOBS) if row[0] == model)
    _, extra, expected = JOBS[j]

    base = (
        "DECOUPLING_E4_Progressive_v1"
        if j < 6 else
        "DECOUPLING_E4_Known11_Progressive_v1"
    )

    code = ROOT / base
    oldroot = ROOT / (base + "_results") / model / "E4" / model
    keys = selected(extra)

    r = dict(
        model=model,
        expected_cases=len(keys),
        completed_cases=0,
        numeric_values=0,
        exact_values=0,
        max_abs_error=0.0,
        max_error_over_tolerance=0.0,
        historical_review=0,
        reproduced_review=0,
        mismatches=[],
        cases=[]
    )

    try:
        for name, h in PINS.items():
            assert sha(code / name) == h, name

        digest = hashlib.sha256(
            "".join(
                sha(oldroot / f"{i:04d}_{m}" / "result.json")
                for i, m in keys
            ).encode()
        ).hexdigest()

        assert digest == expected, "Historical digest mismatch"

        sys.path.insert(0, str(code))
        import production as P
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

        assert torch.cuda.is_available()

        r["gpu"] = torch.cuda.get_device_name(0)
        r["torch"] = str(torch.__version__)

        mpins = P.pins(ROOT, model)
        rows, manifest = P.rows(ROOT, "E4")

        for i, metric in keys:
            old = oldroot / f"{i:04d}_{metric}"
            ref = read(old / "result.json")

            assert ref["pins"] == mpins
            assert ref["manifest"] == manifest

            for name, h in ref["receipts"].items():
                assert sha(old / name) == h

        print("IDENTITY PASS", model, flush=True)

        ctx = P.setup(ROOT, model)

        for i, metric in keys:
            old = oldroot / f"{i:04d}_{metric}"
            ref = read(old / "result.json")

            P.case(
                ROOT, OUT / "cases",
                "E4", model, i, metric,
                ctx, rows, manifest, mpins
            )

            new = OUT / "cases" / model / f"{i:04d}_{metric}"
            result = read(new / "result.json")

            for name, h in result["receipts"].items():
                assert sha(new / name) == h

            before = len(r["mismatches"])
            n0 = r["numeric_values"]

            for name in FILES:
                compare(
                    read(new / name),
                    read(old / name),
                    f"{i}/{metric}/{name}", r
                )

            assert r["numeric_values"] > n0

            if ref["status"] == "REVIEW":
                r["historical_review"] += 1

                if result["status"] == "REVIEW":
                    r["reproduced_review"] += 1

            r["cases"].append(dict(
                index=i,
                metric=metric,
                historical_status=ref["status"],
                replay_status=result["status"],
                reference_sha256=sha(old / "result.json"),
                replay_sha256=sha(new / "result.json"),
                comparison_pass=len(r["mismatches"]) == before
            ))

            r["completed_cases"] += 1

        assert r["completed_cases"] == r["expected_cases"]

        r["status"] = (
            "PASS" if not r["mismatches"] else "REVIEW"
        )

    except Exception:
        r["status"] = "BLOCKED"
        r["error"] = traceback.format_exc()
        print(r["error"], flush=True)

    save(OUT / "reports" / (model + ".json"), r)

    print(
        "FINAL", model, r["status"],
        "cases", r["completed_cases"],
        "numeric", r["numeric_values"],
        "exact", r["exact_values"],
        flush=True
    )

def schedule():
    for model, _, _ in JOBS:
        dest = OUT / "reports" / (model + ".json")
        lock = OUT / "locks" / (model + ".lock")

        with lock.open("a+") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue

            if dest.exists():
                continue

            print("START", model, flush=True)

            rc = subprocess.call([
                sys.executable, "-B", "-u",
                __file__, "worker", model
            ])

            if rc and not dest.exists():
                save(dest, dict(
                    model=model,
                    status="BLOCKED",
                    exit_code=rc
                ))

    print("LOCAL QUEUE FINISHED", flush=True)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(sys.argv[2])
    else:
        schedule()
