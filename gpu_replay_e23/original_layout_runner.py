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
OUT = ROOT / "FR_GPU_Replay_E23_Full_v1"

E2 = ROOT / "DECOUPLING_P42_E2_Frozen_11Checkpoint_v1"
E3 = ROOT / "DECOUPLING_P4_1_Prospective_E3_v1"
BR = ROOT / "DECOUPLING_P43_E2_Bridge_v1"
G2 = ROOT / "DECOUPLING_P43_E2_Group2_Pilot_v1_1"
HF = ROOT / "DECOUPLING_P43_E2_DINO_APE_HeadFix_v1"
BRES = ROOT / "DECOUPLING_P43_E2_RESULTS_v1"

NUM = "c41ae6315c8cdaac194639efd46435e59135e8b561fce55f9697dcbcb3be7a26"

TABLE = """
N beit_base_patch16_224.in22k_ft_in22k_in1k 9f40229e18e030d116564c2667cdeb9aa78ed36c4847292713d1b53df98882bc
N beitv2_base_patch16_224.in1k_ft_in1k fab0294395fae7d2400cccf85db21e6813cbe1e47a531fb8b3edc24956be807d
N swinv2_tiny_window8_256.ms_in1k 253ce45607cd11468e560da77bcf93dc32bc4878f839f1cf4ef19267c50a7973
N vit_base_patch16_rope_reg1_gap_256.sbb_in1k 4382e999d8607a0718c982f70cdde7fa00c1aeb0ba650a65a69fb368a2551805
N vit_betwixt_patch16_reg4_gap_256.sbb_in1k 2c49cf5f6bc2cc7181b4b2859e3544f29843f4e1e490455216111715506a926c
N vit_betwixt_patch16_rope_reg4_gap_256.sbb_in1k 722329fd6b9300584e51f8050bd2036f93a02e24b2f0c90db3a4e1fd7d7d048a
N vit_medium_patch16_reg1_gap_256.sbb_in1k 4442c1c93df4ff2da0f1b8798e33991d57e809a97a5af2c5db215e806931a9c0
N vit_medium_patch16_rope_reg1_gap_256.sbb_in1k 2114770991dbd97dbeef8ac909e9bd7240c147e130780db1a73d3bf3318eb01d
N vit_mediumd_patch16_rope_reg1_gap_256.sbb_in1k 5976e8eeacd015a30047e268c86a554c274e4457cd7080d9cb74beb3b1629b9f
N vit_relpos_base_patch16_224.sw_in1k a0e9f34ced1cc785e86e7ebe0397dda40ccb5d175bbd1c40fa588e9984091b38
N vit_relpos_medium_patch16_224.sw_in1k 8cfbd03d18aa3d00804c24bfa99441cf72db09f89ff63feb9d84dfcb20dc611e
B augreg 1df4526f391b52711260587e1cae722c6fadbe05d50b4a22c42f22fe84956561
B deit 4115546915e32392eefe765a1d89b1ede0b1bca31fc9a2689d368640605d8894
B dino_alibi d951c53be094433b574c5241b129b2af12763fb0bea57a967a79033de76ceb0b
B dino_ape bb41dfef65a8f0619b9289c0264a7b822d4e954a9f4b2ccf6ce8cf4273b492f8
B moco_base e3b4689a12f25cc72b2ec86b306486ca0c84c9c51e1c65bd0d0d2f70d9231438
B swin 3c46e7adb74aece2cf35c689ad8d58c65188c39f0c4ca2a11847d96f77d7cbbc
"""

JOBS = [s.split() for s in TABLE.strip().splitlines()]
assert len(JOBS) == 17

KEYS = [
    (i, metric)
    for i in (0, 511)
    for metric in ("raw", "centered")
]

NODES = (0., .25, .5, .75, 1.)
FIELDS = ("CE", "grad", "G", "R_HVP", "H")

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def pin(p, h):
    assert sha(p) == h, ("SHA mismatch", str(p))

def read(p):
    return json.loads(Path(p).read_text())

def save(p, obj):
    tmp = p.with_name(p.name + "." + str(os.getpid()) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.chmod(0o664)
    tmp.replace(p)

def references(folder):
    refs = []

    for i, metric in KEYS:
        name = f"{i:04d}_{metric}.json"
        p = folder / name

        if not p.is_file():
            p = folder / ".legacy_staging" / name

        refs.append((i, metric, p, read(p)))

    h = digest("".join(sha(p) for i, m, p, z in refs))

    return refs, h

def compare(new, old, tag, r):
    for k in FIELDS:
        a, b = float(new[k]), float(old[k])

        assert math.isfinite(a) and math.isfinite(b)

        d = abs(a-b)
        tol = 1e-9 + 1e-6*abs(b)

        r["numeric_values"] += 1
        r["exact_values"] += int(a == b)

        r["max_abs_error"] = max(
            r["max_abs_error"], d
        )

        r["max_error_over_tolerance"] = max(
            r["max_error_over_tolerance"], d/tol
        )

        if d > tol:
            r["mismatches"].append(
                [tag, k, a, b, d, tol]
            )

def measure_panel(panel, refs, rows, call, tf, data,
                  vectors, N, r):
    import torch
    from PIL import Image

    for i, metric, p, old in refs:
        row = rows[i]

        assert old["path"] == row["path"]
        assert old["metric"] == metric

        with Image.open(data / row["path"]) as im:
            x = tf(im.convert("RGB")).unsqueeze(0).cuda().double()

        y = torch.tensor([int(row["label"])], device="cuda")

        case = dict(
            panel=panel,
            index=i,
            metric=metric,
            reference_sha256=sha(p),
            historical_status=old["status"],
            measurements=[]
        )

        n0 = r["numeric_values"]

        for j, ray in enumerate(("S1", "Full")):
            v = vectors[ray+"_"+metric]

            def f(t):
                return call(t*v, x)

            ref = {
                n["t"]: n
                for n in old["reference"][j]["nodes"]
            }

            for t in NODES:
                z = N.measure(f, y, t, x.device)

                compare(
                    z, ref[t],
                    f"{panel}/{i}/{metric}/{ray}/{t}", r
                )

                case["measurements"].append(
                    dict(ray=ray, t=t, values=z)
                )

        assert r["numeric_values"] - n0 == 50

        r["cases"].append(case)
        r["completed_cases"] += 1

        print(
            "MEASURED", panel, i, metric,
            "exact", r["exact_values"],
            "/", r["numeric_values"],
            flush=True
        )

def naver(name, expected, held, r):
    pin(E2/"evaluate_e2.py",
        "a1204a3efeec11411574140b978f27072345ee0469af369c56e419ed1b8a97b3")

    pin(E3/"evaluate_shard_v13.py",
        "f015ebeaa672db055e0d4981fd8e5aebed53d735cb2281685c255086f31661ec")

    pin(E2/"numerics.py", NUM)
    pin(E3/"numerics.py", NUM)

    r2, h2 = references(E2/"results"/name/"full")
    r3, h3 = references(E3/"results"/name/"full")

    assert digest(h2+h3) == expected, "Historical digest mismatch"

    pins = r2[0][3]["pins"]

    assert all(
        z["pins"] == pins
        for i, m, p, z in r2+r3
    )

    folder = (
        "P4R_Continuation"
        if name in (
            "vit_mediumd_patch16_rope_reg1_gap_256.sbb_in1k",
            "vit_betwixt_patch16_rope_reg4_gap_256.sbb_in1k"
        )
        else "DECOUPLING_P4_NIGHT_v2"
    )

    src = ROOT/folder/"results"/name

    for k, h in pins.items():
        pin(src/(k+".pt"), h)

    sys.path.insert(0, str(E2))
    import evaluate_e2 as P
    import torch

    print("IDENTITY PASS", name, flush=True)

    m, op, tf, data, ce, rho, zero = P.setup(name, src)
    del data, ce, rho, zero

    r["source_identity"] = read(src/"identity.json")

    m.double()

    vectors = {
        k: torch.load(
            src/(k+".pt"),
            map_location="cuda",
            weights_only=True
        )["vector"].double()
        for k in (
            "S1_raw", "Full_raw",
            "S1_centered", "Full_centered"
        )
    }

    measure_panel(
        "E2-11", r2, held["E2"], op.f, tf,
        P.I.DATA, vectors, P.N, r
    )

    measure_panel(
        "E3-11", r3, held["E3"], op.f, tf,
        P.I.DATA, vectors, P.N, r
    )

def bridge(name, expected, held, r):
    pin(BR/"numerics.py", NUM)

    pin(BR/"worker.py",
        "c1b1bfb03d8d76a2fadf0b8dab9295261c976ee850deb004193271f8d5d832c4")

    pin(BR/"nr/backend.py",
        "c97092e6df09f2538cd8e46dad64fd483dea0fa45d7936317bca80004361d3f4")

    pin(BR/"nr/geometry.py",
        "edcd8cd1c4e4d3a770eeddaae8f155938ed7b495d1b6712078ec98db94238366")

    pin(BR/"sa/backend.py",
        "6f81376096b2eb06acc5c6b7e5ad22052b1754d160463662d600019ba4219d62")

    refs, h = references(BRES/name/"full")
    assert h == expected, "Historical digest mismatch"

    runtime = ROOT/"G1K2_NR_PILOT_v1/runtime_new"

    sys.path.insert(0, str(runtime))
    sys.path.insert(0, str(BR))

    import torch
    import worker as W
    import numerics as N

    torch.manual_seed(331)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    if name == "dino_ape":
        pin(HF/"worker_dino_ape_headfix.py",
            "3469206d96c8a63aced7ae45c302ce01a6f91e909f8fcac2ed5af53d26a9de89")

        sys.path.insert(0, str(HF))
        import worker_dino_ape_headfix as D
        D.check_source()
        model = D.DinoModel(name)

    elif name == "dino_alibi":
        pin(G2/"worker_group2.py",
            "a1d1613abd418cf20c45f73500845b03a4e3344a8f4dec7ccfd804ea16a65678")

        sys.path.insert(0, str(G2))
        import worker_group2 as D
        D.check_source()
        model = D.DinoModel(name)

    else:
        model = W.Model(name)

    cal = read(model.out/"calibration.json")

    assert cal["status"] == "PASS"
    assert cal["pins"] == model.pin

    for i, metric, p, z in refs:
        assert z["pins"] == model.pin
        assert z["vector_hashes"] == cal["vector_hashes"]
        assert z["calibration_sha"] == sha(
            model.out/"calibration.json"
        )

    vectors = {}

    for k, h in cal["vector_hashes"].items():
        p = model.out/(k+".pt")
        pin(p, h)

        vectors[k] = torch.load(
            p, map_location="cuda", weights_only=True
        ).double()

    assert set(vectors) == {
        "S1_raw", "S1_centered",
        "Full_raw", "Full_centered"
    }

    model.model.double()
    model.zero = model.zero.double()

    r["source_identity"] = model.pin

    print("IDENTITY PASS", name, flush=True)

    measure_panel(
        "E2-6", refs, held["E2"], model.call,
        model.tf, W.DATA, vectors, N, r
    )

def worker(kind, name, expected):
    r = dict(
        model=name,
        family=kind,
        expected_cases=8 if kind=="N" else 4,
        completed_cases=0,
        numeric_values=0,
        exact_values=0,
        max_abs_error=0.,
        max_error_over_tolerance=0.,
        mismatches=[],
        cases=[]
    )

    try:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

        assert torch.cuda.is_available()

        r["gpu"] = torch.cuda.get_device_name(0)
        r["torch"] = str(torch.__version__)

        held = ROOT/"DECOUPLING_P3_6_v1/heldout.json"

        pin(held,
            "c980da128692ab08cbacad92fc33faa743ea75ecef81d20ee5d938cf51c81e3d")

        held = read(held)

        if kind == "N":
            naver(name, expected, held, r)
        else:
            bridge(name, expected, held, r)

        assert r["completed_cases"] == r["expected_cases"]
        assert r["numeric_values"] == 50*r["expected_cases"]

        r["status"] = (
            "PASS" if not r["mismatches"] else "REVIEW"
        )

    except Exception:
        r["status"] = "BLOCKED"
        r["error"] = traceback.format_exc()
        print(r["error"], flush=True)

    save(OUT/"reports"/(name+".json"), r)

    print(
        "FINAL", name, r["status"],
        "cases", r["completed_cases"],
        "exact", r["exact_values"],
        "/", r["numeric_values"],
        flush=True
    )

def schedule():
    for kind, name, expected in JOBS:
        dest = OUT/"reports"/(name+".json")

        with (OUT/"locks"/(name+".lock")).open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue

            if dest.exists():
                continue

            print("START", kind, name, flush=True)

            rc = subprocess.call([
                sys.executable, "-B", "-u", __file__,
                "worker", kind, name, expected
            ])

            if rc and not dest.exists():
                save(dest, dict(
                    model=name,
                    status="BLOCKED",
                    exit_code=rc
                ))

    print("LOCAL QUEUE FINISHED", flush=True)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(*sys.argv[2:])
    else:
        schedule()
