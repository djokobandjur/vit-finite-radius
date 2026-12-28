import sys
import os
import json
import math
import hashlib
import shutil
import tarfile
import tempfile
import subprocess
from pathlib import Path

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(p):
    return json.loads(Path(p).read_text())

def pin(p, h):
    assert sha(p) == h, ("SHA mismatch", str(p))

def copy(src, dst, h):
    pin(src, h)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    pin(dst, h)

def copy_set(src, dst, pins):
    for name, h in pins.items():
        copy(src/name, dst/name, h)

def save(p, obj):
    p.write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n"
    )

def stats(panel):
    return dict(
        panel=panel,
        numeric_values=0,
        exact_values=0,
        max_abs_error=0.,
        mismatches=[]
    )

def compare(a, b, tag, r):
    skip = {
        "seconds", "peak_bytes",
        "incremental_peak_bytes",
        "previous", "receipts"
    }

    if isinstance(a, dict) and isinstance(b, dict):
        ka, kb = set(a)-skip, set(b)-skip
        if ka != kb:
            r["mismatches"].append(
                [tag, "keys", sorted(ka), sorted(kb)]
            )
        for k in sorted(ka & kb):
            compare(a[k], b[k], tag+"/"+k, r)

    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            r["mismatches"].append([tag, "length"])
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, tag+"/"+str(i), r)

    elif type(a) is float and type(b) is float:
        assert math.isfinite(a) and math.isfinite(b)
        d = abs(a-b)
        r["numeric_values"] += 1
        r["exact_values"] += int(a == b)
        r["max_abs_error"] = max(r["max_abs_error"], d)
        if d > 1e-9 + 1e-6*abs(b):
            r["mismatches"].append([tag, a, b])

    elif type(a) is not type(b) or a != b:
        r["mismatches"].append([tag, a, b])

def finish(W, r, expected):
    import torch
    import timm

    assert r["numeric_values"] == expected

    r.update(
        status="PASS" if not r["mismatches"] else "REVIEW",
        torch=str(torch.__version__),
        timm=timm.__version__,
        gpu=torch.cuda.get_device_name(0)
    )

    save(W/(r["panel"]+"_comparison.json"), r)

    print("========== FINAL", r["panel"], "==========")
    print(json.dumps(r, indent=2), flush=True)

def stage_runtime(ROOT, W):
    archive = ROOT/"FR_Runtime_Dependencies.tar.gz"

    pin(archive,
        "3c4ccbb31cd78b25a9710553ef70527065b72712a57989012440c591cbbb1c3a")

    aliases = {
        "timm_1_0_19":
            W/"DECOUPLING_P6_runtime_v0_2/timm_1_0_19",
        "timm_1_0_22":
            W/"G1K2_NR_PILOT_v1/runtime_new"
    }

    counts = {k:0 for k in aliases}

    with tarfile.open(archive, "r:gz") as t:
        report = json.load(
            t.extractfile("collection_report.json")
        )
        expected = {r["file"]:r for r in report["files"]}

        for m in t.getmembers():
            if m.name not in expected:
                continue

            rel = Path(m.name)

            if rel.parts[0] not in aliases:
                continue

            assert m.isfile()
            assert not rel.is_absolute()
            assert ".." not in rel.parts

            b = t.extractfile(m).read()
            h = hashlib.sha256(b).hexdigest()

            assert h == expected[m.name]["sha256"]
            assert len(b) == expected[m.name]["bytes"]

            dst = aliases[rel.parts[0]].joinpath(
                *rel.parts[1:]
            )
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b)

            counts[rel.parts[0]] += 1

    assert counts == {
        "timm_1_0_19":303,
        "timm_1_0_22":494
    }

    print("RUNTIME PASS", counts, flush=True)

def e4(ROOT, W):
    model = "vit_small_patch16_224.augreg_in1k"
    base = "DECOUPLING_E4_Progressive_v1"
    C = W/base

    pins = {
        "production.py":
            "33453486705f9953db9aac6ad1394eb8059abfc92da1ca897040105515ba6ac5",
        "new_operator_source.py":
            "3df4166ac777e89d3a57c838d8139be90aff6f054670f37443953cef9c0ab76f",
        "numerics.py":
            "c41ae6315c8cdaac194639efd46435e59135e8b561fce55f9697dcbcb3be7a26",
        "stages.py":
            "d64ef08f9b0a3369980b49f1383078cade4c16336476bcb97c2c7f69ea37e95e",
        "trace_engine.py":
            "f7270901e6429955d1c4c7e8156cac5db7333d921f634c48511dfae5ff70a1a0",
        "policy.py":
            "f2b6cd41cd4c36530cb2cf9ab2256ee781a753faa2775a6afd105d0de31ac729",
        "output/candidate.json":
            "252d62b5c153ca2a604bd65a509d7a318619e181d25f7539dcfeb17e6a165ecd",
        "E4_candidate_v1.json":
            "1b4566b8ed3b712a7326b15f574d399b1f090dd8f0585daa08fc377e7954d3ae"
    }

    copy_set(ROOT/base, C, pins)

    rel = Path("DECOUPLING_P4_NIGHT_v2/inventory.py")

    copy(
        ROOT/rel, W/rel,
        "492143f4e9352a5804bacdb651c4b95c6d19308fa36b67f17c95fcbcec295d83"
    )

    rel = Path("DECOUPLING_P3_6_v1/heldout.json")

    copy(
        ROOT/rel, W/rel,
        "c980da128692ab08cbacad92fc33faa743ea75ecef81d20ee5d938cf51c81e3d"
    )

    old = (
        ROOT/(base+"_results")/model/"E4"/model/"0000_raw"
    )

    ref = W/"E4_reference"

    copy(
        old/"result.json", ref/"result.json",
        "710c012b18aec803ef5ece14c265f034add7462448fc9b796a4299e5fc066d4e"
    )

    reference = read(ref/"result.json")

    copy_set(old, ref, reference["receipts"])

    rel = Path("DECOUPLING_P6_E4_Batch05_results/slot1")

    for k, h in reference["pins"].items():
        name = k + (
            ".json" if k in ("identity","summary") else ".pt"
        )
        copy(ROOT/rel/name, W/rel/name, h)

    print("E4 SOURCE AND INPUTS PASS", flush=True)

    runtime = W/"DECOUPLING_P6_runtime_v0_2/timm_1_0_19"

    sys.path[:0] = [str(C), str(runtime)]

    import production as P
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    mpins = P.pins(W, model)
    assert mpins == reference["pins"]

    rows, manifest = P.rows(W, "E4")
    assert manifest == reference["manifest"]

    ctx = P.setup(W, model)

    import timm
    import inventory

    assert timm.__version__ == "1.0.19"
    assert Path(timm.__file__).resolve().is_relative_to(runtime)
    assert Path(P.__file__).resolve().is_relative_to(C)
    assert Path(inventory.__file__).resolve().is_relative_to(W)

    print("E4 RELOCATED IMPORTS PASS", flush=True)

    P.case(
        W, W/"E4_replay", "E4",
        model, 0, "raw",
        ctx, rows, manifest, mpins
    )

    new = W/"E4_replay"/model/"0000_raw"

    result = read(new/"result.json")

    for name, h in result["receipts"].items():
        pin(new/name, h)

    r = stats("E4")

    for name in (
        "01_early.json", "02_B.json",
        "03_reference.json", "result.json"
    ):
        compare(read(new/name), read(ref/name), name, r)

    finish(W, r, 153)

def e6(ROOT, W):
    model = "augreg_vit_small"
    group = "qkv"

    base = "DECOUPLING_E5B_Full_Production_v1.0"
    C = W/base

    pins = {
        "core.py":
            "e668345739150d4d089dcfad61724f8be0a409ca6e9961879f7d545b81fed5d8",
        "runtime.py":
            "1d209af264fbeea3aefd6f5f0dc1868f921016e65830a6c8a33fb37323b9518b",
        "evaluation.py":
            "1f531048e8bc52c67fae6c453e9326223bf6759b3cad4949a2a8dc99a0fbf542",
        "model_sources.py":
            "f465b999d4cd4968a4bb55d58f985562f2e1ac9d9709b658e66f9326b099310c",
        "run.py":
            "6f9f5bae1f4ffd59ebc067263b7a92f10253b369eb29e17dda053e819366352d",
        "tasks.py":
            "bfedb8da02aa63e7e456a2fe9f4a6cbe653dbe6fa53ba7927cf5b58ee99fdcab",
        "spec.json":
            "35b57c60dc9daafe35aadc9ceb8b9d8894947e1909a2b2d49bd1a3b86217c38a",
        "source/A_C_samples.json":
            "2118e1f6588131fd7a071e14d7967eee618469270c478eaf663764c3a54fd7a6",
        "source/E6_candidate_v1.json":
            "a39963511d087c3c45fe5036436c8efde77253d21c14cbebd5cc0df92d6e500d"
    }

    copy_set(ROOT/base, C, pins)

    source = (
        ROOT/(base+"_results")/"main"
        /"augreg_vit_small_qkv_factor0.25"
    )

    d = W/"E6_inputs"

    copy(
        source/"rays.json", d/"rays.json",
        "96e09c6dcdbe3818dab52c5b2a68e1feaffb9d6d81a67a7ed089235a635d390a"
    )

    rays = read(d/"rays.json")

    for k in ("S1","Full"):
        copy(source/(k+".pt"), d/(k+".pt"), rays["sha256"][k])

    references = {
        "layer":
            "a2216ee49f8558bee3f9b555e9e954ac93c1357d3968194cf244a8fb5ab2a874",
        "output":
            "30ba12825184d8eef36b748e6818874d1553961ac86dd680367a2ebfaa32b864"
    }

    for cal, h in references.items():
        copy(
            source/"cases"/f"0000_{cal}.json",
            W/"E6_reference"/f"{cal}.json", h
        )

    print("E6 SOURCE AND INPUTS PASS", flush=True)

    sys.path.insert(0, str(C))

    import core

    # Relocate the original module's in-memory path bindings.
    core.ROOT = W
    core.OUT = W/(base+"_results")

    import torch
    from runtime import load_model, build_space, Batches
    from evaluation import evaluate_pair
    from run import rows_for_stage, model_preflight

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    spec = read(C/"spec.json")
    man = read(C/"source/A_C_samples.json")

    rows = rows_for_stage("main", None, man)

    m, tf = load_model(model, spec["models"][model])

    import timm
    import runtime
    import evaluation
    import model_sources

    runtime_root = W/"G1K2_NR_PILOT_v1/runtime_new"

    assert timm.__version__ == "1.0.22"

    assert Path(timm.__file__).resolve().is_relative_to(
        runtime_root
    )

    for mod in (core, runtime, evaluation, model_sources):
        assert Path(mod.__file__).resolve().is_relative_to(C)

    print("E6 RELOCATED IMPORTS PASS", flush=True)

    A = Batches(man["splits"]["A"][:1], tf, batch=1)
    x, y = next(iter(A))

    with torch.no_grad():
        z = m(x).clone()

    expected = spec["models"][model]["groups"][group]

    op = build_space(m, group, expected)

    with torch.no_grad():
        assert torch.allclose(
            z, m(x), atol=1e-12, rtol=1e-12
        )

    model_preflight(op, m, tf, A, expected)

    st = dict(
        name=model,
        group=group,
        calibration=rays["calibration"]
    )

    for k in ("S1","Full"):
        v = torch.load(
            d/(k+".pt"),
            map_location="cpu",
            weights_only=True
        )

        assert v.dtype == torch.float64
        assert v.shape == (op.d,)
        assert torch.isfinite(v).all()
        assert abs(float(v.norm())-rays["R"]) <= 1e-8

        st[k] = v

    r = stats("E6")

    for cal in ("layer","output"):
        old = read(W/"E6_reference"/f"{cal}.json")

        assert old["identity"] == rays["spec_identity"]
        assert old["path"] == rows[0]["path"]

        new = evaluate_pair(
            op, tf, rows[0], st, cal, audit=True
        )

        compare(new, old["rows"], cal, r)

        save(W/f"E6_replay_{cal}.json", new)

        print("MEASURED E6", cal, flush=True)

    op.close()
    finish(W, r, 76)

def main():
    ROOT = Path.cwd().resolve()

    W = Path(tempfile.mkdtemp(
        prefix="FR_Portable_E46_", dir=ROOT
    ))

    print("WORKSPACE:", W, flush=True)

    stage_runtime(ROOT, W)

    script = W/"pilot.py"
    shutil.copyfile(__file__, script)

    for panel in ("E4","E6"):
        print("\n========== START", panel, "==========", flush=True)

        subprocess.run(
            [
                sys.executable, "-B", "-u",
                str(script), panel, str(ROOT), str(W)
            ],
            cwd=W,
            check=True
        )

    reports = [
        read(W/(p+"_comparison.json"))
        for p in ("E4","E6")
    ]

    summary = dict(
        status="PASS" if all(
            r["status"]=="PASS" for r in reports
        ) else "REVIEW",
        numeric_values=sum(r["numeric_values"] for r in reports),
        exact_values=sum(r["exact_values"] for r in reports),
        max_abs_error=max(r["max_abs_error"] for r in reports)
    )

    save(W/"summary.json", summary)

    print("\n========== PORTABLE FINAL ==========")
    print(json.dumps(summary, indent=2))
    print("REPORT:", W/"summary.json")

if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        panel, root, workspace = sys.argv[1:]
        function = {"E4":e4, "E6":e6}[panel]
        function(Path(root), Path(workspace))
