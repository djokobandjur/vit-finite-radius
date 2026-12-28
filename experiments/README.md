# Finite-radius experiments — recovered experiment core v0.1

This directory contains the recovered experiment core; see the root `REPRODUCIBILITY.md` for the integrated scope. It complements the separate CPU result-replay package. It contains recovered experiment implementations, exact source identities, and CPU tests. It does not contain ImageNet images or model weights. It is not a replacement for the original experiment records.

## What is included

- E2/E3: recovered frozen numerical reference (`numerics.py`), evaluators, held-out manifest, and shared positional operator sources.
- E4: separate New6 and Known11 stage drivers, policy, early predictor and reference integration sources, and the original candidate files.
- E5-A: production driver, scoring, analysis, and dataset manifest. The exact `measure.py` and `samples.json` of its preflight dependency were recovered independently. The remaining exact preflight files are recovered from the external archive identified in `../registry/recovered_runtime_sources.json`.
- E6: pilot v1.1, full quarter-amplitude production, and fixed-ray amplitude follow-up source subsets, including original numerical operations, restart/checkpoint logic, calibration, data lists, and frozen analysis.
- `source_registry.json`: original archive, member name, original SHA-256, included SHA-256, and type of modification for each recovered file.
- `external_inputs.json` and `local_only_sources.json`: exact required external files and known legacy dependencies. Local-only files are not part of the public-facing source tree.
- `e5a_preflight_receipts.json`: numeric extracts from original archived preflight records (not newly executed preflight).

## Changes and version isolation

Unchanged recovered files remain byte identical. Path bindings were replaced with environment variables in selected drivers; selected weight-space stage functions bind devices to the perturbation tensor, so the same functions can be tested on CPU. No numerical thresholds, PGD horizons, calibration rules, data splits, estimands, or scoring decisions were intentionally changed. Modified files have distinct SHA-256 identities and must not be used to resume original checkpoints or old result directories. Original byte-pinned DINO code is kept external; its digest check is not bypassed.

## CPU checks

Use Python and PyTorch with FP64 autodiff support, NumPy, and SciPy. The local tests were run with PyTorch 2.10.0+cpu. The original experimental environment was different; these tests are not a new GPU reproduction. For example:

```bash
python run_checks.py --only 'staged test' --report /tmp/stage_checks.json
python run_checks.py --only 'dense reference' --report /tmp/reference_checks.json
python run_checks.py --only 'E5-A local' --report /tmp/e5a_checks.json
python run_checks.py --only 'E6 synthetic full workflow' --report /tmp/e6_flow.json
python run_checks.py --only 'E6 pilot regression' --report /tmp/regression.json
```

`validation.json` records the checks observed in the current integration session. The synthetic E6 test runs the recovered spectral/radius/PGD/calibration functions through both groups on a tiny nonlinear model with 1,000 output classes, compares its matrix-free GGN with an independently assembled dense Jacobian covariance, and audits the calibrated path slopes. It uses synthetic inputs and does not measure classification performance or benchmark latency. The CPU stage tests do not invoke CUDA timing functions. The E5-A `--local` test deliberately skips the unavailable external source checks.

## Isolated local staging

```bash
python prepare_local.py --workspace /path/to/new/local/workspace --archives /path/to/original/archives
```

The staging utility checks included-file hashes, refuses to overwrite a different existing file, and can recover the specified exact historical files from local source archives. Those original historical files can retain machine-specific paths and must remain outside the shareable repository. This command does **not** launch GPU jobs or assert GPU readiness.

For later runtime validation, configure `FR_EXPERIMENT_ROOT`, `FR_IMAGENET_VAL`, `FR_PUBLIC_MODELS`, `FR_LEGACY_NOTEBOOKS`, and `FR_LEGACY_STORAGE` to actual local locations. Some legacy dependencies still expect their original relative hierarchy. The `external_inputs.json` registry distinguishes dependencies from included files; listing a dependency is not proof that its runtime is complete.

## GPU reproduction

See `../portable/README.md` for staging and model binding, and `../REPRODUCIBILITY.md` for integrated dependencies and scope. The original source identities and CPU test outcomes remain unchanged.
