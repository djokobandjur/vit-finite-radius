# Finite-radius functional sensitivity in vision transformers

Research code and numerical records for finite-radius positional and weight-space perturbations. The study compares local geometric predictors with finite-radius loss-slope predictors and investigates ordering reliability, mechanistic path decomposition and computational cost.

## Quick start: final v5.18 numerical reproduction

Use Python 3.12 in a dedicated virtual environment. From the repository root:

```sh
python -m pip install -r analysis/final_v518/requirements-replay.txt
python reproduce.py --mode verify --out ../verification
python reproduce.py --mode final --out ../final-replay
```

Use new output directories outside the repository and never use Python -O.
See `analysis/final_v518/README.md` for scope and expected outputs.

## Earlier E2-E6 numerical reproduction

Use Python 3.11 or newer, without `-O`. For verification, no additional libraries are required. For analysis, create a virtual environment and install the pinned analysis requirements and an appropriate CPU PyTorch build (tested with 2.10.0+cpu).

```sh
python reproduce.py --mode verify --out ../verification
python -m pip install -r analysis/presentation/requirements.txt
python reproduce.py --mode locked --out ../locked-replay
python reproduce.py --mode all --out ../full-replay
```

The commands use the bundled numeric records, not model weights or image pixels. The output directory must not exist and must be outside the repository. `--mode locked` verifies the archive and executes the six original frozen statistical programs. `--mode analysis` runs the core independent CPU replay without the presentation layer. `--mode all` additionally runs the original frozen tests and independent presentation scripts. The original numerical presentation is also available in `analysis/source_replay/`, with separate workspace instructions. Each stage produces a separate log and a machine-readable report. File identities are protected against Git line-ending conversion by `.gitattributes`. `REPRODUCIBILITY.md` is the consolidated statement of scope and remaining limitations.

## Layout

| Path | Purpose |
|---|---|
| `analysis/` | Archived numerical records, original frozen programs in `source_replay/`, independent analysis programs, derived tables and figures |
| `experiments/` | Recovered experimental source, CPU tests and source provenance |
| `registry/` | Vector pins, model/runtime identities and E6 archive manifests |
| `inputs/positional/` | 92 original E2/E3/E4 calibrated positional vector files |
| `inputs/e5/` | 108 original primary E5 arrays |
| `gpu_replay_e23/`, `gpu_replay_e4/`, `gpu_replay/` | Targeted historical GPU replay evidence and independent stored-record checkers |
| `portable/` | Staging, model binding, runtime and external archive utilities |
| `extensions/e7_e8/` | E7 blockwise attribution, isolated GPU benchmark records, E8 real-edit measurements and numerical analysis |

## Numerical evidence

The bundled analysis covers 198,656 formal paired comparisons and 49,152 descriptive half-target weight comparisons, 22 development-loss paths and 4,352 paired timing observations. All 80 recorded development endpoint changes and 28 held-out contrasts are represented. The additional presentation layer includes selector statistics, 13 reconstructed ablation variants and risk–coverage plots.

The targeted GPU replay on the original system comprised 76 jobs, 975 paired cases and 53,375 scalar comparisons within numerical tolerance (53,295 exactly equal). Seven historical adverse numerical outcomes were reproduced. Three additional relocated runtime pilots matched 293 scalar values exactly; these are separate from the 76-job replay. These are targeted measurement checks, not new independent experimental panels.

## External inputs and execution

See `portable/README.md` for staging and model binding. `portable/model_sources.csv` links model identities to upstream source pages or identifies locally trained checkpoints; exact byte hashes remain mandatory. `portable/runtime_profiles.json` records historical software versions. `portable/UPSTREAM.md` lists upstream runtime sources. For E6, `registry/E6_Archives.sha256` identifies the 24 external archives. `portable/e6_archives.py` verifies selected or all archives and supports retrieval from GitHub Release v0.22. No image pixels or full model checkpoint files are bundled.

See `REPRODUCIBILITY.md` for the limits of numerical regeneration, exact historical code recovery, and fresh GPU execution, and `LICENSING.md` for licensing status.


## E7/E8 numerical replay

The integrated v0.22 distribution includes the E7 blockwise
attribution experiment and E8 real-edit numerical records.
See `extensions/e7_e8/README.md` for the separate replay
instructions.

E7 contains 24 model/group jobs covering 12 checkpoints,
two parameter groups, 1,024 images per job and four
perturbation rays per image. The archived records contain
98,304 rays, of which 97,958 have resolved numerical
references and 346 remain unresolved.

The isolated E7 GPU benchmark includes endpoint, clean
gradient, GGN, Hessian, m1, m2 and IG5 measurements,
with five synchronized repetitions after warmup.
No isolated dense-reference timing is available.

E8 contains 12,288 real-edit cases, including 11,914
resolved and 374 unresolved numerical references.
The numerical check has been replayed successfully.
The locked E8 statistical test was not executed during
package verification.

## Local verification

The integrated package was checked on Windows on
2026-12-28. All 19 E2-E6 CPU replay stages completed,
with the missing scikit-learn dependency installed
before resuming the interrupted presentation stage.
The E7 analysis and inference programs and the E8
numerical check completed in external workspaces.

All four distribution manifests passed after replay:
64,801 hash entries covering 45,914 unique files.
All 24 external E6 archives were independently rehashed
against the bundled archive manifest.

These checks do not constitute fresh GPU measurements
or independent hardware replication.


## Final v5.18 numerical replay (v0.23)
See `analysis/final_v518/README.md`. Run `python reproduce.py --mode final --out <new-external-directory>`. The legacy modes remain unchanged. The final snapshot preserves original E7/E8 plans, measurement code and frozen results; it does not claim fresh GPU replication. Manuscript-specific checks require the original private archive.

## Licensing

Original research code: MIT. Original research data, results and documentation: CC BY 4.0. See `LICENSING.md` for scope and third-party exclusions.
