# Numerical tables and figure generation

This directory contains numerical reconstructions from archived experimental records, not new GPU evaluations. The supplied outputs were generated locally with Python, NumPy, pandas, SciPy, scikit-learn and Matplotlib. No document inputs are required. The original case records, unresolved cases and audit failures remain unchanged.

## Run

From the repository root, install the requirements in a Python 3.11+ environment and use a fresh output directory. A CPU PyTorch installation is needed for tensor norms only.

```sh
python -m pip install -r analysis/presentation/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B analysis/presentation/generate.py --out derived
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B analysis/presentation/extended.py --out derived
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B analysis/presentation/calibration.py --out derived
```

`results/` contains 43 numerical CSV outputs, two frozen weight-space JSON results and nine PNG reconstructions. CSV files contain unrounded numerical estimates. Plot geometry, fonts, labels and layout are new, and some plots contain only the core curves. The extraction step is not required for this run: all five derived node files are bundled under `data/`. To recover them from original result archives, use `extract_nodes.py --panel PANEL --archives DIRECTORY --out DIRECTORY`, with one of E2_6, E2_11, E3_11, E4_6, E4_11. The split E3 archive is also supported. Source record digests are included; E4 B receipts and selected numerical contrasts are checked during extraction. E4 uses available early and midpoint measurements rather than an invented dense grid.

## Scope

- 63,488 original E2/E3/E4 paired records for node extraction; 36,864 E5 pairs from 18,432 archived cases; 98,304 formal weight-space pairs at quarter and full targets. The half-target descriptive data remain in the earlier analysis collection.
- Ordering errors, shared-image bootstrap intervals, reliability checks, per-checkpoint and leave-one-out estimates, shortened rays, calibration changes, second-order steps, and residual analysis.
- Mechanistic contrasts and path summaries from the previously extracted records. The path integrals are not newly evaluated by these scripts.
- Frozen E4 selector parameters are applied unchanged, with all 139,264 stored scores reproduced within 5.56e-16 and identical keep flags. Additional refits use only the archived training partition (5,615 resolved training comparisons); these are independent implementations, not the original fitting program.
- The original available weight-space statistical program is run against its archived inputs and its JSON results are required to equal the preserved reference outputs. Other bootstrap calculations are independent, with 10,000 shared-image multinomial draws and seed 20261227. Do not interpret last-digit differences as exact recovery of the historical random draws.
- The 92 positional vector norms are recomputed in double precision after matching the original file hashes.

## Limits

See `../../REPRODUCIBILITY.md` for the consolidated scope and limitations. Figure 1 uses the upper median of 58 eligible cases; `example_identity.csv` records the selection. Reconstructed figure styling is independent of the original. The completed risk–coverage curves, development and held-out results, and recovered ablation variants are documented under `completion_results/`, `followup/` and `recovered_ablation/` respectively.

The original source presentation and locked analyses are now available in `../source_replay/`; the programs in this directory remain independent reconstructions.
