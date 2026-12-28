# Recovered ablation feature definition and reference summaries

Two subsequently supplied numerical summary CSVs are preserved byte-identically in `reference/`. They contain 39 selector rows (13 feature sets across three panels) and 39 ordering-rule rows. The original source `../../source_replay/analysis/midray.py` has now been supplied and independently confirms the three-feature definition below for its eleven-variant ablation. The original 21-feature matrix supplies a three-feature interpretation that reproduces the reference values at their displayed precision:

1. `log10(max(abs(P0), 1e-15))`;
2. `log10(max(abs(L(1/2) - L(0)), 1e-15)) - log10(max(abs(P0), 1e-15))`;
3. indicator `L(1/2) * P0 < 0`.

Here `L(t)` is the slope contrast and `P0` is the local GGN prediction. These are zero-based columns 0, 16 and 17 of the preserved full feature matrix. The earlier independent interpretation (0, 2, 16) omitted sign disagreement and remains archived as an unsuccessful exploratory refit; it is not the recovered selector. The variant labeled `only t=1/2` in the supplied summary includes the six clean-point features and five midpoint features, as established by the matching reconstruction.

The 13-feature no-Hessian variant uses the four clean non-Hessian features and the three non-Hessian features from each of the three additional positions. The seven-feature variant retains only the clean and midpoint non-Hessian features.

Run from the repository root after installing the presentation dependencies:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B analysis/presentation/recover_ablation.py --out /path/to/new/output
```

All model standardization, fitting and 80th-percentile cutoff selection use the same 5,615 resolved training comparisons (256 images). No held-out target is used for training or cutoff selection. The feature interpretation was reconstructed retrospectively from the supplied summaries and the existing feature matrix; this is not a newly preregistered result or proof of the exact historical source implementation. The script generates 65 panel/variant evaluations (13 variants across five panels). All 312 scalar checks against the supplied ablation summaries and all 156 count/point-estimate checks against the supplied rule summaries pass. Derived JVP/HVP counts are descriptive in the supplied summaries, not newly timed or instrumented here. The historical confidence intervals in `rules_all_panels.csv` are preserved but are not claimed to be independently reproduced. The independent paired-bootstrap intervals for the three-feature contrast use 1,000 shared-image draws, seed 20261227; the historical RNG sequence is not established.

`results/` contains unrounded metrics, refitted coefficients/scaling/cutoffs, full crosschecks, independent bootstrap intervals, and a JSON summary. Earlier exploratory outputs have been retained without alteration.
