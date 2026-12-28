# Predictive ranges, selector diagnostics and complete risk–coverage curves

Run from the repository root with the presentation requirements installed:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B analysis/presentation/finish_statistics.py --out derived/statistics
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B analysis/presentation/selector_statistics.py --out derived/statistics
```

The scripts use archived per-image records, shared image clusters, the original frozen parameter file and the 5,615 resolved training comparisons. No GPU, documents or external inputs are needed for this analysis. Earlier results are preserved.

- `forecast_predictive.csv`: six independent normal predictive intervals for a new 1,024-image sample, combining independent estimation and future sampling variance by a ratio delta method. All six observed outcomes are inside these ranges. This is not an exact recovery of the historical predictive-range algorithm.
- `ablation_paired_bootstrap.csv`: eleven feature variants evaluated on each of four held-out panels; 1,000 paired bootstrap draws per panel, seed 20261227. The shared oracle area cancels in paired E-AURC differences. Resampling repeats the ranked cases according to image multiplicity; fitted models are not re-estimated on held-out images. Ten feature sets reproduce their original operating-point counts. The three-feature margin and slope-change interpretation is exploratory and does not recover the historical three-feature ablation; the exact original feature definition is now available in `../../source_replay/analysis/midray.py`. Two additional E-AURC differences vary by one displayed decimal unit. Historical bootstrap draws are not recovered.
- `selector_intervals.csv`, `selector_overlap.csv`, `selector_contrasts.csv`: frozen selector and slope-agreement comparisons, paired image bootstrap intervals (10,000 draws), and fixed-rank mask contrasts. The 97.5% levels are used for the development-panel frozen-cutoff contrast and integrated-prediction comparison. Fixed-rank masks are not re-ranked inside bootstrap draws.
- `integrated_selector_operating_points.csv`: four original frozen selectors for the integrated GGN ordering, restricted to 12,111 resolved comparisons.
- `complete_risk_coverage.csv`, `check_operating_points.csv`, `figure_5.png`, `figure_S2.png`: reconstructed risk–coverage plots including the reject-only mathematical lower bound, pooled and per-checkpoint coverage, the clean-slope curvature score, the own-DeiT-B subset, and the fixed-check operating points. The shaded area marks nominal coverage/risk thresholds; the formal criterion also requires the one-sided upper confidence bound to be below 2%. Plot styling is independent of historical figures.

The unresolved adaptive E3 node gap and other previously documented provenance limitations remain. These calculations do not replace original statistical programs or guarantee exact recovery of all archived confidence limits.

Update: the three-feature interpretation used in the archived ablation output is superseded by the separately verified reconstruction under `../recovered_ablation/`. The earlier exploratory output is retained; use the new refit and independent intervals for the recovered feature definition.
