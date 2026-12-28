# Finite-radius ordering: reproduction stage 1

This partial reproduction package provides derived per-comparison records for E2 (two cohorts), E3 (11 checkpoints), and E6 (12 checkpoints, QKV and MLP, three target sizes), normalized per-ray E6 analysis inputs, archive provenance, independent extraction code and the original fixed E6 statistical analysis. All computations here use stored numerical records; model weights and image pixels are not included. The other panels, registry and recovered experimental source are in sibling directories.

## Reproduce the E6 analysis from the included records

Install NumPy, pandas, SciPy and orjson. Run from the package root:

```sh
python analysis/e5b_analysis.py test data/weights/cases_0.25.csv.gz data/weights/rays_0.25.csv results/replayed_025.json
python analysis/e5b_analysis.py test data/weights/cases_1.csv.gz data/weights/rays_1.csv results/replayed_1.json
```

These are computational replays of the same existing results, not new independent tests. The half-target results are descriptive. The follow-up reuses the original directions: recorded vector hashes and image/model/calibration keys are identical across sizes. See the root input registry for the separate vector-byte checks. Two failed derivative controls are retained. The original frozen E6 analysis source is unchanged.

## Extract from the original result archives

`data/source_archives.json` gives SHA-256 and source names. Reassemble split E3 archives in numeric part order before extraction. The independent script accepts one original `.tar.gz` or uncompressed `.tar` and a destination. For E6, run separately on the base and follow-up archives into separate output directories. Example:

```sh
python analysis/recompute_orderings.py E2_6 /path/to/original.tar.gz extracted
```

`analysis/extract_weight_records.py` accepts the base and follow-up archives and an output directory. Decompress large archives to temporary `.tar` files first for faster extraction.

`results/ordering_summary.json` records independent counts and positional bootstrap intervals. The positional bootstrap uses a new fixed seed (20261227), not a claim to have recovered the original locked E3 program. E6 JSON reports are replays using the original locked program and original seed. Integrated GGN in E6 is estimated from four positions; positional P is counted only on numerically resolved comparisons. The `source_member` column refers to the original archive member.

No original results were overwritten. See `../../REPRODUCIBILITY.md` for integrated scope.
