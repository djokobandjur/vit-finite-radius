# Original Adaptive-B decisions and incomplete stored-node replay

`recover_adaptive.py` reads every original E3 comparison (11,264 records), checks the SHA-256 of each original member against the stored node registry, and reconciles the original Adaptive-B decisions with the independent stored-node quadrature reconstruction. Run with the presentation dependencies and the original E3 archive (or its two split parts):

```sh
python analysis/presentation/followup/adaptive_original/recover_adaptive.py --root . --archive /path/to/DECOUPLING_P41_Full_E3_Originals.tar.gz --out derived/e3-adaptive
python analysis/presentation/followup/adaptive_original/verify.py
```

Among 11,230 resolved comparisons, the original benchmark accepted 11,223 with 23 errors. The stored-node reconstruction accepts 11,222 with 22 errors. All acceptance/error decisions agree except the raw BEiTv2-B comparison at image index 479. Its original benchmark explicitly records an accepted 64-interval decision, with a positive integrated prediction and negative endpoint contrast, which is an error relative to the negative reference integrated prediction and its matching endpoint ordering. The reference record contains a complete 8,192-interval S1 grid but only a 16-interval Full grid; the separate benchmark used a 64-interval grid and did not store its additional Full nodes. `e3_gap_original.json` is the unmodified original member, pinned by SHA-256. `e3_adaptive_original.csv.gz` records the archived decisions and reconstructed results with source-member hashes. The previous stored-node reconstruction is preserved unchanged. The discrepancy in aggregate counts is fully explained; the 48 missing Full nodes have not been newly measured, so the independent quadrature reconstruction remains incomplete.

The subsequent original source `analysis/source_replay/analysis/midray.py` confirms the three-feature selector contract. See the separate ablation reproduction in `analysis/presentation/recovered_ablation/`.

Update: the three-feature ablation has since been reconstructed from additional supplied numerical summaries and the existing feature matrix. See `../../recovered_ablation/README.md`. The preceding paragraph records the earlier state.
