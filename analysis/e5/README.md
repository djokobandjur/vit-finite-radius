# Finite-radius ordering: positional E5 replay

This package reproduces the fixed E5 panel (18 checkpoints, 1,024 images,
two calibrations). It contains 18,432 original per-image JSON records
(36,864 contrasts; 73,728 rays), the original analysis and scoring code,
the image manifest, and independent supplementary replay code.

## Run on CPU

From the extracted package directory:

```sh
sha256sum -c SHA256SUMS
python -m pip install -r requirements.txt
python -B DECOUPLING_E5A_Production_v1.0/test_cpu.py --local
OPENBLAS_NUM_THREADS=1 python -B DECOUPLING_E5A_Production_v1.0/analyze.py --out replay
OPENBLAS_NUM_THREADS=1 python -B DECOUPLING_E5A_Production_v1.0/replay_supplementary.py --out replay/supplementary_replay.json
```

The original first analysis is byte-preserved. The supplementary replay is
an independent implementation; the historical frozen supplementary
script is now included in `../source_replay/locked_test/E5/`. It uses the fixed observed margin selection and resamples shared
images across all models and both calibrations. The model-level tests are
nominal for the fixed, possibly dependent checkpoint panel.

The four-node rule, Q4, is a sparse estimate of integrated GGN,
not a dense reference integral. No model evaluation is rerun here.
The 684 audited contrasts have 5,472 archived node audit records.
The other contrasts have finite measurements but not individual reverse/FD
audit records.

The supplied model pins are transcribed from production receipts. The
weights and the four pinned preflight dependencies are not included in
this analysis-only package. The local unit test therefore deliberately
uses `--local`. No image bytes are redistributed. Image-name overlap was
checked against the earlier extracted E2, E3, E4 and E6 tables; this
does not establish historical content independence or training independence.
Original operational logs and infrastructure-specific paths are omitted.
