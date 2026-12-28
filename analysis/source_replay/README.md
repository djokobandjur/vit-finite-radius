# Original statistical and presentation source

The original scientific data, frozen statistical analyses, reference results, and numerical figure/table programs were recovered from the supplied scientific source archive. `SOURCE_SHA256SUMS` pins 133 byte-preserved members. Original publication documents, the publication-specific text checker, and the infrastructure-specific E6 execution directory are excluded. The separate portable adapters remain in `../../portable/`. The original protocol files and English translations are retained as scientific evidence, not new protocol decisions.

Run the six frozen analyses from the repository root with the pinned analysis dependencies installed:

```sh
python analysis/source_replay/replay_locked.py --out ../locked-replay
```

The first five JSON outputs were reproduced exactly, including a second run from the integrated package. All six comparisons passed in split execution; the combined wrapper reached the local tool time limit. The size-comparison output permits roundoff of at most `1e-13` (relative or absolute) in floating-point values only; keys, counts, and decisions must match. The original forecast intervals and bootstrap schedules for the frozen tests are preserved. See `source_validation.json` for the source import and comparison results.

For the original numerical presentation (CPU only), copy this entire directory to a fresh workspace outside the repository. The original programs write next to their inputs, so do not execute them in the preserved copy. In the copied workspace's `analysis/` directory run, in order:

```sh
python midray.py
python later18.py
python weights12.py
python figures.py
python supp_figures.py
python supp_tables.py
```

For consistent performance set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1`. The original reference outputs and figures are included; rendering can vary with fonts, libraries, and PDF metadata. The local `midray.py` regeneration reached the tool execution limit; this is not evidence of failure of the original algorithm. The independent numerical replay remains separately available in the parent analysis directory. The original primary E5 raw-record replay is available in `../e5/`.
