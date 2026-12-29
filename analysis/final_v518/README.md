# Final numerical source snapshot (v5.18)
Original analysis, data, figures, locked-test code and results are preserved byte-for-byte. Manuscript and supplement sources and PDFs are intentionally not distributed here. ORIGINAL_SHA256SUMS records the complete upstream inventory, including omitted files; SHA256SUMS verifies the distributed snapshot.
Run the root reproduce.py with --mode final --out an external new directory. Optional --manuscript-zip supplies the original private source archive for check_numbers.py; without it that manuscript-specific check is skipped explicitly. No GPU execution is performed. Original locked results are retained; the final mode regenerates analytical summaries, tables and figures, not new held-out measurements.

## CPU replay

Use Python 3.12.7 and the pinned replay dependencies. From the repository root:

```sh
python -m pip install -r analysis/final_v518/requirements-replay.txt
python reproduce.py --mode final --out ../final-replay
```

Use a new external output directory. Eight programs regenerate summaries, tables and figures. The runner compares numerical JSON outputs (relative tolerance 1e-9, absolute tolerance 1e-12) and LaTeX table text. Individual logs, report.json and a source_package workspace are produced. PDF pixels are not automatically compared. Without --manuscript-zip, check_numbers is explicitly skipped. Use a separate environment for the earlier E2-E6 dependency profile in analysis/presentation/requirements.txt.
