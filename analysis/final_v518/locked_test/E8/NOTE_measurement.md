# Sixth locked test: the run

| Event, 28 December 2026 | UTC |
|---|---|
| `PLAN.md` and `e8_analysis.py` fixed | 10:36:51 |
| Measurement code fixed (`run/SHA256SUMS`) | 10:55:26 |
| First image measured on the edits | 11:01:22 |
| Last of the 24 files begun | 11:13:46 |
| List of the 1,245 cases for the finer grid written by `check` | 12:59:46 |
| Finer grid complete | 13:09 |
| `test` run, once | 13:26 |

The copies of the plan and of the analysis code in the archive of the run are identical to those fixed at 10:36:51. The images are the first 256 of `data/E7_images.json`, in the same order. All 384 controls passed. 1,245 of the 12,288 cases were measured on 128 intervals, and 374 stayed unresolved. A second program, written from the plan alone, gave the same numbers.

One departure without effect on the outcome: the code was tried on two images of A and not of E3 (`run/README.txt`).

**Folder of the run.** `run/SHA256SUMS` lists it. `core.py`, `runtime.py` and `spec.json` are the files of `locked_test/E6/experiment`. `model_sources.py` differs from the copy there only in how it finds two other files on the cluster. The plan and `e8_analysis.py` stand one folder above `run/`, and `E7_zraci.csv` in `locked_test/E7`. `pilot_samples.json`, the list of A, C and E, is not included.
