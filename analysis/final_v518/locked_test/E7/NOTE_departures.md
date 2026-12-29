# Fifth locked test: two plans and one run

The run of 28 December 2026 followed the plan and the code in `run/` (`PLAN.md`, `analysis.py`, `inference.py`). Every record carries the digest of `run/SHA256SUMS`, so both were fixed before the first image. The plan `PLAN.md` in this folder, version 1.0 with `e7_analysis.py`, had been fixed before that for the same rays and images. Both analyses were carried out on the records of this run.

| Event, 28 December 2026 | UTC |
|---|---|
| `PLAN.md`, version 1.0, and `e7_analysis.py` fixed | 08:40 |
| Plan and code of the run fixed | 08:53:55 |
| First image of E7 measured | 09:13:49 |
| Archive complete | 10:45:05 |

**Plan of the run.** `analysis.py` and `inference.py` were run without a change on all 1,024 images.

**Plan 1.0.** The functions `test` and `analyse` of `e7_analysis.py` were run without a change on the first 512 images, as this plan says, and then on all 1,024. The following departures were written down before any outcome was read:
1. The run did not measure the JVP controls. The agreement of the sum of the shares with the measured change of the loss takes their place, and all stored values were computed again from the stored positions.
2. The reference is that of the run: Simpson's rule on 16 to 512 intervals with a tolerance of 0.1%. It is stricter than the plan.
3. The rule "Hessian" uses an exact Hessian-vector product and not a central difference.
4. The average over t = k/5 was not measured, because the rule IG5 of the run uses five midpoints (k + 1/2)/5. Secondary criterion 2 therefore compares m1 with the average over t = k/8. It takes eight gradients and is more accurate than five, so the comparison is stricter.

`read_archive.py` reads the records, runs plan 1.0 and writes the tables `data/E7_parts_cases.csv.gz`, `data/E7_parts_pairs.csv.gz` and `data/E7_timing.csv`. A second program, written from the plan alone, gave the same numbers for the first 512 images. The case table also holds three rules that neither plan contains, Simpson's rule with the gradients at 0, 1/2 and 1 (`LCA`), m1 + c (`m1c`) and the gradient at 1 alone (`end`).

**Folder of the run.** `run/SHA256SUMS` lists it. `core.py`, `runtime.py` and `spec.json` are the files of `locked_test/E6/experiment`, and the lists of the images of E5 and E6 stand in `data/`. The list of A, C and E, the list of images used before and the two files that name the rays on the cluster are not included.
