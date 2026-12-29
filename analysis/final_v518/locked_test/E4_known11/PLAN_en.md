# Locked plan for the 11 known checkpoints on E4 (translation)

This is a translation of `PLAN.md`, made after the test. The locked document is `PLAN.md` (SHA-256 47c1af5eb54061c6577f020cbde70f84a19f7a2e20a04cb8f87c055f2e663bae).

Locked on 24 December 2026 at 11:30 (Belgrade) while the computation was still running. The author confirms that the outcomes are not known. The plan follows the locked plan for E3.

## What it is
The same experiment as for the six new checkpoints on E4: the same 1,024 images, the same measurements, raw and centered calibration. The checkpoints differ. They are the 11 that were used before on E2 and E3. There are 22,528 comparisons in total. In the protocol of 21 December this is the secondary group of E4 (Known11).

## What it can and cannot show
- The check of Section 7.3 was chosen on the six new checkpoints on E4, on E3 and on the extension panel. The 11 checkpoints took part in that choice through E3, and the images of E4 through the six other checkpoints. Only the combination of these checkpoints with these images is new.
- The test therefore speaks about transfer to other images for known checkpoints. It says nothing about new checkpoints and does not replace the main part of plan E5, part A (16 checkpoints).
- It replaces one additional item of part A: BEiT-B and Swin V2-T on new images.
- Between E2 and E3 the results by checkpoint are almost the same (rank correlation 0.95 to 0.98). Confirmation is expected, and a failure would be a serious finding.

## Notation
All differences are Full − S1, and l(t) is the slope contrast. m1 = l(1/2), m2 = [l(1/4) + l(3/4)]/2, c = 4/3 (m2 − m1). Slope rule: the sign of m1. The check keeps an answer if |c| < |m1|.

## Confirmatory tests, in this order
A test counts as confirmed only if all tests before it are confirmed.
1. **Check.** The one-sided 95% upper bound of the error among kept orderings is below 2%, and at least two thirds of all comparisons are kept.
2. **Check against margin.** The error among kept orderings is lower than among the same number of comparisons with the largest |m1| (whole 95% interval of the difference below zero).
3. **Two slopes.** m2 errs less often than m1 (whole 95% interval below zero).
4. **One slope.** m1 errs less often than local GGN (whole 95% interval below zero). This repeats the locked test on E3.

## Expected patterns (each is reported as met or not)
- BEiT-B is the only checkpoint on which the check keeps fewer than half of the comparisons, and more than 10% of the kept ones there are wrong.
- On Swin V2-T fewer than 2% of the kept orderings are wrong.
- One slope beats local GGN on every checkpoint except Swin V2-T.
- With BEiT-B rejected as a whole, both upper bounds of the error (pooled and mean over checkpoints) are below 2%, with at least two thirds kept.

## Forecasts from E2 and E3 (same checkpoints, 1,024 images; 95% range for 1,024 new images)
| Quantity | E2 and E3 | Forecast for E4 |
|---|---|---|
| Error of local GGN | 14.72% | 13.93 to 15.51% |
| Error of one slope (m1) | 8.86% | 8.32 to 9.39% |
| Error of two slopes (m2) | 5.14% | 4.73 to 5.55% |
| Kept by the check | 79.89% | 79.12 to 80.65% |
| Wrong among kept | 1.03% | 0.82 to 1.23% |
| Kept by the check on BEiT-B | 30.3% | 27.6 to 33.1% |

## Rules
- The analysis is run once, after all 22,528 cases have arrived. There are no interim results.
- All cases enter, whatever the status of their reference integrals. Only integrated GGN uses the PASS cases.
- Intervals: 10,000 resamples of the images, seed 20261225. They hold for these 11 checkpoints.
- Everything else in the output is descriptive: the other rules of Table 3, the method of Zhang and Wang, the selectors at their frozen cutoffs, results by checkpoint and by calibration.
- Three slopes (m3) are not part of the plan, because the slope at 7/8 is not stored for all comparisons.

## Code
- `extract_e4_cases.py`, SHA-256 7e7820cd2280819e5f21d0810c8de0eafd073eadd6efeb973835cfd7a3b9fcf8
- `e4_known11_frozen_analysis.py`, SHA-256 bf093214998a6bbb5ea09384b3c6c8bf01d19752127f7447443c33826ca13361

The extraction verifies the digests of every case, the image list and the digests of all four rays per checkpoint, and it shows no outcome. The rehearsal on the six new checkpoints gives the known numbers (12,288 comparisons; 1,644, 492 and 252 errors; 40 wrong among 10,902 kept). The path for the 11 checkpoints was tried on the joined records of E2 and E3.

## How the result enters the paper
- If tests 1 and 2 hold: the check in Sections 4.4, 7.3 and 8.3 is no longer only exploratory but also confirmed on new comparisons of known checkpoints. The limitation that it has not been tried on new checkpoints remains until part A. Tables 3 and 6 receive a fifth panel.
- If test 1 or 2 does not hold: this is written in the paper, and the check leaves the abstract and the conclusion.

## What to send when the computation has finished
- The archive as for the six new checkpoints: all case folders and `frozen.json`.
- Eleven files `identity.json`. The E4 records contain their digests, so that the weights of the remaining five checkpoints can be confirmed too.
