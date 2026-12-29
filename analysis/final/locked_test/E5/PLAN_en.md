# Locked analysis plan for the 18 later checkpoints on E5 (translation)

This is a translation of `PLAN.md`, made after the test. The locked document is `PLAN.md` (SHA-256 4b2f75d69df45f4a5a33aacb98167249260db29c1fef1cd0b83b8b08f1836f9a).

Written on 25 December 2026 at 12:22 (Belgrade), before any outcome was read. The archive arrived at 12:17. Up to this moment only its content, the digests, the list of images and the code had been checked.

## What E5-A is
18 checkpoints on which the slope rule and the check had not been computed before, 1,024 new images (E5-v1, no overlap with earlier sets), raw and centered. 36,864 comparisons in total. The rays S1 and Full were kept from earlier experiments.
- public (6): DeiT-L, DeiT-L RoPE-Axial, DeiT-L RoPE-Axial+APE, DeiT-L RoPE-Mixed, DeiT-B RoPE-Mixed+APE, Swin-B RoPE-Mixed
- our own (12): DeiT-B P1 to P6 and Swin-B P1 to P6

## Two levels of locking
1. **The primary analysis** is `analyze.py` from the package E5A Production v1.0. It was locked together with the measurement code before the first image (files from 09:37 UTC, first image 09:45 UTC). SHA-256 c52854a4e18563e3061b1a032d2d4c7bc8198bc150fbde0e9ef69b926aa27059; the digest list of the package begins with 38ca78cf.
   - Primary criterion: exact sign test over the 18 checkpoints, slope against local GGN, two-sided p < 0.05 and more better than worse.
   - Secondary criterion: the check keeps at least two thirds of the comparisons, and the one-sided 95% upper bound of the error among the kept is below 2%.
2. **The supplementary analysis** was written after the computation but before any outcome was read. It adds what the draft of plan E5 of 24 December asks for and the criteria of the test on the 11 known checkpoints. It cannot replace the primary criterion if that is not met.

## Supplementary criteria (on all 18 and on the main 16 of the draft of 24 December)
- **A. Check with guard.** A checkpoint on which the check keeps fewer than half of the comparisons is rejected as a whole. The upper bounds of the pooled error and of the mean over checkpoints are below 2%, and at least two thirds of all comparisons are kept.
- **B. One slope against local GGN.** The mean of the difference over checkpoints is below zero, the exact sign-flip test gives p < 0.05, and the direction is the same for the public and for our own checkpoints.
- **C. Two slopes against one.** The same test.
- **D. Check against margin.** The error among the kept is lower than among as many comparisons with the largest |m1| (the whole 95% interval below zero).

The main 16 leave out Swin-B P6 and the public Swin-B RoPE-Mixed, on which Full had not met the earlier convergence criterion. The same holds for the public DeiT-L, so 15 checkpoints are shown as well.

## Expected patterns (each is reported as held or not)
1. The slope is better than local GGN on at least 16 of the 18 checkpoints.
2. m2 errs no more often than m1 on at least 16 of the 18.
3. The check keeps more than 70% on at least 16 of the 18.
4. Wherever the check keeps at least half of the comparisons, fewer than 2% of the kept are wrong.

## Rules
- Both programs are run once, without changes, the primary one first.
- The main numbers for the paper are those of all 18 checkpoints; the 16 and the 15 go to the supplement, whichever is more favorable.
- Intervals: 10,000 resamples of the images, seed 20261225. They are accompanied by intervals that resample the checkpoints as well. Our own checkpoints share their training recipe, so this is no statement about all models either.
- Three slopes (m3), the Hessian, integrated GGN and the selectors were not measured in E5-A, so there is no new panel in those rows.

## How the result enters the paper
- If both criteria of the primary analysis are met: the sentences that rule and check have not been tried on checkpoints chosen afterwards are replaced by this result, and the panel enters the abstract.
- If only the first holds: the claim about the check stays limited to known checkpoints, and the failure is stated in the abstract and the conclusion.
- If the first does not hold: this is stated in the abstract, and the claim about the rule stays limited to the 23 checkpoints.

## Code of the supplementary analysis
- `extract_e5a_cases.py`, SHA-256 f5a13d646707e9839eba90531b30184f154c603f7f3a8aa22ce2a8bbed82c01a
- `e5a_supplementary_analysis.py`, SHA-256 c3da787256897ae6b7fb513a2c0c0b49545c971d61702de9b1cab039191df59a

A rehearsal on the 17 known checkpoints with E4 images gives the known numbers (4,947, 2,445 and 1,390 errors, 227 wrong among 28,962 kept). Archive: the SHA-256 begins with 909c0ea1.
