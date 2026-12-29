# DECOUPLING E8: two real edits of the weights

Translation of `PLAN.md` (version 1.0, 28 December 2026), made after the test. The plan was fixed before any image was measured on these edits. The raw input files of its Section 11 and the example folder are not part of this package.

| File | SHA-256 |
|---|---|
| `e8_analysis.py`, code of the analysis | `5a1eaa5b16872925cc5783d857fa375cf90afa5e6048574cf2b5da31a2f89d09` |
| `E7_zraci.csv`, digests of the weights (the same file as in E7) | `5048886bb74e5302188e8474f5f6cb03463aa861e408ffa16f9bd41e7e84129b` |

## 1. Question
E7 uses S1 and Full, directions chosen to do damage. E8 tests the same estimate on two changes that are really used: rounding the weights to 4 bits and removing the 20% smallest weights.
1. How exactly does one gradient at the midpoint divide the change of the loss among blocks, attention heads and neurons, compared with the calculation at the clean model?
2. Does this estimate also say how much the loss really falls when one block gets its old weights back?

E7 is neither interrupted nor repeated. E8 is a separate measurement.

## 2. The edits
The twelve models of E6 and E7, QKV and MLP separately, all 12 blocks at once. The ray is v = new minus old weights. There is no search and no calibration. Biases are not changed.

| Name | What is done to each matrix W (outputs x inputs) |
|---|---|
| `q4` | every row is rounded to multiples of the step s = (largest absolute value in the row) / 7 |
| `p20` | the 20% of the entries with the smallest absolute value become zero |

```
q4:   s = W.abs().amax(1, keepdim=True) / 7;                        v = (W / s).round() * s - W
p20:  t = W.abs().flatten().kthvalue(int(0.2 * W.numel())).values;  v = -W * (W.abs() <= t)
```

W is in double precision. To check the code, ||v||/||W|| of the whole group should be on three public models:

| Model | QKV, `q4` | QKV, `p20` | MLP, `q4` | MLP, `p20` |
|---|---|---|---|---|
| `swin_tiny` | 0.142336 | 0.061216 | 0.162509 | 0.061195 |
| `swinv2_tiny` | 0.148280 | 0.061177 | 0.168202 | 0.060892 |
| `relpos_small` | 0.151015 | 0.059732 | 0.172225 | 0.059886 |

## 3. Images
The first 256 images of the list of E7, in the same order. To try out the code, use images of E3.

## 4. What is measured
For each image and each edit:

**Blocks, as in E7.** f_i(t) = <v_i, grad_i CE(theta + t v)> for the 12 blocks, and the loss, at 39 positions: t = k/32 for k = 0 to 32, then 0.2, 0.4, 0.6 and 0.8, then -1/1024 and 1/1024. At t = 0 also GGN by block.

**Heads and neurons, from the same passes.** A part is one attention head (QKV) or one hidden neuron (MLP). If q = g * v entry by entry, where g is the gradient with respect to the weights for one image:

| Group | Value of each part, for one block |
|---|---|
| QKV, H heads | `q.sum(1).reshape(3, H, -1).sum((0, 2))` |
| MLP | `q_fc1.sum(1) + q_fc2.sum(0)` |

If several images are computed at once, the input x and the output of a layer are used (g is then the gradient with respect to the output, B the number of images, U the number of neurons):

| Group | Value of each part, for one block |
|---|---|
| QKV | `(g * (x @ V.T)).reshape(B, -1, 3, H, d).sum((1, 2, 4))`, where d is the width of a head |
| MLP, fc1 | `(g * (x @ V.T)).reshape(B, -1, U).sum(1)` |
| MLP, fc2 | `((g @ V) * x).reshape(B, -1, U).sum(1)`, to be added to fc1 |

The same holds for GGN, with Gv in place of g. The values by head and neuron are not stored. For every image and edit they are passed to a function of the analysis code, which returns 21 numbers:

`from e8_analysis import POSITIONS, DENSE, unit_summary` and then `unit_summary(F, G)`, where F has the shape [39, number of parts] and G [number of parts].

**Restoring a block.** The loss at theta + v when one block keeps its old weights, for each of the 12 blocks. These are forward passes only.

Everything is in double precision. The whole procedure, from the edit of the weights to the command `check`, was tried on a ViT-S with two images. Both ways of computing the parts give the same result.

## 5. Controls
- For every 32nd image (positions 0, 32, ..., 224) and both edits, compute L(0), L(1/2), L(1) and G(0) with the existing JVP code. The sums over the blocks have to agree, within 1e-9 + 1e-6 relative. If more than 10% of the controls of a file fail, the file is measured again.
- For the first image and `q4` also store the values of all heads or neurons. From them the analysis code computes the sum by block and the 21 numbers again.

## 6. Reference and finer grid
The contribution of a part is c_i, the integral of f_i(t) over [0, 1], by Simpson's rule on 32 intervals. A case (image and edit) is resolved if both hold:
- going from 16 to 32 intervals changes the contributions by at most 2% of sum |c_i| in total, both by block and by head or neuron
- the sum of the c_i gives the measured change of the loss, within 1e-9 + 0.5% of sum |c_i|

The command `check` writes the other cases into `refine.json`. They are measured again at 135 positions (`DENSE`: k/128 and the other six) and judged in the same way, from 64 to 128 intervals. Cases that are not resolved then either are left out and counted. This step shows no outcome.

The grid is finer than in E7, because the loss along these changes is less smooth. In one of the hardest cases of the trial 32 intervals are enough for seven of eight images.

## 7. Rules that are compared

| Name | Estimate of the contribution of part i | Gradients |
|---|---|---|
| start | f_i(0) | 1 |
| GGN | f_i(0) + <v_i, (G v)_i>/2 | 1, with a JVP and one more backward pass |
| Hessian | f_i(0) + f_i'(0)/2 | 1, with an HVP |
| **m1**, m2, m4 | mean of f_i at the midpoints of 1, 2 or 4 equal parts of the ray | 1, 2, 4 |
| k2, k4, k5 | mean of f_i(k/m), k = 1 to m, as in integrated gradients | 2, 4, 5 |

The **error** of a rule for one image and edit is 100 * sum |estimate_i - c_i| / sum |c_i|, in percent.

## 8. Criteria
**Primary, four tests** (QKV and MLP, `q4` and `p20`). For each model the median error by block over all images is taken. m1 is compared with local GGN by the logarithm of the ratio of the medians. Exact two-sided sign-flip test of the mean over the 12 models, with Holm's correction for four tests. Supported if the corrected p < 0.05 and the mean is below zero.

**Secondary, for each group and edit.** All outcomes are reported, and a claim is made only if the corresponding primary test is supported. The same test over models everywhere, p < 0.05.
1. m1 against the gradient at the start.
2. m1 against the local Hessian.
3. Midpoints against the usual steps: (a) m2 against k2, (b) m4 against k4, (c) m2 against k5, two gradients against five.
4. Heads or neurons: m1 against GGN.
5. **Restoring a block, a direct measurement without any integral.** For each image the rank correlation, over the 12 blocks, between the estimate and the measured fall of the loss when that block gets its old weights back. The mean over all images of a model is larger for m1 than for GGN.

**Intervals:** 10,000 resamples of the images, the same for all models, seed 20261229.

**To be given with the main result:** the result by model, without BEiT-B and Swin V2-T, without one model at a time and without models with more than 5% unresolved cases. Descriptively also which block the rule chooses for the whole model, by the fall of the mean loss, and what part of the 5% of heads or neurons with the largest contribution the rule finds.

**Exceptions.** No case is removed because of the value of its result. The analysis is run once, on the complete files. If an error in the analysis code is found later, the results before and after the correction are reported.

## 9. Forecast, written before the results
It rests on a trial with three public models (Swin-T, Swin V2-T and a ViT-S with relative positions) and 16 images each of the same public set as in the trial for E7. The trial is not used in the paper. Median error by block, range over the three models, in percent:

| | start | GGN | Hessian | m1 | m2 | k5 |
|---|---|---|---|---|---|---|
| `q4`, QKV | 24-31 | 20-32 | 19-58 | 6-12 | 3-5 | 5-7 |
| `q4`, MLP | 47-95 | 39-60 | 50-193 | 12-18 | 6-11 | 13-18 |
| `p20`, QKV | 15-24 | 12-27 | 6-32 | 2-7 | 0.4-1.6 | 3-4 |
| `p20`, MLP | 18-30 | 15-31 | 8-63 | 2-9 | 0.5-4.6 | 4-7 |

The errors by head and neuron are similar. Restoring a block was tried on two models (Swin-T and ViT-S). The mean rank correlation by image is 0.81 for start and GGN, 0.73 for the Hessian, 0.90 for m1, 0.91 for m2 and 0.93 for the exact contributions.

I expect:
- the primary test to be supported in all four cases, with a mean ratio of the medians of m1 and GGN of 0.2 to 0.5 for `q4` and 0.1 to 0.4 for `p20`
- secondary criteria 1 to 4 to be met
- m1 to be about equal to the mean of five usual steps, and m2 to be better than it
- secondary 5: a difference of the correlations of m1 and GGN between 0.03 and 0.15
- **a small difference in the choice of one block for the whole model.** The errors of single images cancel on average, so in the trial the gradient at the start also gave a good order of the blocks (correlation 0.91 against 0.96 for m1).

## 10. What the outcome means for the paper

| Outcome | In the paper |
|---|---|
| Primary supported for both edits | The rule on parts in Section 9.1 gets a measurement on real edits: one table for E7 and E8, two or three sentences and part of a sentence in the abstract |
| Supported for some only | The claim holds for these, and the others are named in the same sentence |
| Not supported | The claim on parts stays with S1 and Full (E7), and the outcome is reported |
| Secondary 2 supported | For these edits one gradient at the midpoint is more accurate than the local Hessian |
| Secondary 5 not met | The rule divides the change of the loss more accurately but does not choose the block to restore any better |

The numbers go into the paper whatever the outcome. Absolute errors come first and then differences.

**What E8 does not claim.** That quantization or pruning by this rule is better than existing methods, or that it saves anything. This was not measured.

## 11. Input files
One `.npz` for each model and group, 24 in all, with the arrays `f` [256, 2, 39, 12], `ce` [256, 2, 39], `ggn` [256, 2, 12], `jvp` [256, 2, 4], `back` [256, 2, 12], `unit` [256, 2, 21], all parts of the first image for `q4`, and the refined cases on 135 positions.

## 12. Order of work
1. Write the code and try it on a few images of E3: `python e8_analysis.py check FOLDER --rehearsal`.
2. **Fix before the first image:** SHA-256 of the measurement code, with the time.
3. Measure all 24 files. Put `E7_zraci.csv` into the same folder.
4. `python e8_analysis.py check FOLDER`. If `refine.json` lists cases, measure them at 135 positions and repeat `check`.
5. Send the whole folder (about 170 MB) and the digest of step 2. The command `test` is run by the author of the plan, once.

`check` shows no outcome, so it may be run as often as needed.

## 13. Cost
There are 48 rays and 256 images. Each ray and image takes about 42 passes with a gradient and 12 forward passes, about 0.6 million in all, or about one hour on the GPUs used for E6. The finer grid comes on top.
