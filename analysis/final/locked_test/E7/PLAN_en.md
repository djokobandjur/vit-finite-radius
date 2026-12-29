# DECOUPLING E7: which blocks carry the rise of the loss

Translation of `PLAN.md` (version 1.0, 28 December 2026), made after the test. The plan was fixed before any image of E7 was measured. The files of its Section 11, the list of images used before and the example folder are not part of this package.

| File | SHA-256 |
|---|---|
| `e7_analysis.py`, code of the analysis | `ea1db2bb02c23c37f75bf07bf6dc2b628953b03851954d4c4802662585456833` |
| `E7_zraci.csv`, 24 rows: digests of the weights and vectors, scale factors | `5048886bb74e5302188e8474f5f6cb03463aa861e408ffa16f9bd41e7e84129b` |
| `E7_ranije_koriscene.txt`, 14,096 images of the sets A, C, E and E2 to E6 | `887ca37b8f0e863123e07ed812a7940a30f012733ece115bffe6be3f65da73d5` |

## 1. Question
Which of two given changes is worse is shown exactly by their endpoint losses. If a change has many parts, the endpoint loss gives only the sum. Section 9.1 of the paper says that one gradient at the midpoint of the ray scores all parts at once, and so far there is only the calculation in Supplement A for this. E7 measures it: how exactly does one gradient say how much each of the 12 blocks contributed to the rise of the loss, and is it better than the calculation at the clean model?

## 2. What is the same and what is new
- **Same as in E6 at the full targets:** 12 models, QKV and MLP, the vectors S1 and Full, both calibrations (`layer` and `output`). Nothing is searched or calibrated again. The vectors are `S1.pt` and `Full.pt`, and the ray is v = alpha * vector, with alpha from `E7_zraci.csv`.
- **New:** 512 images (E7) and the contribution of each block.
- **Known before the test:** on E6 the total change of the loss was measured on the same rays. The contributions of the blocks have not been measured on any image.

## 3. Images
The procedure of E6, with the label `E7-v1`: images of the ImageNet validation set that the search through earlier records of the project did not find, without exact copies of used images, sorted by the SHA-256 digest of the text `E7-v1|ILSVRC2012_val_XXXXXXXX`. The first 512 are taken. E6 now counts as used as well. The analysis code refuses any image of `E7_ranije_koriscene.txt`.

To try out the code, use images of E3 and never images of E7.

## 4. What is measured
All 12 models have 12 blocks. The part of the change in block i, v_i, is for QKV the matrix `attn.qkv` of that block and for MLP the matrices `mlp.fc1` and `mlp.fc2` together. For an image and a ray v, at position t:

**f_i(t) = <v_i, grad_i CE(theta + t v)>**

The contribution of the block is c_i, the integral of f_i(t) over [0, 1]. The sum of all c_i is exactly CE(theta + v) - CE(theta).

**Positions, in this order (23):** t = k/16 for k = 0 to 16, then 0.2, 0.4, 0.6 and 0.8, then -1/1024 and 1/1024. The last two give f_i'(0).

**At t = 0 also GGN by block:** <v_i, (G v)_i>, where G is the GGN matrix of the clean model.

Everything is in double precision.

### How to compute it
**Image by image, with the functions that exist in `runtime.py` of E6.** With one image in a batch:
- `ce(op, t*v, batch, gradient=True)` returns the loss and the gradient g with respect to all weights of the group. f_i(t) is the sum of the products g * v over the weights of block i.
- `ggn(op, v, batch)` returns Gv. The GGN part of a block is the sum of the products (Gv) * v over the same weights.

`op.sizes` gives the ranges of the weights by layer, in the order of `op.layers`. For MLP the values of fc1 and fc2 of a block are added. All 12 values come from one backward pass.

**Several images at once, faster.** The gradient with respect to the weights then adds up the images, so the inputs and outputs of the layers are used:
1. Set the weights W + t V in all layers of the group.
2. In each of these layers keep the input x and the output z. Switch on `requires_grad` for the output and pass on a copy `z.clone()`. The copy is needed because `timm` adds a bias to the same tensor afterwards for BEiT, BEiT v2 and Swin V2. For them `qkv_bias_separate=True` stays, as in E6.
3. g = derivative of the sum of CE over the images with respect to z, for all layers at once.
4. For each layer and image: the sum of all elements of g * (x V^T). In Swin models the windows of an image stand next to each other, so `reshape(number_of_images, -1).sum(1)` is enough.
5. For GGN: z' is the derivative of the logits along v at t = 0 (the existing JVP) and u = pi * (z' - sum pi z'). The steps are the same, with u sent back from the logits in place of the gradient of the loss.

## 5. Controls
For every 32nd image (positions 0, 32, ..., 480) and all four rays, compute L(0), L(1/2), L(1) and G(0) with the existing JVP code of E6 as well. The position t = 1 has to be added, since E6 did not have it for L. The sum of the f_i has to give L and the sum of the GGN parts G(0), within 1e-9 + 1e-6 relative. If more than 10% of the controls of a file fail, the file is measured again. The analysis code refuses a file without controls on these images.

## 6. Reference and finer grid
c_i is computed by Simpson's rule on 16 intervals. A case (image and ray) is resolved if both hold:
- going from 8 to 16 intervals changes the contributions by at most 1% of sum |c_i| in total
- the sum of the c_i gives the measured change of the loss, within 1e-9 + 1e-3 * sum |c_i|

The command `check` writes the other cases into `refine.json`. For them f_i is measured at another 48 positions (k/64) and judged in the same way, from 32 to 64 intervals. Cases that are not resolved then either are left out and counted. This step shows no outcome.

## 7. Rules that are compared

| Name | Estimate of the contribution of block i | Cost per ray |
|---|---|---|
| start | f_i(0) | 1 gradient |
| GGN | f_i(0) + <v_i, (G v)_i>/2 | 1 gradient, 1 JVP and 1 backward pass |
| Hessian | f_i(0) + f_i'(0)/2 | 1 gradient and 1 HVP |
| IG5 | mean of f_i(k/5), k = 1 to 5 | 5 gradients (as Hanna et al. do) |
| **m1** | **f_i(1/2)** | **1 gradient** |
| m2 | [f_i(1/4) + f_i(3/4)]/2 | 2 gradients |

The **error** of a rule for one image and one ray is 100 * sum |estimate_i - c_i| / sum |c_i|, in percent.

## 8. Criteria
**Primary, one test each for QKV and MLP.** For each model the median error over all images, calibrations and rays is taken. m1 is compared with local GGN by the logarithm of the ratio of the medians. Exact two-sided sign-flip test of the mean over the 12 models, with Holm's correction for the two groups. Supported if the corrected p < 0.05, the mean is below zero and the direction is the same under both calibrations.

**Secondary, for each group.** All outcomes are reported, and a claim is made only if the primary test of the group is supported.
1. m1 against the local Hessian, the same test.
2. m1 against integrated gradients with five steps, the same test.
3. m2 against m1, the same test.
4. **The largest block.** The share of cases in which the rule names the block with the largest contribution is higher for m1 than for GGN (sign-flip test over models, p < 0.05, same direction under both calibrations).
5. **Two changes in the same block.** The rule and the check of the paper, without any change, compare Full and S1 by the contribution of the same block.
   - (a) m1 errs less often than local GGN, the same test over models.
   - (b) The check |c| < |m1| keeps at least two thirds of the comparisons, and the one-sided 95% upper bound of the share of wrong ones among them is below 2%.

**Intervals:** 10,000 resamples of the images, the same for all models, seed 20261228.

**To be given with the main result:** the result by model, without BEiT-B and Swin V2-T, without one model at a time and without models with more than 5% unresolved cases.

**Exceptions.** No case is removed because of the value of its result. The analysis is run once, on the complete files. If an error in the analysis code is found later, the results before and after the correction are reported.

## 9. Forecast, written before the results
The forecast rests on two sources.

**E6, the same rays.** The median error for the total change of the loss, the sum over all blocks, was 6.7% (QKV) and 8.5% (MLP) for local GGN and 0.65% and 0.95% for m1. The ratio of the medians by model was 0.10 and 0.11 on average.

**A trial on Swin-T, QKV.** Public weights, 16 images of a public set on GitHub and rays made for the trial only:
- the sum of the contributions agrees with the measured change of the loss within 0.001%
- going from 8 to 16 intervals changes the contributions by at most 0.6%
- median error by block: GGN 5.0%, Hessian 1.2%, IG5 2.1%, m1 0.38%, m2 0.09%
- GGN names the largest block in 94% and m1 in 98% of 64 cases

Both ways of computing in Section 4 give the same result on Swin-T and Swin V2-T, for QKV and MLP. The trial is not used in the paper.

| Quantity | QKV | MLP |
|---|---|---|
| Median error, GGN | 6-14% | 8-17% |
| Median error, m1 | 0.5-1.5% | 0.8-2% |
| m1 against GGN, mean ratio of medians | 0.05-0.15 | 0.05-0.15 |
| m1 against the Hessian | 0.2-0.5 | 0.2-0.5 |
| m1 against IG5 | 0.1-0.4 | 0.1-0.4 |
| m2 against m1 | 0.2-0.4 | 0.2-0.4 |
| Largest block, GGN | 85-95% | 85-95% |
| Largest block, m1 | 96-99% | 96-99% |
| Full against S1 in the same block, m1 wrong | 0.5-2.5% | 0.3-2% |

I expect the primary test to be supported in both groups. The most uncertain one is secondary criterion 4: if local GGN also names the largest block almost always, there may be no difference. I expect the largest error on BEiT-B and BEiT v2-B for QKV, where that of m1 was 8% and 6% on E6.

## 10. What the outcome means for the paper

| Outcome | In the paper |
|---|---|
| Primary supported in both groups | The rule on parts in Section 9.1 gets a measurement: one table, two or three sentences and one sentence in the abstract |
| Supported in one group | The claim holds for that group, and the other is named in the same sentence |
| Not supported | The sentence on parts stays as a calculation for small changes only, and the outcome is reported |
| Secondary 1 not met | The rule comes with the statement that at this size it is not better than the local Hessian, only cheaper |
| Secondary 2 not met | The paper says how many gradients the same accuracy takes |
| Secondary 5b not met | The check is not recommended for single blocks |

The numbers go into the paper whatever the outcome. Absolute errors come first and then differences.

**What E7 does not claim.** The contribution along a joint ray is not the same as the effect of changing one block alone. For pruning we still claim no savings.

## 11. Input files
One `.npz` for each model and group, 24 in all, with the arrays `f` [512, 2, 2, 23, 12], `ce` [512, 2, 2, 23], `ggn` [512, 2, 2, 12], `jvp` [512, 2, 2, 4], `fine_case` and `fine_f`, the identifiers of the images, the digests of weights and vectors, the scale factors and the time of the first image.

## 12. Order of work
1. Write the code and try it on a few images of E3: `python e7_analysis.py check FOLDER --rehearsal`.
2. **Fix before the first image of E7:** SHA-256 of the measurement code and of the list of E7 images, with the time.
3. Measure all 24 files. Put `E7_zraci.csv` and `E7_ranije_koriscene.txt` into the same folder.
4. `python e7_analysis.py check FOLDER`. If `refine.json` lists cases, measure them at the other 48 positions, enter them in `fine_case` and `fine_f` and repeat `check`.
5. Send the whole folder (about 125 MB) and the digests of step 2. The command `test` is run by the author of the plan, once.

`check` shows no outcome, so it may be run as often as needed.

## 13. Cost
About 26 passes for each ray and image, for 96 rays and 512 images about 1.3 million in all. 512 images are used and not the 1,024 mentioned earlier, because the primary test is decided by the models and not by the number of images. On E6, 40 random choices of 512 images gave almost the same ratio of m1 and GGN as all 1,024 (for QKV 0.101 to 0.106 against 0.104).
