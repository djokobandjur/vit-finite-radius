# DECOUPLING E5-B: plan of the first phase and of the main test

Translation of `PLAN.md`, made after the test. The Serbian text is the one that was locked.

Version 1.1 for the first lock, 25 December 2026. No result under this protocol exists yet. The preparations v0.1 to v0.3 used 16 images and do not enter the test.

Analysis code: `e5b_analysis.py`, SHA-256 `6daea320293544ec393c8aa41ecad0252e373ad2e38b4309f7e40e65363d55d6`

## 1. Question
The slope rule and its check have been studied on 41 models, but only for positional parameters. E5-B asks whether both also hold for weights:
- whether the slope of the loss in the middle of the ray tells better than local GGN which of two perturbations does more damage to a given image
- whether the check recognizes when this answer should not be trusted

## 2. Two locks
1. **Before the first phase:** this plan and the analysis code.
2. **After the first phase and before the first test image:** only the items of Section 8.

The rule, the check, the thresholds, the list of models, the criteria and the analysis code are not changed after the first lock. If an error is found in the analysis code later, the results before and after the correction are both reported. The digests are kept with the time of the lock.

## 3. Models and weights
Two groups of weights, each a test of its own: **qkv** (all matrices `attn.qkv.weight`) and **mlp** (all matrices `mlp.fc1.weight` and `mlp.fc2.weight` in the blocks). Only W + t·V changes, without biases. Everything else is frozen.

| Label | Model | SHA-256 of the weights | qkv: layers, weights | mlp: layers, weights |
|---|---|---|---|---|
| augreg_vit_small | vit_small_patch16_224.augreg_in1k | c20a91d9… | 12, 5,308,416 | 24, 14,155,776 |
| deit_base | deit_base_patch16_224.fb_in1k | cd2da27b… | 12, 21,233,664 | 24, 56,623,104 |
| swin_tiny | swin_tiny_patch4_window7_224.ms_in1k | fb01861f… | 12, 6,469,632 | 24, 17,252,352 |
| swinv2_tiny | swinv2_tiny_window8_256.ms_in1k | c47f52b4… | 12, 6,469,632 | 24, 17,252,352 |
| beit_base | beit_base_patch16_224.in22k_ft_in22k_in1k | 045f8d32… | 12, 21,233,664 | 24, 56,623,104 |
| beitv2_base | beitv2_base_patch16_224.in1k_ft_in1k | f2a8bd0c… | 12, 21,233,664 | 24, 56,623,104 |
| relpos_small | vit_relpos_small_patch16_224.sw_in1k | 9f654e79… | 12, 5,308,416 | 24, 14,155,776 |
| medium_reg1 | vit_medium_patch16_reg1_gap_256.sbb_in1k | 174643dd… | 12, 9,437,184 | 24, 25,165,824 |
| moco_v3_base | MoCo v3 ViT-B, 300 epochs, linear head | 9f583fb4… | 12, 21,233,664 | 24, 56,623,104 |
| dinov2_small_reg4 | DINOv2 ViT-S/14, 4 registers, linear head | f4331770… | 12, 5,308,416 | 24, 14,155,776 |
| rope_mixed_deit_base | rope_mixed_deit_base_patch16_LS | 207849dd… | 12, 21,233,664 | 24, 56,623,104 |
| own_deit_P1 | our own DeiT-B, seed 1 | f38972d2… | 12, 21,233,664 | 24, 56,623,104 |
| *first phase:* augreg_vit_base | vit_base_patch16_224.augreg_in1k | 678a1ce4… | 12, 21,233,664 | 24, 56,623,104 |
| *first phase:* swin_base | swin_base_patch4_window7_224.ms_in1k | 6544e464… | 24, 20,938,752 | 48, 55,836,672 |

The analysis code rejects the input if the digest of the weights, the number of layers or the number of weights differs from this table. Therefore:
- for `beit_base`, `beitv2_base` and `swinv2_tiny` set `attn.qkv_bias_separate = True` in all blocks; otherwise the outputs of the qkv layers cannot be recorded
- leave out of the mlp group all layers with `rel_pos` or `cpb` in their name, because they are positional parameters

## 4. Rays
The sets A (1,280 images) and C (256) are those of the paper.
1. **q** is the leading eigenvector of the GGN on the whole set A, to a relative residual of 10⁻³.
2. **R** is the smaller of the two norms at which +q and −q reach the target "layer" on set C. The radius is not chosen in any other way.
3. **S1** is +Rq or −Rq, whichever has the larger mean loss on A.
4. **Full** is the best of five ascents of the loss on A in the ball of radius R. Starts of norm R: q, −q and three random ones with a fixed seed. Each takes 100 steps, the winner goes on to 200. The way of choosing the step length is the same for all models and is fixed before the first phase. The point with the largest loss is kept.
5. **Calibration.** S1 and Full are scaled on set C to each target, within 2·10⁻⁵:
   - `layer`, target 0.03: relative displacement of the outputs of the perturbed layers
   - `output`, target 0.05: relative displacement of the class logits after subtraction of their mean over classes
   - the formulas are those of v0.3 (`rho`)

## 5. First phase
Models `augreg_vit_base` and `swin_base`, both groups, the first 256 images of the E3 list, final code. The decision is separate for each group and is made by `e5b_analysis.py gates`, in this order:

| Condition, on both models | If it is not met |
|---|---|
| **Size.** Neither S1 nor Full raises the mean loss on A by more than 0.08 CE, in either calibration | Both targets of the group are halved (factor 1/2, then 1/4) and the first phase is repeated for it, with a new R and a new search. After 1/4 the group stops |
| **Convergence.** The last doubling of the number of steps adds at most 3% of the total rise of the loss | The winner goes on to 400 steps, here and in the main test. If the condition is still not met, the group stops |
| **Contrast.** Full is worse than S1 on 5 to 95% of the images in each calibration | The group stops |

Recorded without deciding anything: the ratio of the second to the first start after 100 steps, and the GPU hours. Whether the rule was successful on these two models is not computed until the main test is finished.

The limits rest on the earlier results for positional parameters. On 36 of 41 models no ray raised the mean loss by more than 0.08 CE. The share of images on which Full was worse was 5.5 to 91.7% in all 126 combinations of model, image set and calibration.

## 6. Measurement
- **Images (E6-v1):** 1,024 new images, the first in ascending order of the SHA-256 of the text `E6-v1|ILSVRC2012_val_XXXXXXXX`. All images used before are excluded, including A, C, E and E2 to E5, as are images with the same content.
- **Quantities:** the cross-entropy, its slope L and the GGN curvature G along the ray at t = 0, 1/8, 1/4, 1/2, 3/4 and 7/8, and the cross-entropy at t = 1. Double precision. If 1/8 and 7/8 are given up, this is decided before the first phase, and only secondary criterion 4 is dropped.
- **Control:** on every fiftieth image the slope is also computed by reverse-mode differentiation and by finite differences. The tolerances are those of E5-A. If more than 10% of these checks fail for a model, its measurement is repeated before the analysis. If it fails a second time, the model is left out and named.

## 7. Main test
All quantities are differences Full − S1 for the same image, model, group and calibration: ℓ(t) is the difference of slopes, g(t) that of the GGN curvatures, and D that of the rises of the loss at the end of the ray.
- local GGN: P₀ = ℓ(0) + g(0)/2
- slope rule: m₁ = ℓ(1/2)
- two slopes: m₂ = [ℓ(1/4) + ℓ(3/4)]/2
- outer slopes: m₃ = [8ℓ(1/8) + 11ℓ(1/2) + 8ℓ(7/8)]/27
- check: the answer of m₁ is kept if |c| < |m₁|, with c = 4(m₂ − m₁)/3

An ordering is wrong if its sign differs from that of D. A zero counts as an error.

**Primary, one test each for qkv and mlp.** For every model: share of errors of m₁ minus share of errors of P₀, over all images and both calibrations. Exact two-sided sign-flip test for the mean over models, with Holm's correction for the number of groups that passed the first phase. Confirmed if all three conditions hold: corrected p < 0.05, mean below zero, and mean below zero in each calibration separately.

**Secondary, separately for each group.** All outcomes are reported, but a claim is made only if the primary test of the group is confirmed.
1. **Check:** at least two thirds of the comparisons are kept, and the one-sided 95% upper bound of the share of wrong ones among the kept is below 2%. These are the limits of the second and third locked test.
2. **Two slopes against one:** the same test as the primary one for m₂ − m₁, p < 0.05 and the same direction in both calibrations.
3. **Check against margin:** the share of wrong ones among the kept is lower than among as many comparisons with the largest |m₁|. The whole 95% interval lies below zero.
4. **Outer slopes:** the same test for m₃ − m₂, p < 0.05 and the same direction in both calibrations.

**Expected patterns**, for each group, each reported as met or not. In parentheses: how often it held for the positional parameters of the same 12 models.
1. m₁ errs less often than local GGN on at least 10 models (11).
2. m₂ errs no more often than m₁ on at least 10 models (12).
3. m₁ errs less often than the better of the two constant answers on at least 10 models (12).
4. The check keeps at least half of the comparisons on at least 10 models (11).

**Intervals:** 10,000 resamples of the images, the same for all models, seed 20261226. They hold for these 12 models. Intervals in which the models are resampled as well are given next to them.

**Required next to the main result:** the result by model and by calibration, without BEiT-B and Swin V2-T, without models whose search has not converged, without comparisons whose control failed, without any single model, and the check with the guard (a model that keeps fewer than half of its comparisons is rejected as a whole).

**Exceptions:**
- A model on which S1 or Full does not reach the target is left out of the group and named. If more than two models are missing in a group, the group is not interpreted.
- A model on which Full has not converged stays in the main total.
- No comparison is removed because of the value of its result.
- The analysis is run once, on the complete records.

## 8. What is entered after the first phase
1. Which groups go on, the factor of the targets and the number of steps for each, and the output of the command `gates`.
2. SHA-256 of the measurement code, of the list of E6 images, of the weights and of the vectors S1 and Full for all 12 models.
3. The time of the second lock and the time of the first E6 image.

## 9. What the outcome means for the paper
| Outcome | In the paper |
|---|---|
| Both groups confirmed | The rule also holds for the attention and MLP weights of 12 models. The sentence goes into the abstract, and the limitation to positional parameters is changed |
| One confirmed | The claim is extended only to this one. The other is named in the same sentence |
| None | The claim stays with positional parameters, and the failure is reported in the limitations and the supplement |
| The rule passes, the check does not | The rule carries over, and for the check the paper says that it does not reach the limit on weights |
| A group stopped in the first phase | Reported in the supplement, with the reason |

## 10. Chances, estimated before the test
The estimate starts from the results for positional parameters, once for all 41 models and once for these 12 only:
- Both groups pass the primary test with a chance of more than 98% if the effect is as before, 96 to 98% if it is half as large and about 80% if it is a quarter as large.
- The criterion of the check is riskier: 93 to 97% if errors are as before, and 60 to 68% if they are twice as frequent.

## 11. Input tables
An example of both tables is in the folder `primer/` (the values serve only to test the format).

**`cases.csv.gz`**, one row per model, group, calibration, image and ray (98,304 rows for both groups):
- `model`, `group` (qkv, mlp), `calibration` (layer, output), `image_id`, `ray` (S1, Full)
- `CE0 CE125 CE25 CE50 CE75 CE875 CE1`: loss of the image at t = 0, 1/8, 1/4, 1/2, 3/4, 7/8 and 1
- `L0 L125 L25 L50 L75 L875`: dCE/dt at the same positions, for the calibrated ray (t = 1 is the whole perturbation)
- `G0 G125 G25 G50 G75 G875`: GGN curvature along the ray
- `audit`: PASS or FAIL where the control was made, otherwise empty

**`rays.csv`**, one row per model and group, columns in this order:
- `model`, `group`, `factor` (1, 0.5 or 0.25), `layers`, `dimension`, `weights_sha256`, `S1_sha256`, `Full_sha256`
- `clean_dev_ce`: mean loss on A without a perturbation; `R`: radius of the ball
- `best_100`, `best_200`, `best_400`: mean loss on A of the best start after that many steps, inside the ball (`best_400` empty if not run); `second_100`: the second-best start
- `dev_S1_layer`, `dev_Full_layer`, `dev_S1_output`, `dev_Full_output`: mean loss on A after the calibration
- `rho_S1_layer`, `rho_Full_layer`, `rho_S1_output`, `rho_Full_output`: displacement reached on C
- `seconds`: time for building the rays

Real numbers are written without rounding (Python `repr`).

## 12. Commands
```
python e5b_analysis.py check cases.csv.gz rays.csv             # format and composition only, shows no result
python e5b_analysis.py gates cases.csv.gz rays.csv gates.json  # first phase
python e5b_analysis.py test  cases.csv.gz rays.csv result.json # main test, once
```
`check` may be run at any time. After the main test, `test --rehearsal` on the tables of the first phase gives a descriptive result for the two trial models. It needs numpy, pandas and scipy.

## 13. Changes from the draft of 24 December
- **The lower limit for the rise of the loss (0.01 CE) is dropped.** On 17 of the 41 earlier models Full was below it, and the test was informative there too.
- **The limits of 10 and 90% are widened to 5 and 95%.** The earlier range would have rejected 16 of the 126 previous combinations, among them two of our own Swin-B models on which local GGN erred in 47 and 56% of the comparisons and the slope in less than 1%.
- **The condition that the second start reaches 95% of the first is only recorded.** The test compares two given rays and does not depend on whether Full is the global maximum. This was also so in E5-A.
- **The test images are E6 and not E5,** because the E5 images were already opened in part A.
- **The criterion of the check has no guard by model,** as in the two previous locked tests. The result with the guard is given next to it.
- **The limit of 60 GPU hours is not a condition of the test** but a practical decision of the authors.
