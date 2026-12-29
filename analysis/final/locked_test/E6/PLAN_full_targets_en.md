# DECOUPLING E5-B: follow-up at the full targets

Translation of `PLAN_full_targets.md`, made after the test. The Serbian text is the one that was locked.

Plan of 27 December 2026, locked at 08:56 (UTC+1). The run was started shortly before (reported at 08:51), and no outcome at the full targets was read before the lock. The result at a quarter of the targets is known.

| Code | SHA-256 |
|---|---|
| `e5b_analysis.py`, unchanged from the main test | `6daea320293544ec393c8aa41ecad0252e373ad2e38b4309f7e40e65363d55d6` |
| `e5b_full_targets.py`, supplementary | `c83d8c9e21f4d00dfdf3a55ee39fc7a5d14ebe26862a34eee65cd27b1ed30cd9` |

## 1. Question
The main test used a quarter of the targets. There local GGN errs in only 1.40% (QKV) and 0.92% (MLP) of the comparisons, so the gain of the rule is small as well. For changes four times as large we ask:
- how often local GGN gets the order wrong
- whether the slope in the middle still corrects it
- whether the check stays below the limit of 2%

## 2. What is the same and what is new
**The same:** the 12 models, QKV and MLP, the vectors S1 and Full (same digests), the 1,024 images of E6, both calibrations, the positions on the ray, double precision, the rule, the check, the criteria and the analysis code.

**Only the length is new.** S1 and Full are scaled on C to 0.03 (outputs of the perturbed layers) and to 0.05 (centered class logits), within 2·10⁻⁵. In `rays.csv` `factor` is 1, and the mean loss on A and the displacement reached on C are measured again.

## 3. What this is not
- **It is not a new independent test.** Images, models and directions are the same, and the outcome at a quarter of the length is known. The paper calls it a follow-up of the fourth test and does not count it as a fifth one.
- **Full is not the strongest ray here.** It was sought in a smaller ball, so at the full length it is the same direction, only lengthened. The comparison of two given rays does not depend on this.
- **The size condition of the first phase (0.08 CE) does not apply here.** It is the reason why the targets were reduced, and now we examine the larger changes. The rise of the loss is given for every model.

## 4. Criteria
They are those of Section 7 of the main plan, computed by the same code, separately for QKV and MLP.
- **Primary:** m₁ errs less often than local GGN. Exact sign-flip test over models with Holm's correction, p < 0.05, same direction under both calibrations.
- **Secondary 1:** the check keeps at least two thirds, and the upper 95% bound for the errors among the kept is below 2%.
- **Secondary 2 to 4:** m₂ against m₁, the check against the margin, m₃ against m₂.
- **Four expected patterns,** each on at least 10 of the 12 models.

The supplementary code adds the comparison with the short rays: the curve of the error from 1/16 to the full length, the exponents of growth, the integrated GGN, the errors by size of the difference and by rise of the loss. It decides nothing except one wording in Section 5.

## 5. What the outcome means for the paper
| Outcome | In the paper |
|---|---|
| Primary criterion met in both groups | The rule holds on weights at the full targets too |
| Primary criterion not met in a group | In the abstract and in Section 8 the advantage holds for that group only for small changes |
| Error of local GGN: whole 95% interval above 5%, in at least one group | For that group the paper may say that local geometry errs noticeably on weights too |
| Otherwise | It remains that local geometry is a good guide on weights and that the gain is small in absolute terms |
| Secondary 1 not met | This stands in the same sentence as the rule |

The numbers for both lengths enter the paper whatever the outcome. The limit of 5% is a convention and decides only the wording.

## 6. Forecast, written down before the result
| | QKV | MLP |
|---|---|---|
| Local GGN errs | 3 to 9% | 2 to 5% |
| Slope in the middle errs | 1 to 3% | 0.3 to 2% |

The forecast combines two estimates. The first is the growth of the error from a quarter to the full length of positional rays, 2.2 to 3 times for local GGN and 4 to 7 times for the slope. The second is a polynomial continuation of the measured slopes. On positional rays it overestimates the error of local GGN 1.3 to 1.6 times, so this estimate is reduced here by as much.

## 7. Rules
- The analysis is run once, on the complete tables: first `check`, then `test`, then the supplementary code.
- A model on which a ray does not reach the target is left out of that group and named. If more than two are missing, the group is not interpreted.
- If more than 10% of the slope controls fail for a model, its measurement is repeated before the analysis, as in the main test.
- No comparison is removed because of the value of its result.
- If an error is found in the code, the results before and after the correction are both given.

## 8. Commands
```
python e5b_analysis.py check cases_full.csv.gz rays_full.csv
python e5b_analysis.py test  cases_full.csv.gz rays_full.csv result_full.json
python e5b_full_targets.py cases_quarter.csv.gz rays_quarter.csv cases_full.csv.gz rays_full.csv extension.json
```
The tables have the same form as in the main test (Section 11 of the main plan). Both programs were tried on invented data in this form.
