# Reproduction scope and limitations

## Archived numerical analysis

Use the commands in `README.md`. The root and analysis SHA-256 manifests cover their respective bundled files; line endings are not transformed by Git. The analysis programs regenerate the available numerical outputs from preserved records. Original observations, unresolved references, failed derivative controls and unsuccessful exploratory refits are retained. No new model evaluation is implied by successful CPU replay.

The independent Windows test reported that `--mode all` completed after restoring the analysis manifest. The corrected package includes that manifest. Local Git checkout with `core.autocrlf=true` and the byte-preserving attributes is tested independently. The local full presentation run reached the execution limit during generation; the core replay and stored-record checks completed. This is not a claim of a second complete end-to-end run.

## Experimental replay and external dependencies

| Area | Scope and remaining limits |
|---|---|
| Historical GPU replay | 76 jobs, 975 paired cases, 53,375 scalar comparisons within tolerance, 53,295 exactly equal, seven adverse numerical outcomes reproduced. E2/E3 samples five nodes, not the full adaptive quadrature. Three relocated pilots (293 exact values) use the original system and external inputs. No independent hardware replication has been performed. |
| Fresh GPU execution | Not an end-to-end GPU distribution. Original model checkpoints and legally obtained ImageNet images must be supplied; the model source registry identifies upstream acquisition pages, not independently rehashed downloads. Ray-generation launchers for the full 41-model positional panel are not all available (the independent audit reports 30 missing model generators). The original E5 preflight sources are available in the external source archive; the portable staging and E5 smoke adapter do not cover every launcher. |
| Ray inputs | 200 bundled positional arrays; 72 external E6 tensors in 24 archives (14,061,684,995 bytes). All 24 archives were subsequently rehashed on Windows against the bundled SHA-256 manifest, with zero mismatches. Earlier member-level checks covered four archives and 12 members; collection reports are retained. Eight GGN exports are reserialized and pinned by raw tensor hash. Twelve supplementary E5 arrays remain pin-only. All 24 archives are hosted on GitHub Release v0.22; GitHub-reported SHA-256 digests match all original archive pins. |
| Historical statistical code | Original locked E3, E4 and supplementary E5 programs are included byte-identically under `analysis/source_replay/locked_test/`. Five frozen result JSONs (including both E6 target sizes) reproduced byte-identically; the E6 size-comparison output differs in eight floating-point values by at most 2.7e-15. The source `midray.py` confirms the three-feature contract; earlier independent refits remain preserved. Original source presentation programs and reference outputs are included, but the full local presentation regeneration reached the execution limit. See `analysis/source_replay/source_validation.json`. |
| Statistical intervals | Original E3, E4, E5 and E6 frozen inference is reproducible from the supplied source, including the fixed forecasts and their original criteria. Independent reconstructions are retained as separate checks; some held-out mechanism bootstrap RNG schedules remain unknown. |
| Adaptive diagnosis | E3 original 11,223 accepted / 23 wrong reconciled; stored-node reconstruction gives 11,222 / 22, because 48 Full nodes are absent for one case. E4 fine-grid adaptive reconstruction is incomplete. |
| Mechanistic provenance | 22 paths, 28 held-out contrasts, 80 recorded developmental endpoint changes. The original Swin path warning and the rotary runner digest discrepancy are preserved. Use unrounded values for displayed summaries. |
| Dataset and timing | Complete historical exclusion of E6 images is not established. Timings are archived measurements, not portable benchmark claims. |
| Distribution | Model files, external source archives and weight tensors are not all bundled or hosted. Upstream software versions are recorded; exact vendor commit and equivalence to fresh upstream installs are not established. Original research materials use MIT and CC BY 4.0 within the scope of LICENSING.md. See `LICENSING.md`. |

For specific algorithms, data provenance, commands and audit outcomes see component documentation. Do not substitute checkpoint weights by model name, impute missing observations, or use held-out outcomes for fitting or threshold selection.


## Integrated v0.22 Windows verification

On 2026-12-28, the integrated distribution completed all
19 E2-E6 CPU replay stages. The first execution stopped
at the extended presentation stage because scikit-learn
was absent from the active environment. After installing
the dependency, the remaining stages were resumed with
the original arguments and completed successfully.

The Windows replay used Python 3.12.7, NumPy 2.3.5,
SciPy 1.17.0, pandas 2.2.3, matplotlib 3.10.8,
scikit-learn 1.10.0 and PyTorch 2.14.1.
This is a tested environment distinct from the pinned
analysis requirements.

E7 analysis and inference completed using archived
records and the portable CPU helper. All 24 jobs were
present, with 97,958 resolved and 346 unresolved rays
out of 98,304. The original analytical programs were
executed, but their regenerated aggregate outputs have
not yet been independently compared against the original
FMLE aggregate files.

E7 isolated GPU timing records are historical measurements
on two A images per model/group job. They do not measure
the cost of the dense adaptive reference in isolation.
Timing comparisons are descriptive.

E8 numerical verification completed for all 24 jobs:
12,288 cases, 11,914 resolved references, 374 unresolved
references, zero pending refinements and zero failures
among 384 JVP control cases.
The locked E8 statistical test was not executed.

After the CPU replays, all four distribution manifests
passed, covering 64,801 entries and 45,914 unique files.
This verification preceded the documentation-only update.

All 24 external E6 archives passed SHA-256 verification
on the Windows computer. Their combined size is
14,061,684,995 bytes.

No fresh GPU execution was performed during these
Windows checks. Successful replay does not imply that
every regenerated presentation value is byte-identical
to its historical counterpart.


## Final v5.18 numerical replay (v0.23)
See `analysis/final_v518/README.md`. Run `python reproduce.py --mode final --out <new-external-directory>`. The legacy modes remain unchanged. The final snapshot preserves original E7/E8 plans, measurement code and frozen results; it does not claim fresh GPU replication. Manuscript-specific checks require the original private archive.

## Final v5.18 validation

The final CPU replay completed 11 analytical and presentation invocations, including manuscript-specific checks confirming 1,145 of 1,145 printed values and rows. Four principal numerical JSON outputs contained 8,928 scalar leaves: 8,891 exact and 37 within floating-point tolerance (maximum absolute difference approximately 4.0e-15). All 33 LaTeX tables matched after accounting for line endings. Nine PDF figures were regenerated but were not pixel-identical.

The integrated final mode completed eight programs and checks numerical JSON outputs and table text, not rendered PDF pixels. The manuscript-specific check is skipped without the private manuscript archive. No fresh GPU execution or independent hardware replication is implied.
