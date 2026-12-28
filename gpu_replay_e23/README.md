# E2/E3 GPU measurement replay evidence

Targeted same-environment measurement replay on NVIDIA H200: 17 jobs, 28 panel/checkpoint combinations, 112 paired cases, two rays, five fixed nodes per ray, and five scalar quantities per node. All 5,600 scalar comparisons are within the preselected tolerance `1e-9 + 1e-6 * abs(reference)`; 5,520 are numerically equal. All 80 nonexact comparisons belong to the DINO APE checkpoint in E2-6 (40 residual Hessian contributions and 40 full second derivatives); the largest absolute deviation is 2.444232038989469e-10. CE, first derivative and GGN values match exactly throughout. The largest error-to-tolerance ratio is 0.014692408853929527. The numerical cause of these small differences has not been independently established.

The 17 job reports and the pilot are retained byte-for-byte. All 112 historical JSONs were independently recovered from three original result archives, including the split E3 archive; their identities and original members are recorded in `reference_index.json`. The pilot repeats cases in the main selection and is not counted twice. Worker logs are excluded.

Run `python verify.py` with Python 3.11+ (standard library only; without `-O`) from any directory to independently compare the stored values and check the historical file digests, job coverage and pilot. The original-layout runner is retained for provenance and requires the original execution environment. The checker does not establish that the recorded GPU environment was independently observed.

Only the selected measurement nodes are replayed. This is not a rerun of the full original adaptive quadrature, its derivative audits, perturbation generation, complete image panels or a portable GPU installation.
