# E7/E8 numerical replay extension

Extract alongside the v0.21 core and source packages. This extension has its own manifest; the existing v0.21 manifests and entry points are unchanged. Python 3.11+, numpy, scipy, pandas. Verify from this directory. For analysis, copy the extension to a separate workspace outside the repository and execute the analysis commands in that copy.

```sh
python verify.py
python e7/analysis.py main
python e7/inference.py main
python e8/e8_analysis.py check e8/results/main
# Run only when the locked analysis is intended:
python e8/e8_analysis.py test e8/results/main e8_locked_results.json
```

E8 check was executed during packaging; the locked test was not. E7 statistical scripts are supplied but were not executed during packaging. The E7 core helper is a portable CPU-only replacement; GPU measurement code and original manifests are preserved in the separate private provenance package. E7 benchmark records include endpoint, clean, GGN, Hessian, m1, m2 and IG5; no isolated dense-reference timing is present in the benchmark implementation. GPU reruns require historical runtime, checkpoints, ImageNet and E6 rays; this extension is not a validated portable GPU launcher. Original logs and machine-specific paths are retained only in the private provenance package.


## Subsequent Windows verification

On 2026-12-28, both E7 analytical programs completed
successfully in an external workspace.

- Model/group jobs: 24.
- Image evaluations: 24,576.
- Perturbation rays: 98,304.
- Resolved references: 97,958.
- Unresolved references: 346.

The E8 numerical check also completed successfully
in an external workspace.

- Model/group jobs: 24.
- Real-edit cases: 12,288.
- Resolved references: 11,914.
- Unresolved references: 374.
- JVP control cases: 384.
- Failed JVP controls: 0.
- Pending refinements: 0.

The E8 locked statistical test was not executed.
No new GPU measurements were performed.

The original statement above about execution during
packaging describes the earlier packaging stage, not
the subsequent Windows verification.
