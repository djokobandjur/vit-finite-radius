# Finite-radius positional perturbations — E4 reproduction

This package reconstructs the 12,288 and 22,528 production comparisons from two original E4 result archives. It excludes pilot records, checks the three stored receipt digests for every production comparison and the two predecessor links, and recomputes the ordering rules using the archived measurements. It checks model/ray pin consistency within each model and the shared 1,024-image index. The image index is reconstructed from case records; it is not the original byte-identical dataset manifest.

## Run

Python 3.11+ with NumPy and pandas. From the package root:

```sh
python analysis/extract_e4.py E4_6 /path/to/DECOUPLING_E4_New6_Complete_20261222T205014Z.tar.gz data
python analysis/extract_e4.py E4_11 /path/to/DECOUPLING_E4_Known11_Complete_20261225T055909Z.tar.gz data
python analysis/e4_bootstrap.py data/E4_6.csv.gz results/E4_6_bootstrap.json
python analysis/e4_bootstrap.py data/E4_11.csv.gz results/E4_11_bootstrap.json
sha256sum -c SHA256SUMS
```

The source feature grid is (0, 1/8, 1/4, 1/2). The slope at 3/4 is read from the stored Adaptive-B observations, not inferred from the feature index. The clean-point and half-point Hessian terms use the full directional Hessian. Ties count as errors. Integrated GGN ordering statistics use only resolved references. All other ordering statistics include unresolved reference cases. The archived reference integrals are used as stored; dense reference nodes are not present in these per-case summaries and are not reintegrated here. The original frozen analysis is now included in `../source_replay/locked_test/E4_known11/`; the bootstrap here is independently implemented, with 10,000 shared-image resamples, seed 20261227 and a fixed observed margin-matched mask. The original reference labels and data are unchanged. No model forwards or GPU computation were performed. The archives' receipt hashes check internal consistency, not independent checkpoint origin.

The E5 source collection contains historical vectors and source code, not the completed E5 production comparisons. Its reported 508 copied members were checked against the recorded SHA-256 digests. Those historical files are not distributed in this package. Model weights and image bytes are not included.
