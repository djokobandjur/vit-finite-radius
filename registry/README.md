# Perturbation input registry

The CSV indexes 272 primary inputs: 92 calibrated E2/E3/E4 vectors, 108 E5 arrays, and 72 E6 weight-space inputs (24 GGN directions, 24 S1 rays, 24 Full rays). Archive paths are relative member names, not public download URLs.

All positional member hashes were recomputed locally. E6 collection reports were matched against the earlier ray pins and GGN preparation records. Four E6 archives and their 12 tensor members were rehashed locally. The remaining 20 E6 archives are recorded from remote collection evidence and have not been locally rehashed. Eight GGN files were reserialized; their original raw tensor hash, rather than their serialization hash, establishes the reported tensor identity. Empty CSV fields denote metadata not established in this verification.

`native_norm` denotes the norm expected from the original registry, not a new measurement. `original_serialization` refers to the matched original file pin. No GPU evaluation was performed. The archive verification and retrieval utility is `../portable/e6_archives.py`.

Verify archive files with `sha256sum -c E6_Archives.sha256` in the directory containing the E6 archives. The manifest references files not included in this metadata-only package.

The registry now also includes 108 primary E5 arrays, independently verified against the original runtime manifest (file and raw FP32 SHA-256). Twelve supplementary E5 arrays remain pin-only in `e5_ray_pins.csv`.
