# GPU measurement replay evidence

The original-layout runner was executed on NVIDIA H200 GPUs (PyTorch `2.8.0a0+5228986c39.nv25.06`, CUDA 12.9). The 42 job reports are preserved without editing. `references/` contains the 652 original historical JSON records independently recovered from the source archives and matched by exact SHA-256. The source archive/member mapping is in `reference_index.json`. Worker logs are intentionally excluded to avoid publishing machine identifiers.

Run `python verify.py` with Python 3.11+ (standard library only, without `-O`). This independently checks job and case coverage, reference file identities, numeric CE/L/G/endpoint and E5 score comparisons, and recorded audit outcomes. It does not run a GPU or independently attest that the supplied reports were generated on a particular machine.

- E5: 18 checkpoints, 4 image indices per checkpoint, 2 calibrations, 144 paired cases; 4,608 scalar comparisons. 72 performed mode-level audits.
- E6: 12 checkpoints, QKV and MLP, 3 amplitudes, 2 calibrations, 4 indices per combination plus indices 400 and 500 for BEiTv2 MLP at amplitude 1.0; 580 paired cases, 22,040 scalar comparisons, 584 performed ray-level audits. Both historical failed audit outcomes were reproduced (S1 at index 400/output and index 500/layer). A matching failed audit is not a successful numerical audit.

All 26,648 compared scalar values are numerically equal to their historical JSON values. The original tolerances were absolute 1e-9 and relative 1e-6. The half-target amplitude is descriptive. This is targeted repeat measurement on the original execution environment, not independent hardware/platform replication, full-image evaluation, PGD regeneration, GGN recomputation, or an end-to-end portable installation test. The original runner expects the original experiment directory layout; `verify.py` is the portable evidence checker. E2–E4 GPU replay is not covered.

Source upload SHA-256: `59a502e4f9597dc3678fe70e804eb2c3a222ba7b62a3201cbd5a60e7570c247f`. Original runner SHA-256: `9dc63155420bd42a7e3e93d8694364bcd08454421bdb8572f861c25f2de22358`.
