# Non-rotary held-out contrasts and development endpoints

From this directory, using the presentation requirements:

```sh
python replay_nonrotary.py --data nonrotary_E_damage.npz --out nonrotary_replay.csv
python replay_development.py --data development_endpoints.csv --norms ../../results/positional_vector_norms.csv --out development_replay.csv
python verify_sources.py --archives /path/to/original/archives
```

The non-rotary input consists of 16 original per-ray damage arrays reduced to the numeric damage field, in the archived common image order (8,464 per ray). Their source member hashes and original aggregate identities are in `nonrotary_sources.csv`. The extraction check compares arrays exactly to the original NPZ members, checks the AC/E summary link and the archived mean damage. It does not independently reconstruct image ordering from pixels. There are eight paired contrasts (67,712 pairs). Paired t tests and Holm correction are reproduced; intervals use a new fixed seed schedule (331 + model index) with 20,000 paired bootstrap draws, not a claim of recovery of the original random stream. All four significant and four nonsignificant outcomes agree with historical conclusions. The independent intervals differ slightly at some displayed precision. The other 12 rotary contrasts are in `../completion/`.

The development input is 36 historical aggregate clean/perturbed endpoint pairs (six raw-only checkpoint pairs and six checkpoints with both calibrations). The E4 summary digests match the historical E4 result pins; the raw-only sources match the six historical AC summary copies and matched-ray source hashes in the bridge archive. `replay_development.py` subtracts the stored clean mean from the stored perturbed mean, not a new model evaluation. It joins to the previously computed 92 vector norms. This historical partial extraction contains 36 values; the remaining 44 are supplied in `../completion/`. The 12 raw-only panel centered damages were not recorded in the displayed analysis and are not required. Missing values remain empty, not zero. Provenance columns retain source member names and hashes, without private machine paths.

The source verification was executed successfully against 38 distinct archive members. All new results are separate from the original records.
