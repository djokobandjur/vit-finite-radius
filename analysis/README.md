# Finite-radius ordering — CPU replay collection

This collection integrates the four previously prepared analysis packages without modifying their numerical records or original frozen analysis programs. It covers 247,808 archived ordering comparisons, including 49,152 descriptive half-target weight comparisons, 22 development-loss paths and 4,352 paired timing measurements. It is an analysis-only staging collection, not a complete GPU experimental implementation.

## Quick start

Python 3.11+; the dependency versions below were used for the integrated CPU check. Python 3.12 is recommended.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py --out replay_output
```

The entry point verifies the included files, recomputes the stored per-comparison ordering counts, checks paired timing summaries, and runs the included E4 independent bootstrap, original E5 and E6 analysis programs, and the E5 supplementary replay. It checks results against their recorded reference summaries. New outputs are kept separately from the inputs. Do not run with Python optimization (`-O`), which disables assertions in the original analysis code.

For independent re-integration of the development-loss paths and re-extraction of timing pairs, provide the four original result archives named in `mechanism_benchmark/results/replay_summary.json`:

```sh
python replay.py --out replay_output --archives /path/to/original/archives
```

Without that option, only the archived derived path table is checked; the raw quadrature nodes are not bundled. The original timing measurements are summarized, not rerun on hardware.

## Contents

| Directory | Scope | Comparisons or paths |
|---|---|---:|
| `e2_e3_e6/` | E2, E3 and weight perturbations at quarter, half and full target | 176128 |
| `e4/` | Two E4 positional cohorts | 34816 |
| `e5/` | E5 positional cohort, original per-image records and analysis | 36864 |
| `mechanism_benchmark/` | Mean-loss path integrals, paired method timings | 22 paths; 4352 pairs |

Each directory retains its own source identities and instructions. Half-target weights are descriptive and are not run through the frozen confirmatory test. Unresolved numerical references and failed derivative controls are retained. Bootstrap and model-level inference are conditional on the recorded panels. A replay of archived results is not a new independent experimental test.

## Reproduction scope

See `../REPRODUCIBILITY.md` for integrated scope and remaining dependencies. Source archives for extraction and raw quadrature replay are external.
