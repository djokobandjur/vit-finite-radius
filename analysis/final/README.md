# Final numerical reproduction

Run from the repository root with Python 3.12 in a dedicated environment:

```sh
python -m pip install -r analysis/final/requirements-replay.txt
python reproduce.py --mode final --out ../final-replay
```

Eight analysis and presentation programs regenerate the outputs listed in outputs.json. Stored reference outputs are removed from the working copy before execution. JSON and CSV numerical values are compared with relative tolerance 1e-9 and absolute tolerance 1e-12; generated table text is compared exactly after newline normalization. Figures are checked for fresh nonempty PDF output, not visual equivalence. Three archived tables (diagnosis, heldout, paths) are preserved inputs, not regenerated outputs. No manuscript is required or distributed. No fresh GPU execution is performed. The replay environment follows the previously successful CPU environment; requirements.txt preserves the source dependency declaration.
