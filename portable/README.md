# Relocated execution workspace

This layer separates archived scientific inputs from machine-specific model, image and software locations. It is an incremental portability implementation, not a complete GPU distribution. The original execution scripts and numerical evidence remain unchanged. Use Python 3.11+ for staging and a compatible Linux CUDA runtime for GPU execution. Never use `python -O`.

## 1. Stage the verified inputs

From the repository root:

```sh
python portable/stage.py --workspace /path/to/new-workspace \
  --archives /path/to/original-archives \
  --e6-archives /path/to/e6-archives \
  --report /path/to/staging-report.json
```

The original source archives required for this step are named in `experiments/local_only_sources.json`, `registry/recovered_runtime_sources.json` and `registry/e5_model_dependencies.csv`. The staging script verifies 103 bundled source entries, restores nine additional exact historical source/metadata files, restores 200 original positional arrays to their recorded relative locations and recovers nine distinct E5 model backend/configuration files by SHA-256. Historical source bytes with old machine-specific bindings stay in the external workspace, not in the repository. It refuses to overwrite a different existing file. It does not install vendor code, populate model weights or copy ImageNet images. E6 archives are checked by SHA-256 if supplied; they are not unpacked by this command. A successful staging report does not imply GPU readiness.

## 2. Model inventory

`model_checkpoints.csv` has 55 file-to-panel bindings representing 42 distinct byte identities. The E2/E3-11 rows are also used in E4-Known11. Two E2-6 DINO model identities consist of two separate file digests each; they must not be replaced by a single checkpoint. The E6 DINO row identifies the backbone digest, not the complete model and head dependency set. Equal digest values indicate reusable files, not necessarily identical preprocessing or forward implementations. These are the primary panel checkpoint pins, not a full inventory of every historical auxiliary experiment.

```sh
python portable/check_models.py --template /path/to/model-bindings.json
# Fill the JSON values with the paths to the original local checkpoint files.
python portable/check_models.py --bindings /path/to/model-bindings.json
```

The first invocation writes a template and exits with status 2 because no file paths were provided. The second verifies supplied files against the original digests; a missing file or digest mismatch also exits with status 2. Do not substitute different weights that merely share a model name. Upstream acquisition pages are listed in `model_sources.csv`. These are not verified byte-identical downloads; use the original SHA-256 pins for every binding.

## 3. E5 relocated smoke replay

An experimental adapter is provided for a single original E5 image, both calibrations, both perturbation directions and the original four nodes and endpoints. It checks 64 scalar values, the classification decisions and the numerical audit where performed. It verifies the original code, model, calibrated and native vectors, image and archived reference before measuring. It rebinds the exact original preflight module's path globals and in-memory model path fields without rewriting its byte-pinned source or manifest. Provide the full compatible original vendor tree and legacy timm 0.3.2 runtime directory; the three pinned backend files alone do not constitute that tree. Example:

```sh
python portable/e5_smoke.py --workspace /path/to/new-workspace \
  --model deit_P1 --index 0 \
  --checkpoint /path/to/original/checkpoint.pth \
  --vendor /path/to/vendor-tree \
  --timm-root /path/to/legacy-python-packages \
  --imagenet /path/to/imagenet/val \
  --report /path/to/new-report.json --check-only
```

Remove `--check-only` only after the input checks succeed and use a new report path. The check-only mode does not perform GPU execution. The adapter enforces the original timm version and records the actual PyTorch build and GPU, so a pass with a different PyTorch build would be an additional environment test, not proof of identical software. See `UPSTREAM.md` and `runtime_profiles.json` for historical software versions, and `../REPRODUCIBILITY.md` for scope.

## Observed staging validation

Staging was executed in a clean separate workspace and repeated without replacing different files. All 103 bundled source entries, nine external source entries, 200 positional vectors, and nine distinct E5 configuration/backend files matched their pins. Four available E6 archives were independently rehashed. The other 20 archive bytes are not in the local validation environment. All three stored GPU comparison checkers were rerun successfully. The E5 adapter has been syntax checked and its archived image/reference bindings verified for all 144 selected cases, but it has not yet executed on a GPU or with actual external model weights in the relocated workspace. Representative relocated pilot evidence is described below.

## External runtime archive

Run `python portable/stage_runtime.py --archive /path/to/FR_Runtime_Dependencies.tar.gz --dest /path/to/new-runtime` to validate and restore the exact runtime trees without historical logs. See `runtime_archive.json` for the inventory and `runtime_validation.json` for the local staging test. This is not a complete system software lock or a GPU execution test. The vendor archive is not bundled.

## Relocated E5 execution evidence

The one-image deit_P1 pilot used reconstructed runtime libraries and copied pinned source/rays on the original H200 system. All 64 scalar comparisons, 12 classification decisions and two audit outcomes matched. Run `python portable/evidence/e5/verify.py` to check the stored evidence. This pilot was executed with the FMLE inline launcher, not the repository adapter itself; checkpoint and ImageNet remain external. The 1.0.19 and 1.0.22 branches have also passed representative relocated GPU pilots (153 and 76 exact scalar comparisons). Run `python portable/evidence/e46/verify.py` to verify the stored evidence. The three pilots use the original system software and external model/image locations; they do not test all portable launchers or a fresh installation.

## E6 archive verification and retrieval

```sh
python portable/e6_archives.py verify --directory /path/to/e6-archives
python portable/e6_archives.py fetch --directory /path/to/e6-archives --tag v0.22 --name FR_E6_augreg_vit_small_qkv.tar.gz
```

`fetch` uses an authenticated GitHub CLI session and checks both the expected size and SHA-256 before accepting an asset. Omit `--name` to select all archives. The release tag must be the actual published tag; the tool does not create a release or assume that assets are already online.

All 24 E6 assets are hosted at https://github.com/djokobandjur/vit-finite-radius/releases/tag/v0.22. Their GitHub-reported SHA-256 digests match the original archive manifest.
