# Upstream software and checkpoint sources

Historical runtime profiles are recorded in `runtime_profiles.json`; the observed PyTorch build is `2.8.0a0+5228986c39.nv25.06` (CUDA 12.9, NVIDIA H200). For CPU numerical reproduction use the pinned analysis requirements, not these GPU environments.

| Historical branch | Upstream source / package version |
|---|---|
| E2/E3 Known11 and E4 | [timm](https://github.com/huggingface/pytorch-image-models), `timm==1.0.19` |
| E2 Bridge6 and E6 | [timm](https://github.com/huggingface/pytorch-image-models), `timm==1.0.22` |
| E5 | [timm](https://github.com/huggingface/pytorch-image-models), `timm==0.3.2` |
| RoPE-ViT | [NAVER RoPE-ViT](https://github.com/naver-ai/rope-vit); historical vendor file digests in `runtime_archive.json` |
| DINOv2 | [Meta DINOv2](https://github.com/facebookresearch/dinov2) |
| MoCo v3 | [Meta MoCo v3](https://github.com/facebookresearch/moco-v3) |

`model_sources.csv` maps each primary checkpoint binding to an upstream family/model page or to an author-trained file. Links generated from known model identifiers are acquisition candidates, not a certification of byte identity. Always run `check_models.py` with the original file pins. The runtime archive remains an optional source of exact historical files, especially for forensic replay. It is not required for CPU analysis. Upstream version numbers are not proof of identical vendor bytes; the exact NAVER commit and complete environment lock are not established from the supplied records. See `../LICENSING.md`.

The recovered source registry supplies Hugging Face model identifiers for the 18 later checkpoints; 19 bindings (including one repeated weight-space checkpoint) now use those model pages. All 41 positional checkpoint pin rows and 92 calibrated positional vector pins match the corresponding source registry. This checks recorded identities, not fresh model downloads.
