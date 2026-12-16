# Installation provenance and validation scope

The ordered installation commands, official project links, checkpoint download
and environment checks are maintained in [README.md](../README.md#installation).
Run that single sequence from the repository root in a dedicated environment;
this file records the version evidence and remaining limits.

## Recorded runtime and installed packages

The paper runtime recorded Linux x86-64, Python 3.11.17, CUDA 12.4 and RTX 4090.
The retained training environment's installed metadata and version files were
read on 2026-12-16 and confirm PyTorch **2.5.1+cu124**, torchvision
**0.20.1+cu124**, **SAM-2 1.0** and **fused-ssim 1.0.0**.
Package versions do not identify immutable source commits.

The [official PyTorch previous-version instructions](https://pytorch.org/get-started/previous-versions/#v251)
provide the 2.5.1/0.20.1 cu124 wheel pair used by the README.
`constraints-paper.txt` protects that pair and NumPy <2; it is not a complete
historical transitive dependency lock. Build the included MortonEncoding and
SPaGS extensions against the selected PyTorch/CUDA toolkit. No separate
NeRFICG/SPaGS installation or replacement renderer is required.

## Source revisions used in the README examples

| Dependency | Checked source | Actual evidence |
| --- | --- | --- |
| simple-knn | [`camenduru/simple-knn@44f7642`](https://github.com/camenduru/simple-knn/tree/44f764299fa305faf6ec5ebd99939e0508331503) | Exact install pin retained in `Thirdparty/SimpleKNN.py`; uses `distCUDA2` |
| SAM 2 | [`facebookresearch/sam2@2b90b9f`](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) | Installed builder, small YAML, `sam2_base.py`, `image_encoder.py` and `hieradet.py` are byte-identical to this official source |
| fused-ssim | [`rahul-goel/fused-ssim@a7c48d6`](https://github.com/rahul-goel/fused-ssim/tree/a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38) | Installed `fused_ssim/__init__.py` and archived `SSIM_RUNTIME_SOURCE.py` are byte-identical to this official source |

The installed SAM 2 and fused-ssim `direct_url.json` records name local source
directories, with no VCS commit IDs. Their exact **historical installation
commits remain unconfirmed**. The README's explicit upstream pins were checked
for source interfaces and declared requirements, not newly installed/built on
Linux/CUDA. Do not describe them as recovered historical pins or a fully tested
new environment. No separate fork is indicated by the checked Python source;
matching Python source alone does not verify the original CUDA build sources.

SAM 2 requires Python >=3.10, torch >=2.5.1 and torchvision >=0.20.1; fused-ssim
requires Python >=3.8 and torch >=2.0. These accept the recorded runtime.
Ordinary dependencies remain in `requirements.txt`, and the SAM 2 installer
also installs its declared Hydra/iopath dependencies. `--no-build-isolation`
uses the selected PyTorch when compiling extensions.

## Required model and SSIM interface

The code calls `sam2.build_sam.build_sam2()` with
`configs/sam2.1/sam2.1_hiera_s.yaml` and **`sam2.1_hiera_small.pt`**, retains the
frozen image encoder, and reads its 256-channel `backbone_fpn` output. The
[official weight instructions](https://github.com/facebookresearch/sam2#download-checkpoints)
are separate from package installation; the README downloads only this small
checkpoint and passes its path through `--sam2-checkpoint` / `--base-checkpoint`.

`Methods/PanoDF/CosineLosses.py` directly uses `FusedSSIMMap.apply()` with native
same padding, train=True and spatial_dims=2, then cosine-reduces the full map.
A scalar-only SSIM implementation is insufficient. The checked source exposes
`forward(ctx, C1, C2, img1, img2, padding, train, spatial_dims)`, one of the three
signatures accepted by the unchanged training/environment checks.
`SSIM_RUNTIME_SOURCE.py` remains a comparison record, not an alternative
compiled extension or a file to copy over an arbitrary installation.

Apex is optional; the existing Gaussian optimizer falls back to fused PyTorch
Adam when Apex is absent. Evaluation of existing renders uses the unchanged
NumPy/Pillow/OpenCV kernel and does not need these training extensions or base
weights. GUI and SAM 2 demo/notebook extras are not required for headless runs.

`check_environment.py --cuda` checks versions, CUDA availability, imports and the
map signature, not full training. This documentation pass performed read-only
runtime/source comparison and local lightweight checks; no GPU installation,
training, CUDA build or checkpoint rendering was run. Earlier validation is
recorded in [VALIDATION.md](VALIDATION.md).
