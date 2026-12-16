# Installation and dependency status

## Recorded environment

The paper runs recorded Linux x86-64, Python 3.11.17, PyTorch 2.5.1+cu124,
torchvision 0.20.1 and CUDA 12.4 on RTX 4090. The framework's
`development_versions` constants are upstream defaults, not this experiment's
runtime. This repository retains the actual scientific sources and CUDA backend.
The current packaging checks use macOS/CPU and do not establish a fresh GPU build.

Use a CUDA 12.4 development toolkit with `nvcc`, an appropriate NVIDIA driver,
a C++ compiler, Ninja and GLM development headers. In a new environment:

```bash
conda create -n panodf python=3.11.17 -y
conda activate panodf
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -c constraints-paper.txt -r requirements.txt ninja
```

The constraints keep dependency resolution from silently replacing the paper's
PyTorch/torchvision versions. They are a critical-runtime constraint, not a full
historical transitive dependency lock.

## External source dependencies

| Dependency | Source/version evidence | Validation status |
| --- | --- | --- |
| PyTorch / torchvision | 2.5.1+cu124 / 0.20.1 recorded in the run runtime | Historical runtime; not newly GPU-tested here |
| simple-knn | `camenduru/simple-knn` commit `44f764299fa305faf6ec5ebd99939e0508331503`, retained in `Thirdparty/SimpleKNN.py` | Archived source pin |
| SAM 2 | Official `facebookresearch/sam2`; Hiera-small SAM 2.1 checkpoint and `sam2.1_hiera_s.yaml` interface | Exact historical upstream commit not recovered |
| fused-ssim | Official `rahul-goel/fused-ssim`; archived `FusedSSIMMap` interface in `SSIM_RUNTIME_SOURCE.py` | Exact historical upstream commit not recovered |
| MortonEncoding / SPaGS backend | Source included in this repository and bound by the scientific SHA list | macOS did not build CUDA extensions |

The missing historical commits are a real environment gap. A current upstream
HEAD is not claimed to reproduce the original installation. Choose and record
explicit source revisions whose declared requirements admit the constrained
runtime; the command below deliberately requires those values instead of silently
installing an arbitrary future HEAD:

```bash
: "${SAM2_REV:?Set SAM2_REV to an explicitly reviewed commit or tag}"
: "${FUSED_SSIM_REV:?Set FUSED_SSIM_REV to an explicitly reviewed commit or tag}"
python -m pip install --no-build-isolation -c constraints-paper.txt \
  'git+https://github.com/camenduru/simple-knn@44f764299fa305faf6ec5ebd99939e0508331503'
python -m pip install --no-build-isolation -c constraints-paper.txt \
  "git+https://github.com/facebookresearch/sam2.git@${SAM2_REV:?Set an explicit SAM 2 revision}"
python -m pip install --no-build-isolation -c constraints-paper.txt \
  "git+https://github.com/rahul-goel/fused-ssim.git@${FUSED_SSIM_REV:?Set an explicit fused-ssim revision}"
python -m pip install --no-build-isolation ./code/nerficg/src/CudaUtils/MortonEncoding
bash code/tools/install_backend.sh
python tools/check_environment.py --cuda
```

Set `SAM2_REV` and `FUSED_SSIM_REV` to actual reviewed revisions before running
that block. Their historical values are not invented here. The archived
`SSIM_RUNTIME_SOURCE.py` is a comparison record, not a drop-in replacement for a
mismatched compiled extension.

Apex was optional in the archived implementation. Without it, the existing
fused PyTorch Adam fallback is used. This packaging task does not change that
optimizer choice or any training parameter.

## Base checkpoint and checks

Obtain `sam2.1_hiera_small.pt` from the
[official SAM 2 checkpoint instructions](https://github.com/facebookresearch/sam2#download-checkpoints).
Keep it outside Git and point `SAM2_CHECKPOINT` to its actual path. Scene-specific
fusion and Gaussian checkpoints are not distributed in this release; the pipeline
trains fresh per-scene fusion and reconstruction models.

`check_environment.py --cuda` checks the actual Python/PyTorch/CUDA versions,
required imports, and supported `FusedSSIMMap.forward` signatures. A passing
import check alone does not prove training/rendering correctness. The CPU checks
are:

```bash
python tests/check_release.py
python tools/check_environment.py
python tools/verify_dataset.py --help
```

See [VALIDATION.md](VALIDATION.md) for the exact checks completed, including the
steps that have not been executed on a fresh Linux/CUDA installation.
