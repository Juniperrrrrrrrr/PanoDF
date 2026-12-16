# PanoDF

**PanoDF: Panoramic Distractor-Free Reconstruction via Geometry-Aware Feature Fusion**

PanoDF fuses frozen SAM 2 features from multiple spherical orientations to
supervise a static mask for panoramic Gaussian reconstruction. The paper
configuration uses a **white background**, **2880×1440 CNN input**, and
**cosine-area weighting of all five reconstruction/mask losses**. Fusion is
pretrained independently for each scene for 1,000 steps, then frozen during
30,000 reconstruction steps.

## Data and requirements

The repository contains code, twelve main configurations, four direction-ablation
configurations, exact split lists, and input-geometry checksums. It does not
include trained scene checkpoints or the SAM 2 base weights.

- [Data access, scene coverage, layout and checksums](docs/DATA.md)
- [Installation and external dependency version status](docs/INSTALL.md)
- [Checks actually performed and remaining validation limits](docs/VALIDATION.md)
- [Direction ablations and the single-branch position encoding](docs/ABLATIONS.md)

[Download the public data core on Google Drive](https://drive.google.com/drive/folders/1kkDo2mJehD4JOgET2g6ZGry2O7sSH7kn):
**City, Balloons, Park and Building**, approximately 1.92 GB in five ZIPs including
metadata. Public listing and anonymous download access have been verified.
The other eight scenes use the official OmniLocalRF data entry; their
paper-specific archived initialization and evaluation resources are not being
rehosted without redistribution permission. See the per-scene access table and
exact download-validation scope in [DATA.md](docs/DATA.md).

## Installation

Run the commands below from the repository root in a dedicated **Linux/NVIDIA
CUDA** environment. The recorded runtime is Python **3.11.17**, PyTorch
**2.5.1+cu124**, torchvision **0.20.1+cu124** and CUDA **12.4**. Install the
[CUDA 12.4 toolkit](https://developer.nvidia.com/cuda-12-4-0-download-archive),
a compatible NVIDIA driver, Git and a CUDA-compatible C++ compiler first;
`nvcc --version` must resolve to the intended toolkit. The PyTorch wheel alone
does not provide the compiler needed to build this project's CUDA extensions.

### Main dependencies

| Dependency and source | Used for | Version/source status |
| --- | --- | --- |
| [PyTorch and torchvision](https://pytorch.org/get-started/previous-versions/#v251) | Tensor operations, optimization and image I/O | Recorded `2.5.1+cu124` / `0.20.1+cu124`; use the official cu124 wheels below |
| [SAM 2](https://github.com/facebookresearch/sam2) | Frozen Hiera-small image encoder, using `build_sam2()` and `image_encoder`'s `backbone_fpn` | Installed package `SAM-2 1.0`; SAM 2.1 small config and weights |
| [fused-ssim](https://github.com/rahul-goel/fused-ssim) | Differentiable full SSIM map before cosine-area reduction in the reconstruction loss | Installed `1.0.0`; requires the `FusedSSIMMap` API, not just scalar `fused_ssim()` |
| [simple-knn: project-pinned source](https://github.com/camenduru/simple-knn/tree/44f764299fa305faf6ec5ebd99939e0508331503) ([original upstream](https://gitlab.inria.fr/bkerbl/simple-knn)) | `simple_knn._C.distCUDA2` for initial Gaussian scales | Exact source pin from `Thirdparty/SimpleKNN.py` |
| [NeRFICG](https://github.com/nerficg-project/nerficg), [SPaGS](https://junboli-cn.github.io/spags/) and MortonEncoding | Framework, panoramic rasterizer and spatial indexing | Required source is already bundled; build the local extensions below |

The ordinary Python dependencies are listed in [requirements.txt](requirements.txt).
The source pins for SAM 2 and fused-ssim below were **reviewed on 2026-12-16**:
the installed SAM 2 builder, small config and three backbone/base files, and the
complete fused-ssim Python module, match those official revisions byte for byte.
Their declared requirements admit the recorded Python/PyTorch/torchvision
versions. The original installations were from local directories and did not
record Git commit IDs; these are checked source examples, **not recovered
historical install pins or a freshly validated CUDA build**. Details are in
[INSTALL.md](docs/INSTALL.md).

### Install packages and build extensions

```bash
conda create -n panodf python=3.11.17 -y
conda activate panodf
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -c constraints-paper.txt -r requirements.txt \
  'setuptools>=61.0' wheel ninja

python -m pip install --no-build-isolation -c constraints-paper.txt \
  'git+https://github.com/camenduru/simple-knn@44f764299fa305faf6ec5ebd99939e0508331503'
python -m pip install --no-build-isolation -c constraints-paper.txt \
  'git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4'
python -m pip install --no-build-isolation -c constraints-paper.txt \
  'git+https://github.com/rahul-goel/fused-ssim.git@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38'
python -m pip install --no-build-isolation \
  ./code/nerficg/src/CudaUtils/MortonEncoding
bash code/tools/install_backend.sh
```

[constraints-paper.txt](constraints-paper.txt) prevents dependency resolution
from replacing the recorded PyTorch/torchvision pair. `--no-build-isolation`
lets the extension builds use that installed PyTorch. The backend script
reinstalls **this checkout's** SPaGS backend in the active environment; use it
rather than substituting another renderer or an upstream framework installation.

[NVIDIA Apex](https://github.com/NVIDIA/apex) is optional: without it, the
existing Gaussian optimizer uses fused PyTorch Adam. GUI/W&B and SAM 2 notebook,
video-demo or training extras are not required by the archived headless runs.
PanoDF uses the frozen SAM 2 **image encoder**, not its promptable mask decoder;
SAM 2's optional connected-components postprocessing is not part of this path.

### Obtain the SAM 2 base weights

Installing the SAM 2 package does **not** download the base checkpoint. Follow
[the official checkpoint instructions](https://github.com/facebookresearch/sam2#download-checkpoints)
or download only the required **SAM 2.1 Hiera-small** weights:

```bash
mkdir -p weights
curl --fail --location \
  --output weights/sam2.1_hiera_small.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt
export SAM2_CHECKPOINT="$PWD/weights/sam2.1_hiera_small.pt"
```

The matching package config is **`configs/sam2.1/sam2.1_hiera_s.yaml`**, the
reconstruction/pretraining default. `Features.py` loads it with `build_sam2()`.
To use an existing download, set `SAM2_CHECKPOINT` to its absolute path.
`prepare_run.py --sam2-checkpoint` writes it into the run config;
`train_fusion.py --base-checkpoint` loads the same base model. Per-scene fusion
weights are trained separately by the commands below. Third-party base weights
and scene checkpoints are not uploaded to this code repository.

### Lightweight checks and evaluation-only use

```bash
python tools/check_environment.py --cuda
python tests/check_release.py
```

The first checks the runtime, CUDA availability, extension imports and supported
`FusedSSIMMap.forward` signature. The second performs the existing CPU source,
configuration and mathematical checks. They do not constitute complete training
or a fresh GPU forward/backward reproduction.

To evaluate **already rendered ERP images**, the guarded WS-PSNR/WS-SSIM path
needs only NumPy, Pillow and OpenCV; it does not load SAM 2, a checkpoint or the
CUDA rasterizer. In a separate Python environment, install:

```bash
python -m pip install -c constraints-paper.txt 'numpy<2' Pillow opencv-python
python tools/evaluate_guarded.py --help
```

Then use the existing manifest/evaluation commands below. Re-rendering a Gaussian
checkpoint still needs the CUDA rendering stack; it is not evaluation-only use.

## Prepare a scene

Start in the repository root after installing the dependencies. Unzip the metadata
and selected scene archives into the same `paper_bundle` directory. An example
using Balloons (`emerald_crossing_balloon_groups`) is:

```bash
export BUNDLE_ROOT=/path/to/paper_bundle
export DATASET_ROOT="$PWD/work/inputs/emerald_crossing_balloon_groups"
export SAM2_CHECKPOINT="$PWD/weights/sam2.1_hiera_small.pt"
export RUN_DIR="$PWD/work/runs/emerald_crossing_balloon_groups"

python tools/verify_dataset.py --bundle-root "$BUNDLE_ROOT" \
  --scene emerald_crossing_balloon_groups
python tools/export_training_inputs.py --bundle-root "$BUNDLE_ROOT" \
  --scene emerald_crossing_balloon_groups --output "$DATASET_ROOT" --copy-images
python tools/prepare_run.py \
  --config configs/main/emerald_crossing_balloon_groups.yaml \
  --dataset-root "$DATASET_ROOT" --sam2-checkpoint "$SAM2_CHECKPOINT" \
  --run-dir "$RUN_DIR"
```

The unchanged loader receives `images/`, `reconstruction.json`,
`reconstruction.ply`, and the locked `split_manifest.json`. Input export copies
original bytes; it does not reconstruct geometry, rename frames or change scale.
Building requires the archived **0.1-scale** initialization. Evaluation masks and
clean/pseudo-reference images are separate resources, not training supervision.

## Fusion pretraining and reconstruction

```bash
python code/tools/train_fusion.py \
  --train-manifest "$RUN_DIR/fusion_train.json" \
  --validation-manifest "$RUN_DIR/fusion_validation.json" \
  --base-checkpoint "$SAM2_CHECKPOINT" --output "$RUN_DIR/fusion" \
  --steps 1000 --rotations 3 --max-height 1440 --learning-rate 0.001 --seed 42
python train_scene.py --run-dir "$RUN_DIR"
```

Always supply **`--max-height 1440`** for the paper setting. The retained historical
argument default is 960. The 256/512 scales refer to square SAM 2 crops, not the
full ERP input width. The encoder stays frozen; the shared scalar-score CNN has
27,009 parameters and an 8-channel spherical position encoding.

A completed run includes `run/checkpoints/final.pt`, `final_mask.pt`,
`render/test_30000/`, `training_complete.json`, and a separate `fusion/` checkpoint,
log and timer. Use a new run directory for each scene/configuration.

For checkpoint rendering without training:

```bash
python tools/render_erp.py --run-dir "$RUN_DIR" --output "$PWD/work/rerender"
```

## Evaluation and timing

```bash
python tools/make_metric_manifest.py --bundle-root "$BUNDLE_ROOT" \
  --scene emerald_crossing_balloon_groups --renders "$RUN_DIR/render/test_30000" \
  --label PanoDF --output "$PWD/work/balloons_evaluation.json"
python tools/evaluate_guarded.py "$PWD/work/balloons_evaluation.json" \
  "$PWD/work/balloons_metrics" --bundle-root "$BUNDLE_ROOT"
```

Evaluation retains the paper kernel: float64 RGB in [0,1], pixel-center cosine
latitude weights, a full-image 11×11 Gaussian SSIM map (sigma 1.5,
`BORDER_REFLECT`), followed by mask-inside/outside reductions. No resizing or mask
erosion is applied. Frames are averaged equally; paper synthetic/real group
averages require every scene in the respective four/eight-scene group. The
bundle's `PAPER_GROUPS.json` records those memberships; historical scene `group`
labels in individual manifests are retained as provenance and should not be
mistaken for a complete paper group.

Reconstruction time is `training_complete.json["seconds"]/60`: the sum of
CUDA-synchronized 1,000-step blocks. It includes online rendering, SAM 2/frozen-CNN
and mask losses, backward, Gaussian optimization and densification. Independent
CNN pretraining, initialization, fixed input caches, progress/checkpoint handling,
validation and final rendering are recorded separately. CNN time is not added to
the reported reconstruction time.

## Scenes and direction ablations

Paper synthetic scenes: Pavillion, Lone Monk, City (`modern_city_people`) and
Balloons (`emerald_crossing_balloon_groups`). Real scenes: Library, Dormitory,
Temple, Yongsil, Rocket, Red Building, Park and Building.

The frame splits are 112/13 for Pavillion, Lone Monk and the six public real
scenes; 180/20 for City/Balloons; 90/10 for Park; 77/9 for Building. CNN fit and
validation use disjoint subsets of reconstruction training views. Test views
enter neither optimization nor CNN pretraining.

The one- and ten-direction Balloons/Temple configurations in `configs/ablations/`
reuse the corresponding scene data. Their three-direction reference is in
`configs/main/`. Use matching `--rotations 1` or `10`, and keep
`--max-height 1440`. The exact matrices and single-direction PE behavior are
explained in [ABLATIONS.md](docs/ABLATIONS.md).

## License and provenance

Original PanoDF contributions use the [MIT License](LICENSE), Copyright (c) 2026
PanoDF contributors. [Third-party notices](docs/THIRD_PARTY.md) preserve upstream
licenses. Dataset rights are separate and scene-specific; see [DATA.md](docs/DATA.md).

The frozen scientific sources, numerical kernel and archived configurations are
identified in [release provenance](docs/RELEASE_NOTES.md). Detailed validation is
in [VALIDATION.md](docs/VALIDATION.md).
