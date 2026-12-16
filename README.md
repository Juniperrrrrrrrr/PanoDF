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

The recorded training environment is Linux x86-64, Python **3.11.17**, PyTorch
**2.5.1+cu124**, CUDA **12.4**, and NVIDIA RTX 4090. CPU/package checks on macOS
are not a fresh Linux/CUDA reproduction. Some external source revisions remain
unrecovered; installation instructions distinguish them from known runtime
versions.

## Prepare a scene

Start in the repository root after installing the dependencies. Unzip the metadata
and selected scene archives into the same `paper_bundle` directory. An example
using Balloons (`emerald_crossing_balloon_groups`) is:

```bash
export BUNDLE_ROOT=/path/to/paper_bundle
export DATASET_ROOT="$PWD/work/inputs/emerald_crossing_balloon_groups"
export SAM2_CHECKPOINT=/path/to/weights/sam2.1_hiera_small.pt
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
