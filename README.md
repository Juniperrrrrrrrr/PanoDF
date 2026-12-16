# PanoDF

Geometry-aware multi-orientation feature fusion for distractor-free panoramic
Gaussian reconstruction. This release contains the **white-background,
full-resolution CNN 2880×1440, cosine-area-weighted** configuration used in the
final paper tables. It is not the earlier black-background or 1920-input branch.

The SAM 2 encoder is frozen. A shared scalar-score fusion CNN is pretrained
from scratch for each scene for 1,000 steps; it is then frozen during 30,000
Gaussian reconstruction iterations. The original SPaGS optimizer, mask learning
and densification rules are retained. See [provenance and limits](docs/RELEASE_NOTES.md).

## Availability

- Paper title/authors/final paper URL: **TODO: author confirmation**.
- Paper data bundle (images, camera poses, initial clouds, reference images,
  evaluation masks and catalog): **TODO: external download URL**.
- Per-scene fusion/Gaussian checkpoints: **TODO: external download URL**.
- SAM 2.1 Hiera-small base checkpoint: obtain `sam2.1_hiera_small.pt` from
  [the official SAM 2 repository](https://github.com/facebookresearch/sam2).
- Exact historical SAM 2 / fused-ssim upstream commit pins: **TODO: recover**.
  Their source interfaces are documented below; this release does not claim that
  an arbitrary future upstream revision reproduces the original environment.

No data, model weights, virtual environments, credentials or experiment outputs
are stored in Git. A private repository requires reviewer access or a later
explicit visibility change before it can serve as a public submission link.

## Environment and installation

The recorded training runtime was Linux x86-64, Python **3.11.17**, PyTorch
**2.5.1+cu124**, CUDA **12.4**, on NVIDIA RTX 4090 GPUs. The framework's upstream
`development_versions` constants describe its own defaults, not this experiment's
runtime. This packaging pass was checked on a Mac; CUDA builds/training were not
rerun. See [validation](docs/VALIDATION.md).

Start in the repository root. Use a CUDA 12.4 development toolkit (`nvcc`), a
compatible NVIDIA driver, a C++ compiler, Ninja and GLM headers. For example:

```bash
conda create -n panodf python=3.11.17 -y
conda activate panodf
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt ninja
python -m pip install --no-build-isolation git+https://github.com/camenduru/simple-knn@44f764299fa305faf6ec5ebd99939e0508331503
python -m pip install --no-build-isolation git+https://github.com/rahul-goel/fused-ssim/
python -m pip install --no-build-isolation git+https://github.com/facebookresearch/sam2.git
python -m pip install --no-build-isolation ./code/nerficg/src/CudaUtils/MortonEncoding
bash code/tools/install_backend.sh
python tools/check_environment.py --cuda
```

Select SAM 2 and fused-ssim revisions compatible with PyTorch 2.5.1. The original
commit IDs were not present in the recovered lock; the unpinned installation
commands are dependency acquisition instructions, not an immutable environment
lock. `check_environment.py --cuda` verifies the CUDA imports and the supported
`FusedSSIMMap` interface. `SSIM_RUNTIME_SOURCE.py` is the archived Python interface
for comparison; do not replace a mismatched CUDA extension with that file.
Apex was optional in the original source: absent Apex, it uses the existing
fused PyTorch Adam fallback. This release does not change that choice.

## Data layout and split

The unchanged `RaRPano` loader consumes each scene as:

```text
SCENE/
  images/                 # disturbed input RGB; original frame names, 2880×1440
  reconstruction.json     # OpenSfM-format known cameras and original shot names
  reconstruction.ply      # archived initial cloud; no re-scaling
  split_manifest.json     # optional here; prepare_run supplies the locked copy
```

The distributed standard bundle additionally separates `observations/`,
`initialization/`, `splits/`, and `evaluation/`. To expose its input files in the
loader layout without re-estimating geometry or changing RGB:

```bash
python tools/export_training_inputs.py --bundle-root /path/to/paper_bundle \
  --scene lone_monk_on --output /path/to/work/inputs/lone_monk_on --copy-images
```

Omit `--copy-images` only if local image symlinks are suitable. Do not resize,
reindex or rebuild the archived clouds. Building uses the paper's **0.1-scale**
geometry; an older bundle with a different Building scale is not interchangeable.

The final scenes are Pavillion, Lone Monk, City (`modern_city_people`), Balloons
(`emerald_crossing_balloon_groups`), and Library, Dormitory, Temple, Yongsil,
Rocket, Red Building, Park and Building. `manifests/` contains their exact frame
membership, including CNN fit/validation separation. Test views never enter CNN
pretraining or reconstruction optimization. Train/test counts are 112/13 for
Pavillion, Lone Monk and the six public real scenes; 180/20 for City/Balloons;
90/10 for Park; 77/9 for Building.

Clean images and evaluation masks are **evaluation resources**, not mask-loss
supervision inputs. The synthetic initial clouds were prepared separately from
training-view clean RGB/depth/poses; the distributed clouds preserve that setup.
Real scenes use the archived geometry; their reference images are the archived
SPaGS pseudo-references. Do not substitute disturbed input RGB for clean GT.

## Full pipeline: Lone Monk example

Choose separate input, checkpoint and new output paths; no machine-specific
server path is required:

```bash
export DATASET_ROOT=/path/to/work/inputs/lone_monk_on
export SAM2_CHECKPOINT=/path/to/weights/sam2.1_hiera_small.pt
export RUN_DIR=/path/to/work/runs/lone_monk_on
python tools/prepare_run.py --config configs/main/lone_monk_on.yaml \
  --dataset-root "$DATASET_ROOT" --sam2-checkpoint "$SAM2_CHECKPOINT" --run-dir "$RUN_DIR"
python code/tools/train_fusion.py \
  --train-manifest "$RUN_DIR/fusion_train.json" \
  --validation-manifest "$RUN_DIR/fusion_validation.json" \
  --base-checkpoint "$SAM2_CHECKPOINT" --output "$RUN_DIR/fusion" \
  --steps 1000 --rotations 3 --max-height 1440 --learning-rate 0.001 --seed 42
python train_scene.py --run-dir "$RUN_DIR"
```

**`--max-height 1440` is required** for the final full-resolution CNN setting.
256/512 refers to the original SAM 2 square crop scales, not resizing the full
ERP to either width. The source's historical pretraining argument default is
960; do not omit the explicit 1440 override.

`train_scene.py` performs feature-cache initialization, the original synchronized
30,000-step loop, model saving, and final **2880×1440** test ERP rendering.
Outputs include `run/checkpoints/final.pt`, `final_mask.pt`, `render/test_30000/`,
`training_complete.json`, and the separate `fusion/` checkpoint/log/timer.
A completed run is not silently overwritten or restarted.

To render a trusted checkpoint again without training:

```bash
python tools/render_erp.py --run-dir "$RUN_DIR" --output /path/to/work/rerender
```

### Evaluation

Use the complete standard bundle's locked reference/mask mappings. Its scene
catalog and GT/mask SHA checks are enforced:

```bash
python tools/make_metric_manifest.py --bundle-root /path/to/paper_bundle \
  --scene lone_monk_on --renders "$RUN_DIR/render/test_30000" --label PanoDF \
  --output /path/to/work/lone_monk_evaluation.json
python tools/evaluate_guarded.py /path/to/work/lone_monk_evaluation.json \
  /path/to/work/lone_monk_metrics --bundle-root /path/to/paper_bundle
```

This uses the **unchanged paper kernel**: RGB float64 in [0,1], pixel-center
cosine latitude weights, full-image 11×11 Gaussian SSIM map (sigma 1.5,
`BORDER_REFLECT`) followed by mask-inside/outside reductions. No erosion or
resizing is applied. Frame metrics are averaged equally. Group means are the
equal mean of **complete** scene metrics; never pool pixels or average a partial
scene group as though it were complete.

Reported reconstruction time is `training_complete.json["seconds"]/60`, the
sum of CUDA-synchronized 1,000-step blocks. It includes online rendering,
SAM 2/frozen-CNN/mask losses, backward, Gaussian optimization and densification.
Independent CNN pretraining, initialization, fixed input caching, progress,
checkpoints/validation and final rendering are excluded and recorded separately.
Do not replace this value with wall-clock process duration or add CNN time to it.

## Other scenes and direction ablations

Change `--config`, `--dataset-root`, and the new run directory together. The
four additional archived configs in `configs/ablations/` are Balloons/Temple
with one or ten directions. Their three-direction reference is the corresponding
`configs/main/` run. Pass the matching `--rotations 1` or `10` during CNN
pretraining; keep `--max-height 1440`. All original masks, optimizer settings,
white background and five cosine-area-weighted losses remain unchanged.
The archived one-direction setting retains the position-encoding flag; with
one branch, orientation softmax is identically one. Do not relabel it as a
separately trained no-PE experiment.

The actual matrices are defined by `rotations()` in
`code/nerficg/src/Methods/PanoDF/Fusion.py`: the three branches are identity,
Rx(90°) and Rz(90°). Ten uses the recorded base-orientation/yaw sequence and
contains those first three. No new random orientation set was substituted.

## Sources, licenses and citation

The release preserves the upstream notices for [SPaGS](https://junboli-cn.github.io/spags/),
[NeRFICG](https://github.com/nerficg-project/nerficg), ICGui and CudaUtils in their
original directories. SAM 2 and the external CUDA dependencies retain their own
licenses. See [third-party notices](docs/THIRD_PARTY.md).

Original PanoDF contributions are licensed under the [MIT License](LICENSE),
Copyright (c) 2026 PanoDF contributors. Third-party components retain their
original licenses and copyright notices.

Paper bibliographic metadata awaits author confirmation.
