"""Pretrain only the shared fusion gate; SAM2 and scene models stay frozen.

Explicit, disjoint train/validation manifests are mandatory. Neither clean GT,
mask labels nor input/render agreement is used as a training target.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import time
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


def manifest(path, split):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    if data.get('split') != split or not data.get('images'):
        raise ValueError(f'Manifest must declare split={split!r} and a nonempty images list')
    paths = [(path.parent / p).resolve() for p in data['images']]
    if len(set(paths)) != len(paths) or not all(p.is_file() for p in paths):
        raise ValueError('Duplicate or missing image in manifest')
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    return paths, hashes


def load_rgb(path, device, max_height):
    with Image.open(path) as im:
        im = im.convert('RGB')
        w, h = im.size
        if w != 2 * h or h % 2:
            raise ValueError(f'Expected even-height ERP image: {path}')
        if max_height and h > max_height:
            im = im.resize((2 * max_height, max_height), Image.Resampling.LANCZOS)
        return torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1).to(device).float() / 255


def random_rotation(module, device):
    # Random continuous axis-angle, not just the training branch rotations.
    axis = F.normalize(torch.randn(3, device=device), dim=0)
    x, y, z = axis.unbind()
    zero = x * 0
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
    angle = (torch.rand((), device=device) * 2 - 1) * torch.pi
    return torch.eye(3, device=device) + angle.sin() * skew + (1 - angle.cos()) * (skew @ skew)


def weighted_mean(value, module):
    h, w = value.shape[-2:]
    weight = module.ray_grid(h, w, value.device)[2].cos()
    return (value * weight).sum() / (weight.sum() * (value.numel() / (h * w)))


def cosine_loss(a, b, module):
    return weighted_mean(1 - F.cosine_similarity(a, b, dim=0), module)


def objective(a, b_aligned, anchor_a, anchor_b_aligned, module):
    consistency = cosine_loss(a, b_aligned, module)
    anchor = .5 * (cosine_loss(a, anchor_a, module) + cosine_loss(b_aligned, anchor_b_aligned, module))
    # Preserve local teacher relationships rather than forcing all pixels alike.
    local = sum(weighted_mean((F.cosine_similarity(a, a.roll(1, dim), dim=0) -
                               F.cosine_similarity(anchor_a, anchor_a.roll(1, dim), dim=0)).abs(), module)
                for dim in (-1,))
    return consistency + anchor + .1 * local, consistency, anchor, local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-manifest', required=True)
    parser.add_argument('--validation-manifest', required=True)
    parser.add_argument('--base-checkpoint', required=True)
    parser.add_argument('--model-config', default='configs/sam2.1/sam2.1_hiera_s.yaml')
    parser.add_argument('--output', required=True, help='New directory; never overwrite an existing run')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--rotations', type=int, choices=(1, 2, 3, 6, 10), default=3)
    parser.add_argument('--no-position-encoding', action='store_true')
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--max-height', type=int, default=960)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.steps < 2 or args.learning_rate <= 0 or args.max_height < 2 or args.max_height % 2:
        parser.error('Need >=2 steps, positive learning rate, even max-height >=2')
    train, train_hash = manifest(args.train_manifest, 'train')
    val, val_hash = manifest(args.validation_manifest, 'validation')
    if set(train) & set(val) or set(train_hash) & set(val_hash):
        raise ValueError('Train/validation leakage: paths or image bytes overlap')
    output = Path(args.output);output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    source = Path(__file__).resolve().parents[1] / 'nerficg/src/Methods/PanoDF/Features.py'
    spec = importlib.util.spec_from_file_location('rotation_teacher', source)
    features = importlib.util.module_from_spec(spec);spec.loader.exec_module(features)
    module = features.load_multirotation_module()
    device = torch.device(args.device)
    base = features.build_teacher(backend='sam2-erp4', repo='', adapted_checkpoint='',
        base_checkpoint=args.base_checkpoint, model_config=args.model_config, device=device)
    gate = module.FusionGate(not args.no_position_encoding).to(device)
    optimizer = torch.optim.Adam(gate.parameters(), lr=args.learning_rate)
    started = time.monotonic()
    training_seconds = 0.; block_seconds = 0.; timed_blocks = []
    for step in range(args.steps):
        torch.cuda.synchronize(); step_started = time.perf_counter()
        resolution = (256, 512)[step % 2]
        image = load_rgb(train[step % len(train)], device, args.max_height)
        rotation = random_rotation(module, device)
        native, matrices = module.collect_views(base, image, resolution, args.rotations)
        rotated, _ = module.collect_views(base, module.warp(image, rotation), resolution, args.rotations)
        a, _ = module.fuse_views(native, matrices, resolution, 'cnn', gate)
        b, _ = module.fuse_views(rotated, matrices, resolution, 'cnn', gate)
        with torch.no_grad():
            ta, _ = module.fuse_views(native, matrices, resolution, 'latitude')
            tb, _ = module.fuse_views(rotated, matrices, resolution, 'latitude')
        loss, consistency, anchor, local = objective(a, module.warp(b, rotation.T), ta,
                                                     module.warp(tb, rotation.T), module)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite fusion loss')
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.)
        optimizer.step()
        torch.cuda.synchronize(); step_seconds = time.perf_counter() - step_started
        training_seconds += step_seconds; block_seconds += step_seconds
        if (step + 1) % 100 == 0 or step + 1 == args.steps:
            timed_blocks.append(dict(first_step=step + 1 - ((step % 100) + 1), last_step=step, seconds=block_seconds))
            block_seconds = 0.
            (output/'fusion_timer_progress.json').write_text(json.dumps(dict(steps=step+1, seconds=training_seconds, blocks=timed_blocks)))
        row = dict(step=step + 1, resolution=resolution, loss=loss.item(),
                   consistency=consistency.item(), anchor=anchor.item(), local=local.item())
        with (output/'loss.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if step % 10 == 0:print(json.dumps(row), flush=True)
    (output/'fusion_training_complete.json').write_text(json.dumps(dict(steps=args.steps, seconds=training_seconds, blocks=timed_blocks,
        seed=args.seed, rotations=args.rotations, position_encoding=not args.no_position_encoding,
        scope='CUDA-synchronized sum of pretraining steps including online image loading/encoding/objective/backward/Adam; excludes model setup, scalar logging, validation and checkpoint save',
        validation_and_save_excluded=True), indent=2))
    assert not any(p.grad is not None for p in base.encoder.parameters())
    gate.eval()
    validation = []
    with torch.no_grad(), torch.random.fork_rng(devices=[device.index or 0] if device.type == 'cuda' else []):
        torch.manual_seed(args.seed + 1000)
        for path in val:
            image = load_rgb(path, device, args.max_height)
            rotation = random_rotation(module, device)
            for resolution in (256, 512):
                native, matrices = module.collect_views(base, image, resolution, args.rotations)
                rotated, _ = module.collect_views(base, module.warp(image, rotation), resolution, args.rotations)
                # Single-chart baseline uses the same interpolations as fused comparisons.
                baseline = cosine_loss(native[0], module.warp(rotated[0], rotation.T), module).item()
                row = dict(image=str(path), resolution=resolution, single_chart_error=baseline, modes={})
                for mode in ('uniform', 'latitude', 'cnn'):
                    a, weights = module.fuse_views(native, matrices, resolution, mode, gate)
                    b, _ = module.fuse_views(rotated, matrices, resolution, mode, gate)
                    delta = 1 - F.cosine_similarity(a, module.warp(b, rotation.T), dim=0)
                    lat = module.ray_grid(*delta.shape, delta.device)[2]
                    row['modes'][mode] = dict(spherical_error=weighted_mean(delta,module).item(),
                        polar_error=delta[lat.abs() > torch.pi/3].mean().item(),
                        equator_error=delta[lat.abs() < torch.pi/6].mean().item(),
                        spatial_feature_std=a.std(dim=(-1,-2)).mean().item(),
                        branch_mean_weight=weights.mean(dim=(1,2,3)).tolist())
                validation.append(row)
    payload = dict(format=module.VERSION, config=dict(rotations=args.rotations,
        position_encoding=not args.no_position_encoding), steps=args.steps, resolutions=[256,512],
        base_identity=base.identity, gate={k:v.cpu() for k,v in gate.state_dict().items()},
        train_image_sha256=train_hash, validation_image_sha256=val_hash,
        implementation_sha256=module.file_sha(module.__file__))
    temporary=output/'fusion.tmp';torch.save(payload,temporary);temporary.replace(output/'fusion.pt')
    (output/'report.json').write_text(json.dumps(dict(args=vars(args), validation=validation,
        seconds=time.monotonic()-started, parameters=sum(p.numel() for p in gate.parameters()),
        scene_training_performed=False, quality_improvement_proven=False),indent=2))
    print('FUSION_PRETRAIN_COMPLETE', output, flush=True)


if __name__ == '__main__':
    main()
