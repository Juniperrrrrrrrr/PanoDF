"""Optional, frozen multi-orientation ERP features; no renderer dependency.

R maps output rays to source rays. Rays follow SPaGS image coordinates:
x right, y down, optical direction -z. Feature channels are scalar fields;
only their spatial grid is reprojected. This is NOT exact SO(3) equivariance.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

VERSION = 'sam2-multirotation-v1'


def validate_options(options=None):
    cfg = dict(rotations=3, mode='latitude', checkpoint='', position_encoding=True)
    options = dict(options or {})
    if set(options) - set(cfg):
        raise ValueError(f'Unknown multirotation options: {set(options) - set(cfg)}')
    cfg.update(options)
    if type(cfg['rotations']) is not int or cfg['rotations'] not in (1, 2, 3, 6, 8, 10, 12):
        raise ValueError('rotations must be 1, 2, 3, 6, or 12')
    if cfg['mode'] not in ('uniform', 'latitude', 'cnn'):
        raise ValueError('mode must be uniform, latitude, or cnn')
    if type(cfg['position_encoding']) is not bool:
        raise ValueError('position_encoding must be boolean')
    if cfg['mode'] != 'cnn' and cfg['checkpoint']:
        raise ValueError('Only cnn mode may consume a fusion checkpoint')
    return cfg


def rotations(count, device):
    if count not in (1, 2, 3, 6, 8, 10, 12):
        raise ValueError('Invalid rotation count')
    eye = torch.eye(3, device=device)
    rx = eye.new_tensor([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    rz = eye.new_tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    base = [eye, rx, rz]
    if count in (8, 10, 12):
        # Preserve the original six first; add halfway yaw offsets.
        result = []
        for angle in (0., math.pi / 4, math.pi / 8, 3 * math.pi / 8):
            c, s = math.cos(angle), math.sin(angle)
            yaw = eye.new_tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            result.extend([r @ yaw for r in base])
        return torch.stack(result[:count])
    if count == 6:
        c = math.sqrt(.5)
        yaw = eye.new_tensor([[c, 0, c], [0, 1, 0], [-c, 0, c]])
        return torch.stack(base + [r @ yaw for r in base])
    return torch.stack(base[:count])


def ray_grid(height, width, device):
    if height < 2 or width != 2 * height:
        raise ValueError('Expected a 2:1 ERP grid with height >= 2')
    y, x = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing='ij')
    lon = ((x + .5) / width - .5) * (2 * math.pi)
    lat = ((y + .5) / height - .5) * math.pi
    rays = torch.stack((lat.cos() * lon.sin(), lat.sin(), -lat.cos() * lon.cos()), -1)
    return rays, lon, lat


def spherical_pad(x, radius=1):
    """Cross-pole reflection + half-turn in longitude, and periodic seam."""
    h, w = x.shape[-2:]
    if radius < 1 or radius > h or w % 2:
        raise ValueError('Invalid spherical padding radius or odd width')
    top = x[..., :radius, :].flip(-2).roll(w // 2, -1)
    bottom = x[..., -radius:, :].flip(-2).roll(w // 2, -1)
    return F.pad(torch.cat((top, x, bottom), -2), (radius, radius, 0, 0), mode='circular')


def warp(x, rotation):
    """CHW -> CHW pullback, including correct interpolation at poles/seam."""
    h, w = x.shape[-2:]
    rays, _, _ = ray_grid(h, w, x.device)
    if rotation.shape != (3, 3):
        raise ValueError('Expected a 3x3 rotation')
    rotation = rotation.to(device=x.device, dtype=torch.float32)
    if torch.equal(rotation, torch.eye(3, device=x.device)):
        return x
    source = rays @ rotation.T
    u = (torch.atan2(source[..., 0], -source[..., 2]) / (2 * math.pi) + .5) * w - .5
    v = (torch.asin(source[..., 1].clamp(-1, 1)) / math.pi + .5) * h - .5
    grid = torch.stack((2 * (u + 1.5) / (w + 2) - 1, 2 * (v + 1.5) / (h + 2) - 1), -1)[None]
    return F.grid_sample(spherical_pad(x.float()[None]), grid, align_corners=False,
                         mode='bilinear', padding_mode='border')[0]


def geometry(height, width, resolution, device):
    """8 channels: ray xyz, cos(latitude), ERP4 phase sin/cos,
    strongest crop blend contribution, and log2(crop_resolution/256).
    No absolute scene identity or world-coordinate shortcut is provided.
    """
    if resolution not in (256, 512):
        raise ValueError('Expected the existing teacher scales 256 or 512')
    rays, lon, lat = ray_grid(height, width, device)
    u = (torch.arange(width, device=device) + .5) / width
    blend = torch.stack([(1 - (4 * ((u - q * .25) % 1) - 1).abs()).clamp_min(0)
                         for q in range(4)]).max(0).values.expand(height, width)
    return torch.cat((rays.permute(2, 0, 1), torch.stack((lat.cos(), (4 * lon).sin(),
                     (4 * lon).cos(), blend, torch.full_like(lat, math.log2(resolution / 256))))), 0)


class FusionGate(nn.Module):
    """Four shared convolutions, 27009 parameters. Predicts scores, not features."""
    def __init__(self, position_encoding=True):
        super().__init__()
        self.position_encoding = position_encoding
        self.reduce = nn.Conv2d(264, 32, 1)
        self.local1 = nn.Conv2d(32, 32, 3)
        self.local2 = nn.Conv2d(32, 32, 3)
        self.score = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)  # Start from equal branch weights.

    def forward(self, feature, position):
        if not self.position_encoding:
            position = torch.zeros_like(position)
        x = F.gelu(self.reduce(torch.cat((feature, position), 1)))
        x = F.gelu(self.local1(spherical_pad(x)))
        x = F.gelu(self.local2(spherical_pad(x)))
        return self.score(x)


@torch.no_grad()
def collect_views(base_teacher, image, resolution, count):
    matrices = rotations(count, image.device)
    images = [warp(image.detach(), m) for m in matrices]
    h, w = image.shape[-2:]
    crops = []
    for q in range(4):
        col = (torch.arange(h, device=image.device) + q * (h // 2)) % w
        for im in images:
            crops.append(F.interpolate(im[:, :, col][None], (resolution, resolution),
                                       mode='bilinear', align_corners=False))
    crop = torch.cat(crops)
    assert crop.shape[0] == 4 * count
    mean = crop.new_tensor([.485, .456, .406])[None, :, None, None]
    std = crop.new_tensor([.229, .224, .225])[None, :, None, None]
    # Exactly one encoder call; never silently fall back to smaller batches.
    normalized = (crop.clamp(0, 1) - mean) / std
    feat = torch.cat([base_teacher.encoder(chunk)['backbone_fpn'][-1].float() for chunk in normalized.split(4)])
    if feat.shape[0] != 4 * count or feat.shape[1] != 256 or not torch.isfinite(feat).all():
        raise RuntimeError('Invalid full-batch encoder features')
    _, c, hh, ww = feat.shape
    total = feat.new_zeros((count, c, hh, ww * 2))
    weights = feat.new_zeros((1, 1, hh, ww * 2))
    blend = (1 - ((torch.arange(ww, device=image.device) + .5) / ww * 2 - 1).abs())[None, None, None]
    for q in range(4):
        ix = (torch.arange(ww, device=image.device) + q * (ww // 2)) % (ww * 2)
        total.index_add_(3, ix, feat[q * count:(q + 1) * count] * blend)
        weights.index_add_(3, ix, blend.expand(1, 1, hh, ww))
    return F.normalize(total / weights.clamp_min(1e-6), dim=1), matrices



def fuse_views(features, matrices, resolution, mode='latitude', gate=None):
    """Returns fused CHW and spatial K1HW weights in the requested input frame.
    Geometric conditions affect weights only, never the cosine feature vector.
    """
    k, c, h, w = features.shape
    if c != 256 or k != len(matrices):
        raise ValueError('Expected Kx256xHx2H features and K rotations')
    position = geometry(h, w, resolution, features.device)
    if mode == 'cnn':
        if gate is None:
            raise ValueError('cnn fusion requires a trained gate')
        scores = gate(features, position[None].expand(k, -1, -1, -1))
    elif mode == 'uniform':
        scores = features.new_zeros((k, 1, h, w))
    elif mode == 'latitude':
        # Interpolate reliability, not its logarithm.
        reliability = position[3:4].square()
        aligned_scores = torch.stack([warp(reliability, r.T).clamp_min(1e-6).log() for r in matrices])
    else:
        raise ValueError('Unknown fusion mode')
    if mode != 'latitude':
        aligned_scores = torch.stack([warp(s, r.T) for s, r in zip(scores, matrices)])
    aligned = torch.stack([F.normalize(warp(f, r.T), dim=0) for f, r in zip(features, matrices)])
    weights = aligned_scores.softmax(dim=0)
    fused = F.normalize((weights * aligned).sum(0), dim=0)
    return fused, weights


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class MultiRotationTeacher:
    """Frozen wrapper used by BOTH input and rendered-image feature paths."""
    def __init__(self, base_teacher, options=None):
        self.options = validate_options(options)
        self.base_teacher = base_teacher
        self.encoder = base_teacher.encoder
        self.device = base_teacher.device
        self.gate = None
        checkpoint = self.options['checkpoint']
        fingerprint = None
        if self.options['mode'] == 'cnn':
            if not checkpoint or not Path(checkpoint).is_file():
                raise FileNotFoundError('cnn mode requires a separately pretrained fusion checkpoint')
            payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
            expected = dict(rotations=self.options['rotations'], position_encoding=self.options['position_encoding'])
            if payload.get('format') != VERSION or payload.get('config') != expected:
                raise ValueError('Fusion checkpoint format/config mismatch')
            if payload.get('base_identity') != base_teacher.identity:
                raise ValueError('Fusion checkpoint belongs to a different frozen SAM2 teacher')
            if payload.get('steps', 0) <= 0 or sorted(payload.get('resolutions', [])) != [256, 512]:
                raise ValueError('Fusion checkpoint must be trained at both 256 and 512')
            with torch.random.fork_rng(devices=[]):
                self.gate = FusionGate(self.options['position_encoding'])
            self.gate.load_state_dict(payload['gate'], strict=True)
            self.gate.to(self.device).eval().requires_grad_(False)
            fingerprint = file_sha(checkpoint)
        self.identity = dict(base=base_teacher.identity, mode=VERSION,
                             rotations=self.options['rotations'], fusion=self.options['mode'],
                             position_encoding=self.options['position_encoding'],
                             checkpoint_sha256=fingerprint, implementation_sha256=file_sha(__file__),
                             alignment='SPaGS-negative-z-y-down-spherical-padding')

    @torch.no_grad()
    def extract_with_weights(self, image, resolution):
        image = image.detach().to(self.device)
        features, matrices = collect_views(self.base_teacher, image, resolution, self.options['rotations'])
        result, weights = fuse_views(features, matrices, resolution, self.options['mode'], self.gate)
        if not torch.isfinite(result).all():
            raise RuntimeError('Nonfinite fused features')
        return result, weights

    @torch.no_grad()
    def extract(self, image, resolution):
        return self.extract_with_weights(image, resolution)[0]
