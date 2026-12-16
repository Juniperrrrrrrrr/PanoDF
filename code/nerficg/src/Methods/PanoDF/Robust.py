"""Static-only robust supervision. Independent of the CUDA renderer.

This is an ERP adaptation inspired by RobustSplat, not its reproduction.
All iteration arguments use the trainer's zero-based callback index.
"""
from __future__ import annotations

import math
from Methods.PanoDF.CosineLosses import cosine_weighted_mean
import torch
from torch import nn
from torch.nn import functional as F


def resize(x, size):
    return F.interpolate(x[None], size=size, mode='bilinear', align_corners=False)[0]


def erp_pad(x, radius):
    x = F.pad(x, (radius, radius, 0, 0), mode='circular')
    return F.pad(x, (0, 0, radius, radius), mode='replicate')


def erode(mask, kernel=7):
    return -F.max_pool2d(erp_pad(-mask[None], kernel // 2), kernel, stride=1)[0]


def photo_mask(confidence, size, iteration, begin=500):
    if iteration < begin:
        return confidence.new_ones((1, *size))
    soft = resize(confidence.detach(), size)
    # Keep a soft gate during bootstrap, then use a stricter static-pixel
    # threshold and ERP erosion so transient distractors stop contributing to
    # the reconstruction loss.
    if iteration < begin + 1500:
        return erode((soft > .25).float())
    return erode((soft > .60).float())


def feature_target(reference, rendered):
    return (2 * F.cosine_similarity(reference.detach(), rendered.detach(), dim=0)[None] - 1).clamp(0, 1)


def reset_pause(iteration, last_reset, duration=300):
    # Mask update occurs before opacity reset on that callback; pause thereafter.
    return last_reset is not None and 0 < iteration - last_reset < duration


class ResidualHistory:
    def __init__(self, bins=10000):
        self.hist = torch.zeros(bins, device='cpu')

    @torch.no_grad()
    def bounds(self, reference, rendered):
        residual = (reference.detach() - rendered.detach()).abs().mean(0).clamp(0, 1)
        self.hist.mul_(.95).add_(torch.histc(residual.float().cpu(), bins=self.hist.numel(), min=0, max=1))
        cumulative = self.hist.cumsum(0)
        thresholds = [torch.searchsorted(cumulative, q * cumulative[-1]).item() / self.hist.numel()
                      for q in (.6, .8)]
        result = []
        for threshold in thresholds:
            inlier = (residual <= threshold).float()[None, None]
            neighbors = F.avg_pool2d(erp_pad(inlier, 1), 3, stride=1)
            result.append(((inlier > 0) | (neighbors > .5)).float()[0])
        return result


class MaskLearner:
    def __init__(self, channels, device, seed=42):
        devices = [device.index or 0] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            self.network = nn.Sequential(nn.Conv2d(channels, 16, 1), nn.ReLU(),
                                         nn.Conv2d(16, 1, 1), nn.Sigmoid()).to(device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=1e-3)
        self.histories = {256: ResidualHistory(), 512: ResidualHistory()}
        self.last_reset = None

    def update(self, fine_reference, reference, rendered, rgb, prediction, iteration, resolution):
        confidence = self.network(fine_reference.detach()[None].float())[0]
        level_confidence = resize(confidence, reference.shape[-2:])
        target = feature_target(reference, rendered)
        low, high = self.histories[resolution].bounds(rgb, prediction)
        low, high = (resize(x, reference.shape[-2:]) for x in (low, high))
        feature_loss = cosine_weighted_mean((level_confidence - target).abs())
        residual_loss = cosine_weighted_mean(F.relu(level_confidence - high) + F.relu(low - level_confidence))
        prior = 2 * math.exp(-(iteration + 1) / 2000) * cosine_weighted_mean(1 - confidence)
        objective = .5 * feature_loss + .5 * residual_loss + prior
        self.optimizer.zero_grad(set_to_none=True)
        if not reset_pause(iteration, self.last_reset):
            objective.backward()
            self.optimizer.step()
        # Same pre-update confidence used for this frame's detached supervision.
        return confidence.detach(), {}


class RobustSupervisor:
    """Pickled with .train; external frozen teacher and RGB feature cache omitted."""
    def __init__(self, repo, base_checkpoint, adapted_checkpoint, model_config, output_directory, backend='sam2-multirotation', multirotation=None):
        self.teacher_args = dict(repo=repo, base_checkpoint=base_checkpoint,
                                 adapted_checkpoint=adapted_checkpoint, model_config=model_config)
        if multirotation is not None:
            self.teacher_args['multirotation'] = dict(multirotation)
        self.backend = backend
        self.output_directory = str(output_directory)
        self.teacher = None
        self.teacher_identity = None
        self.learner = None
        self.cache = {}

    def __getstate__(self):
        return dict(self.__dict__, teacher=None, cache={})

    def prepare(self, device):
        if self.teacher is None:
            from Methods.PanoDF.Features import build_teacher
            teacher = build_teacher(backend=getattr(self, 'backend', 'sam2-multirotation'), device=device, **self.teacher_args)
            if self.teacher_identity is not None and self.teacher_identity != teacher.identity:
                raise RuntimeError('Frozen teacher identity changed since .train checkpoint')
            self.teacher_identity = teacher.identity
            self.teacher = teacher

    def reconstruction(self, image, target, frame_id, iteration, loss_function, mask_begin=500, coarse_prediction=None):
        # Warm up the static Gaussian geometry before trusting residual masks.
        if iteration < mask_begin:
            return loss_function(image, target)
        self.prepare(image.device)
        level = 256 if iteration < 20000 else 512
        key = int(frame_id)
        if key not in self.cache:
            self.cache[key] = {n: self.teacher.extract(target.detach(), n).cpu().half() for n in (256, 512)}
        reference = self.cache[key][level].to(image.device).float()
        fine = self.cache[key][512].to(image.device).float()
        rendered = self.teacher.extract(image.detach(), level)
        if self.learner is None:
            self.learner = MaskLearner(fine.shape[0], image.device)
        # Downsample residuals alongside coarse feature supervision.
        size = (target.shape[-2] // 4, target.shape[-1] // 4) if level == 256 else target.shape[-2:]
        prediction = resize(image.detach(), size)
        if level == 256:
            assert coarse_prediction is not None, 'Direct coarse residual requires its own render'
            assert coarse_prediction.shape == prediction.shape and not coarse_prediction.requires_grad
            prediction = coarse_prediction
        confidence, stats = self.learner.update(fine, reference, rendered,
                                               resize(target, size), prediction, iteration, level)
        mask = photo_mask(confidence, image.shape[-2:], iteration)
        loss = loss_function(mask * image, mask * target)
        return loss
