"""Frozen official SAM2 image features; external official weights required."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import torch
from torch.nn import functional as F


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def erp_features(image, encode_crop, input_size):
    """Four 50%-overlapping full-height crops; blend in a global ERP feature grid.

    encode_crop consumes RGB [0,1] BCHW and returns BCHW features.
    This preserves the ERP poles, but does not undistort them.
    """
    _, height, width = image.shape
    if width != 2 * height or height % 2:
        raise ValueError('Expected even-height 2:1 ERP image')
    total = weights = None
    for quarter in range(4):
        columns = (torch.arange(height, device=image.device) + quarter * (height // 2)) % width
        crop = F.interpolate(image[:, :, columns][None], (input_size, input_size), mode='bilinear', align_corners=False)
        feature = encode_crop(crop)[0].float()
        channels, rows, cols = feature.shape
        if rows != cols or cols % 2:
            raise ValueError('Expected square even-size feature grid')
        if total is None:
            total = feature.new_zeros((channels, rows, cols * 2))
            weights = feature.new_zeros((1, rows, cols * 2))
        blend = (1 - ((torch.arange(cols, device=image.device) + .5) / cols * 2 - 1).abs())[None, None]
        index = (torch.arange(cols, device=image.device) + quarter * (cols // 2)) % (cols * 2)
        total.index_add_(2, index, feature * blend)
        weights.index_add_(2, index, blend.expand(1, rows, cols))
    return F.normalize(total / weights.clamp_min(1e-6), dim=0)


class SAM2Teacher:
    """Frozen SAM2 encoder with four overlapping ERP crops."""
    def __init__(self, repo, base_checkpoint, adapted_checkpoint, model_config, device):
        if adapted_checkpoint:
            raise ValueError('sam2-erp4 must not silently ignore adapted weights')
        if not Path(base_checkpoint).is_file():
            raise FileNotFoundError(base_checkpoint)
        import sam2
        import sam2.build_sam as builder
        package = Path(sam2.__file__).resolve().parent
        config_path = Path(model_config) if Path(model_config).is_absolute() else package / model_config
        self.identity = {
            'mode': 'sam2-encoder-only-no-memory-erp4-v1',
            'base_sha256': sha256(base_checkpoint), 'model_config': model_config,
            'sam2_config_sha256': sha256(config_path),
            'sam2_builder_sha256': sha256(builder.__file__),
            'sam2_implementation': {name: sha256(package / name) for name in
                ['modeling/sam2_base.py', 'modeling/backbones/image_encoder.py', 'modeling/backbones/hieradet.py']},
            'torch_version': str(torch.__version__),
        }
        devices = [device.index or 0] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(42)
            sam = builder.build_sam2(model_config, base_checkpoint, device=str(device))
        # ImageEncoder.forward has the same backbone_fpn output contract.
        self.encoder = sam.image_encoder.eval().requires_grad_(False)
        self.device = device

    @torch.no_grad()
    def extract(self, image, resolution):
        if image.device != self.device:
            image = image.to(self.device)
        def encode(crop):
            mean = crop.new_tensor([.485, .456, .406])[None, :, None, None]
            std = crop.new_tensor([.229, .224, .225])[None, :, None, None]
            output = self.encoder((crop.clamp(0, 1) - mean) / std)
            feature = output['backbone_fpn'][-1]
            if feature.shape[1] != 256 or not torch.isfinite(feature).all():
                raise RuntimeError('Unexpected teacher feature shape or nonfinite values')
            return feature
        return erp_features(image.detach(), encode, resolution)



def load_multirotation_module():
    # Also supports teacher-only tools loaded by file path, without CUDA renderer imports.
    import sys
    name = '_panodf_fusion'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name('Fusion.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def build_teacher(backend='sam2-multirotation', multirotation=None, **kwargs):
    if backend == 'sam2-erp4':
        return SAM2Teacher(**kwargs)
    if backend != 'sam2-multirotation':
        raise ValueError('PanoDF supports only the SAM2 encoder')
    module = load_multirotation_module()
    return module.MultiRotationTeacher(SAM2Teacher(**kwargs), module.validate_options(multirotation))
