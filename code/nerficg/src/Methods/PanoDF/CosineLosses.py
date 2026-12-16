"""Cosine-area reductions matching the original CNN pretraining definition.

Only loss maps are weighted. RGB inputs, pseudo targets, residual quantiles,
hard photo mask and all existing scalar coefficients remain unchanged.
"""
from __future__ import annotations
import inspect,math
import torch

def cosine_weighted_mean(value:torch.Tensor)->torch.Tensor:
    if value.ndim<2 or not value.is_floating_point():
        raise ValueError('Expected a floating-point [...,H,W] loss map')
    h,w=value.shape[-2:]
    # Original Fusion.ray_grid uses pixel centers and the same latitude sign.
    lat=((torch.arange(h,device=value.device)+.5)/h-.5)*math.pi
    weight=lat.cos().to(value.dtype)[:,None].expand(h,w)
    channels=value.numel()/(h*w)
    return (value*weight).sum()/(weight.sum()*channels)

def cosine_weighted_l1(input:torch.Tensor,target:torch.Tensor)->torch.Tensor:
    return cosine_weighted_mean((input-target).abs())

def fused_ssim_map(input:torch.Tensor,target:torch.Tensor)->torch.Tensor:
    # Reuse the exact installed native CUDA map and first-input backward.
    # Both input and target already have the original detached hard mask.
    from fused_ssim import FusedSSIMMap
    names=tuple(inspect.signature(FusedSSIMMap.forward).parameters)
    constants=(.01**2,.03**2,input[None].contiguous(),target[None].contiguous())
    if names==('ctx','C1','C2','img1','img2','padding','train','spatial_dims'):
        result=FusedSSIMMap.apply(*constants,'same',True,2)
    elif names==('ctx','C1','C2','img1','img2','padding','train'):
        result=FusedSSIMMap.apply(*constants,'same',True)
    elif names==('ctx','C1','C2','img1','img2','train'):
        result=FusedSSIMMap.apply(*constants,True)
    else:
        raise RuntimeError(f'Unverified installed SSIM map interface: {names}')
    if result.shape!=input[None].shape:
        raise RuntimeError('Native SSIM map shape differs from original same-padding image')
    return result[0]

def cosine_weighted_dssim(input:torch.Tensor,target:torch.Tensor)->torch.Tensor:
    return cosine_weighted_mean(1-fused_ssim_map(input,target))
