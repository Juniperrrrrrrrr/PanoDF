import torch
from Methods.SPaGS.SPaGSCudaBackend import SPaGSRasterizer
_original_forward = SPaGSRasterizer.forward

def white_forward(self, **kwargs):
    assert kwargs['camera'].background_color.tolist() == [1., 1., 1.]
    alpha_kwargs = dict(kwargs)
    alpha_kwargs['sh_0'] = torch.full_like(kwargs['sh_0'], 0.5 / 0.28209479177387814)
    alpha_kwargs['sh_rest'] = torch.zeros_like(kwargs['sh_rest'])
    alpha_kwargs['densification_info'] = torch.empty(0, device=kwargs['positions'].device)
    # Keep geometry/opacity gradients and the same distance-scaling convention.
    # RGB pass is last, preserving the original per-primitive buffers for supervision.
    alpha = _original_forward(self, **alpha_kwargs)
    rgb = _original_forward(self, **kwargs)
    return rgb + (1.0 - alpha)

def install():
    SPaGSRasterizer.forward = white_forward
