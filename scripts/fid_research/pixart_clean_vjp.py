"""Differentiate PixArt VAE decoded pixels through the registered Clean-FID scorer."""
from __future__ import annotations

import numpy as np
import torch
from cleanfid.resize import build_resizer
from torch.nn import functional as F

from blackwell_quant.evaluation import ImageEvaluator


def _denormalize(decoded: torch.Tensor) -> torch.Tensor:
    if decoded.ndim != 4 or decoded.shape[1] != 3 or not decoded.is_floating_point():
        raise ValueError('Expected floating NCHW decoder output with three RGB channels')
    # Diffusers denormalizes BEFORE the cast to FP32. Ordering matters for BF16.
    return (decoded * 0.5 + 0.5).clamp(0, 1).float()


def _to_uint8(normalized: torch.Tensor) -> np.ndarray:
    # Match VaeImageProcessor.pt_to_numpy + numpy_to_pil, including tie-to-even.
    pixels = normalized.detach().cpu().permute(0, 2, 3, 1).numpy()
    return (pixels * 255).round().astype(np.uint8)


def decoded_rgb_uint8(decoded: torch.Tensor) -> np.ndarray:
    """Return the exact RGB bytes that PixArt's PIL output would contain (NHWC)."""
    return _to_uint8(_denormalize(decoded.detach()))


def clean_features_from_decoded(decoded: torch.Tensor, evaluator: ImageEvaluator) -> torch.Tensor:
    """Return [B, 2048] features with the scorer's exact RGB and resize forward.

    Feed raw VAE output after any pipeline spatial crop. PixArt's registered
    driver disables resolution binning. Its normal decode therefore has no crop.
    RGB byte rounding is straight-through in backward. The normalized decoder
    value and bicubic output clamps keep their derivatives. PyTorch's half-pixel
    antialiased bicubic filter supplies the PIL filter derivative. Keep the
    scorer's IEEE FP32 settings active during both feature forward and backward.
    """
    normalized = _denormalize(decoded)
    rgb = _to_uint8(normalized)
    resize = build_resizer('clean')
    exact = torch.stack([torch.from_numpy(resize(img).copy()).permute(2, 0, 1) for img in rgb])
    # Gradient-only residual is exactly zero at every finite input. The forward
    # tensor is always the scorer's clean PIL-F channel resize, including clipping.
    if normalized.requires_grad and torch.is_grad_enabled():
        intensity = normalized * 255
        # Evaluate the resize derivative at rounded RGB so the output clamp is
        # driven by the same input bytes as the actual PIL forward.
        rounded = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(intensity)
        ste = rounded + (intensity - intensity.detach())
        soft = F.interpolate(ste, size=(299, 299), mode='bicubic', align_corners=False, antialias=True).clamp(0, 255)
        exact = exact.to(soft.device) + (soft - soft.detach())
    model = evaluator._inception().requires_grad_(False)
    return model(exact.to(evaluator.device))
