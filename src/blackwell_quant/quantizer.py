"""NVFP4 numerical reference and exploratory activation transforms.

These functions perform quantize/dequantize simulation. They do NOT execute
native FP4 GEMMs and their runtime must never be reported as native FP4 speed.
Weights use PyTorch Linear layout [out_features, in_features].
"""
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F


@dataclass
class NVFP4Tensor:
    values: torch.Tensor
    codes: torch.Tensor
    block_scale: torch.Tensor
    outer_scale: torch.Tensor


def round_e2m1(x):
    """Round to nearest, ties to even E2M1 encoding, saturating at ±6."""
    a = x.abs()
    idx = (a > .25).long() + (a >= .75).long() + (a > 1.25).long()
    idx += (a >= 1.75).long() + (a > 2.5).long() + (a >= 3.5).long() + (a > 5).long()
    lut = x.new_tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    return lut[idx] * x.sign()


def nvfp4(x, *, outer="tensor", token_group=1, scale_multiplier=1., return_metadata=False, round_scale_first=True):
    """E2M1 × E4M3 block16 × FP32 outer scale; padded channels are discarded.

    outer='unit' follows DeepCompressor's dynamic activation scale config;
    outer='tensor' implements tensor-normalized canonical NVFP4;
    outer='token'/'group' explores I4. Tensor axes before the final axis are
    rows, but groups never cross batch boundaries for 3D activations.
    """
    shape, dtype = x.shape, x.dtype
    n = shape[-1]
    xf = F.pad(x.float(), (0, (-n) % 16))
    blocks = xf.reshape(*shape[:-1], -1, 16)
    raw = blocks.abs().amax(-1, keepdim=True) * (scale_multiplier / 6.)
    if outer == "unit":
        g = raw.new_ones(())
    elif outer == "tensor":
        g = (raw.amax() / 448.).clamp_min(1e-30)
    elif outer in ("token", "group"):
        row_max = raw.amax(-2, keepdim=True)
        if token_group > 1:
            # Last pre-channel axis is token dimension; preserve batches.
            row_shape = row_max.shape
            nt = row_shape[-3]
            pad = (-nt) % token_group
            rr = F.pad(row_max.squeeze(-1).squeeze(-1), (0, pad))
            rr = rr.reshape(*row_shape[:-3], -1, token_group)
            rr = rr.amax(-1, keepdim=True).expand_as(rr).reshape(*row_shape[:-3], -1)[..., :nt]
            row_max = rr[..., None, None]
        g = (row_max / 448.).clamp_min(1e-30)
    else:
        raise ValueError(outer)
    s8 = (raw / g).clamp(0, 448).to(torch.float8_e4m3fn)
    # A zero scale must produce exact zeros rather than division by zero.
    scale = (s8.float() * g).clamp_min(1e-30)
    # Nunchaku 1.0.2 activations encode with unrounded scale, then store E4M3;
    # DeepCompressor reference quantization encodes with the rounded scale.
    encoding_scale = scale if round_scale_first else raw.clamp_max(448. * g).clamp_min(1e-30)
    q = round_e2m1(blocks / encoding_scale)
    values = (q * scale).reshape(*shape[:-1], -1)[..., :n].to(dtype)
    if return_metadata:
        return NVFP4Tensor(values, q, s8, g)
    return values


def spatial_balanced_nvfp4(x, *, strength=4., tile=2, outer="tensor", token_group=1,
                          round_scale_first=True, return_metadata=False, initial_metadata=None):
    """I6: coordinate rounding in true 2D token neighborhoods.

    Minimize sum(e²) + strength * group_size * mean(e)². Scale values remain
    fixed; candidates are adjacent legal FP4 codes. Non-image token sequences
    fall back to nearest rounding and are never silently treated as image grids.

    ``round_scale_first=False`` starts from the native encoding convention.
    ``initial_metadata`` can supply the exact unpacked native codes/scales,
    avoiding approximate-reciprocal differences at E2M1 rounding midpoints.
    This function cannot infer token semantics from shape: callers must only
    invoke it for known image tokens, since text length 256 is also square.
    """
    if tile < 1 or strength < 0 or not math.isfinite(strength):
        raise ValueError("tile must be positive and strength finite/nonnegative")
    initial = initial_metadata
    if initial is None:
        initial = nvfp4(x, outer=outer, token_group=token_group, return_metadata=True,
                        round_scale_first=round_scale_first)
    if x.ndim != 3 or math.isqrt(x.shape[1]) ** 2 != x.shape[1] or strength == 0:
        return initial if return_metadata else initial.values
    b, nt, c = x.shape
    h = math.isqrt(nt)
    if h % tile:
        return initial if return_metadata else initial.values
    rep = initial
    scales = (rep.block_scale.float() * rep.outer_scale).expand_as(rep.codes)
    scales = scales.reshape(b, nt, -1)[..., :c].clamp_min(1e-30)
    z = x.float() / scales
    signed_lut = z.new_tensor([-6., -4., -3., -2., -1.5, -1., -.5, 0., .5, 1., 1.5, 2., 3., 4., 6.])
    hi = torch.searchsorted(signed_lut, z.contiguous()).clamp(0, 14)
    lo = (hi - 1).clamp(0, 14)
    lower, upper = signed_lut[lo] * scales, signed_lut[hi] * scales
    def group(v):
        return v.reshape(b, h // tile, tile, h // tile, tile, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, tile * tile, c)
    # Keep exact legal FP4 codes times their scales while optimizing. Casting
    # the initial values to BF16 first can create values the native format
    # cannot represent and confound a correlated-rounding comparison.
    exact = rep.codes * (rep.block_scale.float() * rep.outer_scale)
    exact = exact.reshape(b, nt, -1)[..., :c]
    original, q = group(x.float()), group(exact).clone()
    lower, upper = group(lower), group(upper)
    err = q - original
    total = err.sum(1)
    for i in range(tile * tile):
        for candidate in (lower[:, i], upper[:, i]):
            d = candidate - q[:, i]
            gain = 2 * err[:, i] * d + d.square() + strength / (tile * tile) * (2 * total * d + d.square())
            d = torch.where(gain < 0, d, 0.)
            q[:, i] += d
            err[:, i] += d
            total += d
    q = q.reshape(b, h // tile, h // tile, tile, tile, c).permute(0, 1, 3, 2, 4, 5)
    q = q.reshape_as(x)
    codes = round_e2m1(q / scales)
    codes = F.pad(codes, (0, (-c) % 16)).reshape_as(rep.codes)
    values = (codes * (rep.block_scale.float() * rep.outer_scale)).reshape(b, nt, -1)[..., :c].to(x.dtype)
    result = NVFP4Tensor(values, codes, rep.block_scale, rep.outer_scale)
    return result if return_metadata else result.values


def channel_permutation(x, *, mode="magnitude", temporal_profiles=None):
    """I5 deterministic channel grouping, returning XP's column indices."""
    flat = x.reshape(-1, x.shape[-1]).float()
    mag = flat.square().mean(0).sqrt().clamp_min(1e-20)
    if mode == "magnitude":
        return mag.argsort(stable=True)
    if mode == "temporal":
        if temporal_profiles is None:
            raise ValueError("temporal grouping requires per-timestep channel statistics")
        profiles = temporal_profiles.float().clamp_min(1e-20).log()
        peak = profiles.argmax(0)
        # Cluster by timestep of peak salience, then stable sort magnitude.
        order = mag.argsort(stable=True)
        return order[peak[order].argsort(stable=True)]
    if mode == "correlation":
        # Sort channels by dominant standardized activation direction.
        z = flat - flat.mean(0)
        z /= z.square().mean(0).sqrt().clamp_min(1e-8)
        v = torch.ones(z.shape[1], device=z.device) / math.sqrt(z.shape[1])
        for _ in range(6):
            v = z.T @ (z @ v)
            v /= v.norm().clamp_min(1e-20)
        return v.argsort(stable=True)
    raise ValueError(mode)
