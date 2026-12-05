"""Packed Nunchaku NVFP4 linear layers (real CUDA kernels, no Q/DQ fallback).

Parameter convention: residual/down/up are in the smoothed coordinate system,
so the reference is Q(X / smooth) @ residual.T + (X / smooth) @ down.T @ up.T
+ bias. If permutation is given, parameters must ALREADY use that column order;
only the input is permuted here. This permits quantizing after channel grouping.
"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from .quantizer import NVFP4Tensor, nvfp4, spatial_balanced_nvfp4


def _ceil(value: int, multiple: int) -> int:
    return math.ceil(value / multiple) * multiple


def activation_outer_scale(x: torch.Tensor, outer: str, token_group: int = 1) -> torch.Tensor:
    """FP32 outer scale for [batch,tokens,channels], preserving batch boundaries."""
    if outer == "unit":
        return x.new_ones((), dtype=torch.float32)
    row_max = x.float().abs().amax(-1, keepdim=True)
    if outer == "tensor":
        row_max = row_max.amax()
    elif outer in ("token", "group"):
        if token_group > 1:
            count = row_max.shape[-2]
            groups = F.pad(row_max.squeeze(-1), (0, (-count) % token_group))
            groups = groups.reshape(*groups.shape[:-1], -1, token_group)
            row_max = groups.amax(-1, keepdim=True).expand_as(groups).reshape(*row_max.shape[:-2], -1)
            row_max = row_max[..., :count, None]
    else:
        raise ValueError(f"Unsupported outer mode: {outer}")
    return (row_max / (6.0 * 448.0)).clamp_min(1e-30)


def unpack_native_activation(packed: torch.Tensor, scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert Nunchaku SM120 activation layouts into FP32 E2M1 values/scales."""
    m, half_k = packed.shape
    k = half_k * 2
    words = packed.view(torch.int32).reshape(m//256, k//64, 16, 32, 2, 2).transpose(-1, -2).contiguous()
    words = words.reshape(m//256, k//64, 1, 16, 8, 4, 2, 2, 1, 1)
    codes = (words >> torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)) & 15
    codes = codes.permute(0, 3, 6, 4, 8, 1, 2, 7, 5, 9).reshape(m, k)
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.],
                       device=packed.device, dtype=torch.float32)
    values = lut[codes.long()]
    # [block_m,k64,warp8,row8,row_quarter4,k_group4] -> ordinary rows.
    unpacked_scales = scales.reshape(m//256, k//64, 8, 8, 4, 4)
    unpacked_scales = unpacked_scales.permute(0, 2, 4, 3, 1, 5).contiguous().reshape(m, k//16)
    return values, unpacked_scales


def pack_native_activation(codes: torch.Tensor, scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack legal E2M1-valued [M,K] activations and E4M3 [M,K/16] scales.

    K must be padded to a multiple of 128. M is padded here to 256. The packing
    is implemented by PyTorch CUDA transforms; the following GEMM is native
    FP4, but these transforms are not a fused high-performance I6 quantizer.
    """
    from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
    m, k = codes.shape
    if k % 128 or scales.shape != (m, k//16):
        raise ValueError("expected codes [M,K%128==0] and scales [M,K/16]")
    padded_m = _ceil(m, 256)
    codes = F.pad(codes, (0, 0, 0, padded_m-m))
    scales = F.pad(scales.float(), (0, 0, 0, padded_m-m)).to(torch.float8_e4m3fn)
    # The caller supplies legal E2M1 values; encode them without a [M,K,16]
    # temporary codebook-distance tensor.
    a = codes.abs()
    encoded = ((a > .25).int() + (a >= .75).int() + (a > 1.25).int()
               + (a >= 1.75).int() + (a > 2.5).int() + (a >= 3.5).int() + (a > 5).int())
    encoded = encoded | ((codes < 0).int() << 3)
    packed = NunchakuWeightPacker(4, warp_n=256).pack_weight(encoded)
    packed = packed.view(torch.int32).reshape(padded_m//256, k//64, 16, 32, 2, 2)
    packed = packed.transpose(-1, -2).contiguous().view(torch.uint8).reshape(padded_m, k//2)
    # Direct equivalent of warp_n=32 pack_scale, without float8->BF16 roundtrip.
    packed_scales = scales.reshape(padded_m//256, 8, 4, 8, k//64, 4)
    packed_scales = packed_scales.permute(0, 4, 1, 3, 2, 5).contiguous().reshape(k//16, padded_m)
    return packed, packed_scales


class NativeQuantLinear(nn.Module):
    """Fused NVFP4 residual plus BF16/FP16 low-rank correction.

    ``residual`` is [out,in], ``down`` is [rank,in], ``up`` is [out,rank].
    Supplied E4M3 ``scales`` [out,ceil(in/16)] and scalar ``global_scale`` are
    used verbatim; omitting both invokes our weight quantizer. The public scale
    scalar remains FP32 even though the official converter temporarily casts
    its scalar to the layer dtype. All packed factors use BF16 by default.

    ``outer != 'unit'`` explicitly smooths and row-normalizes activations,
    invokes native kernels with unit smoothing, rescales outputs and adds bias
    outside the GEMM. This path has measurable transform overhead.
    """

    @torch.no_grad()
    def __init__(self, residual, down, up, *, smooth=None, bias=None, scales=None,
                 global_scale=None, permutation=None, outer="unit", token_group=1,
                 spatial=False, spatial_strength=4., image_tokens=False):
        super().__init__()
        from deepcompressor.backend.nunchaku.convert import convert_to_nunchaku_w4x4y16_linear_state_dict
        from nunchaku.models.linear import SVDQW4A4Linear

        if residual.ndim != 2:
            raise ValueError("residual must have shape [out,in]")
        self.out_features, self.in_features = residual.shape
        if min(self.in_features, self.out_features) < 1:
            raise ValueError("empty linear dimensions are unsupported")
        if down.ndim != 2 or up.ndim != 2 or down.shape[1] != self.in_features:
            raise ValueError("down must have shape [rank,in] and up [out,rank]")
        self.rank = down.shape[0]
        if up.shape != (self.out_features, self.rank):
            raise ValueError("low-rank factor shapes disagree")
        self.physical_rank = max(16, _ceil(self.rank, 16))
        if self.physical_rank > 1024:
            raise ValueError("Nunchaku supports physical rank <=1024")
        if outer not in ("unit", "tensor", "token", "group") or token_group < 1:
            raise ValueError("invalid outer mode or token_group")
        if (scales is None) != (global_scale is None):
            raise ValueError("scales and global_scale must be provided together")
        self.outer, self.token_group = outer, int(token_group)
        if spatial_strength < 0 or not math.isfinite(spatial_strength):
            raise ValueError("spatial_strength must be finite and nonnegative")
        self.spatial, self.spatial_strength = bool(spatial), float(spatial_strength)
        # Token length cannot identify text: 256 text tokens are also square.
        # The caller must identify image-only layers using model semantics.
        self.image_tokens = bool(image_tokens)
        self.last_execution = "not_run"
        self.physical_in, self.physical_out = _ceil(self.in_features, 128), _ceil(self.out_features, 128)
        dtype = residual.dtype if residual.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
        device = residual.device
        residual = residual.detach()
        down, up = down.detach().to(device=device, dtype=dtype), up.detach().to(device=device, dtype=dtype)
        sm = torch.ones(self.in_features, device=device, dtype=dtype) if smooth is None else smooth.to(device=device, dtype=dtype)
        if sm.shape != (self.in_features,) or not torch.isfinite(sm).all() or not (sm > 0).all():
            raise ValueError("smooth must be a positive finite [in] vector")
        self.register_buffer("smooth", sm.clone())
        if bias is not None:
            bias = bias.detach().to(device=device, dtype=dtype)
            if bias.shape != (self.out_features,):
                raise ValueError("bias must have shape [out]")
        self.register_buffer("bias", None if bias is None else bias.clone())
        if permutation is not None:
            permutation = permutation.detach().to(device=device, dtype=torch.long)
            if permutation.shape != (self.in_features,) or not torch.equal(
                permutation.sort().values, torch.arange(self.in_features, device=device)
            ):
                raise ValueError("permutation must contain each input channel exactly once")
        self.register_buffer("permutation", permutation)
        supplied_scales = scales is not None
        if scales is None:
            rep = nvfp4(residual, return_metadata=True)
            residual, scales, global_scale = rep.values, rep.block_scale, rep.outer_scale
        scales = scales.detach().to(device=device).float().reshape(self.out_features, -1)
        if scales.shape[1] != _ceil(self.in_features, 16) // 16:
            raise ValueError("scales must have one entry per output channel and block of 16 inputs")
        if not torch.isfinite(scales).all() or (scales < 0).any() or (scales > 448).any():
            raise ValueError("scales must be nonnegative finite E4M3 values")
        if not torch.equal(scales, scales.to(torch.float8_e4m3fn).float()):
            raise ValueError("supplied scales are not exactly representable in E4M3")
        global_scale = torch.as_tensor(global_scale, dtype=torch.float32, device=device).reshape(-1)
        if global_scale.numel() != 1 or not torch.isfinite(global_scale).all() or not (global_scale > 0).all():
            raise ValueError("global_scale must be one positive finite FP32 scalar")
        if not torch.isfinite(residual).all() or not torch.isfinite(down).all() or not torch.isfinite(up).all():
            raise ValueError("weights and low-rank factors must be finite")
        padded_weight = F.pad(residual.to(dtype), (0, self.physical_in-self.in_features, 0, self.physical_out-self.out_features))
        padded_scales = F.pad(scales, (0, self.physical_in//16-scales.shape[1], 0, self.physical_out-self.out_features), value=1)
        padded_down = F.pad(down, (0, self.physical_in-self.in_features, 0, self.physical_rank-self.rank))
        padded_up = F.pad(up, (0, self.physical_rank-self.rank, 0, self.physical_out-self.out_features))
        padded_smooth = F.pad(sm, (0, self.physical_in-self.in_features), value=1)
        if outer != "unit":
            # forward() already supplies X/s/g, so the low-rank factors are
            # unmodified and must not be unsmoothed a second time by converter.
            padded_smooth = torch.ones_like(padded_smooth)
        packed_bias = None if bias is None or outer != "unit" else F.pad(bias, (0, self.physical_out-self.out_features))
        packed = convert_to_nunchaku_w4x4y16_linear_state_dict(
            padded_weight, scale=global_scale, subscale=padded_scales.reshape(self.physical_out, 1, -1, 1),
            lora=(padded_down, padded_up), smooth=padded_smooth, bias=packed_bias, float_point=True,
        )
        self.native = SVDQW4A4Linear(self.physical_in, self.physical_out, rank=self.physical_rank,
                                    bias=True, precision="nvfp4", torch_dtype=dtype, device=device)
        names = {"smooth": "smooth_factor", "smooth_orig": "smooth_factor_orig",
                 "lora_down": "proj_down", "lora_up": "proj_up"}
        for key, value in packed.items():
            if key != "wtscale":
                getattr(self.native, names.get(key, key)).copy_(value)
        # The official converter casts outer scale to BF16 before returning it.
        # Preserve the caller's selected FP32 scale for native GEMM alpha.
        self.native.wtscale = float(global_scale.item())
        self.register_buffer("weight_global_scale", global_scale.clone())
        self.metadata = {
            "execution_kind": "native_nvfp4", "in_features": self.in_features,
            "out_features": self.out_features, "physical_in": self.physical_in,
            "physical_out": self.physical_out, "rank": self.rank, "physical_rank": self.physical_rank,
            "dtype": str(dtype), "outer": outer, "token_group": self.token_group,
            "permutation": permutation is not None, "parameters_already_permuted": True,
            "selected_scales_supplied": supplied_scales, "outer_scale_preserved_fp32": True,
            "activation_codes": "unrounded block max/6; stored scales rounded to E4M3",
            "lowrank_input": "unquantized; raw input times BF16(down/smooth) for unit outer",
            "bias_outside_rescaling": outer != "unit",
            "native_i6": bool(spatial and image_tokens), "spatial": bool(spatial),
            "spatial_strength": self.spatial_strength, "image_tokens": self.image_tokens,
            "spatial_initial_codes": "exact native quantizer codes; unchanged unquantized lowrank intermediate",
            "spatial_residual_execution": "custom packed activations -> native.forward_quant -> gemm_w4a4_fp4",
            "spatial_guard": "explicit image_tokens plus 3D square even-sided image grid; other inputs use native baseline",
            "spatial_overhead": "PyTorch CUDA unpack/coordinate-round/pack; native quantize runs once for lowrank",
        }
        self.requires_grad_(False)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)
        # Nunchaku stores alpha as a Python scalar rather than a buffer.
        self.native.wtscale = float(self.weight_global_scale.item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features or x.ndim not in (2, 3):
            raise ValueError("expected [tokens,in] or [batch,tokens,in]")
        if not x.is_cuda:
            raise RuntimeError("NativeQuantLinear requires CUDA; no simulated fallback is provided")
        if x.dtype != self.native.proj_down.dtype:
            raise TypeError(f"input dtype must be {self.native.proj_down.dtype}, got {x.dtype}")
        squeeze = x.ndim == 2
        tokens = x.shape[-2]
        side = math.isqrt(tokens)
        use_spatial = (self.spatial and self.image_tokens and not squeeze and side*side == tokens
                       and side % 2 == 0 and self.spatial_strength > 0)
        if squeeze:
            x = x.unsqueeze(0)
        if self.permutation is not None:
            x = x.index_select(-1, self.permutation)
        if self.outer != "unit":
            x = x / self.smooth
            g = activation_outer_scale(x, self.outer, self.token_group)
            x = (x.float() / g).to(x.dtype)
        if self.physical_in != self.in_features:
            x = F.pad(x, (0, self.physical_in-self.in_features))
        x = x.contiguous()
        if use_spatial:
            batch, tokens, channels = x.shape
            # Keep the exact unquantized low-rank activation produced by the
            # normal fused quantize/down kernel; only replace its FP4 branch.
            packed, ascales, lora_act = self.native.quantize(x.reshape(-1, channels))
            codes, block_scales = unpack_native_activation(packed, ascales)
            codes = codes[:batch*tokens].reshape(batch, tokens, channels//16, 16)
            block_scales = block_scales[:batch*tokens].reshape(batch, tokens, channels//16, 1)
            activation = x
            if self.outer == "unit":
                activation = x / F.pad(self.smooth, (0, self.physical_in-self.in_features), value=1)
            values = (codes * block_scales.float()).reshape_as(x).to(x.dtype)
            initial = NVFP4Tensor(values, codes, block_scales, x.new_ones((), dtype=torch.float32))
            selected = spatial_balanced_nvfp4(
                activation, strength=self.spatial_strength, tile=2, outer="unit",
                round_scale_first=False, return_metadata=True, initial_metadata=initial,
            )
            custom, custom_scales = pack_native_activation(
                selected.codes.reshape(-1, channels), selected.block_scale.reshape(-1, channels//16)
            )
            output = torch.empty(batch*tokens, self.physical_out, dtype=x.dtype, device=x.device)
            self.native.forward_quant(custom, custom_scales, lora_act, output=output)
            y = output.reshape(batch, tokens, self.physical_out)[..., :self.out_features]
            self.last_execution = "native_nvfp4_spatial"
        else:
            y = self.native(x)[..., :self.out_features]
            self.last_execution = "native_nvfp4_baseline"
        if self.outer != "unit":
            y = y.float() * g
            if self.bias is not None:
                y = y + self.bias.float()
            y = y.to(x.dtype)
        return y.squeeze(0) if squeeze else y


def build_native(residual, down, up, *, smooth=None, bias=None, scales=None,
                 global_scale=None, permutation=None, outer="unit", token_group=1,
                 spatial=False, spatial_strength=4., image_tokens=False):
    """Build a packed native layer; see NativeQuantLinear's coordinate convention."""
    return NativeQuantLinear(residual, down, up, smooth=smooth, bias=bias, scales=scales,
                             global_scale=global_scale, permutation=permutation,
                             outer=outer, token_group=token_group, spatial=spatial,
                             spatial_strength=spatial_strength, image_tokens=image_tokens)
