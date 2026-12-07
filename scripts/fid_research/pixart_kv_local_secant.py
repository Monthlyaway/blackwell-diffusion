"""Use native rounded text K/V output secants for two shared PixArt gain VJPs."""
from contextlib import ExitStack, contextmanager
import math
from unittest.mock import patch

import torch
from torch.autograd.function import once_differentiable

from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
from pixart_native_vjp import hidden_rows, physical_up
from pixart_text_kv_calibrate import LAYERS
from pixart_trajectory_vjp import kv_signature


class _GainSecant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, actual, gain, slope):
        if (actual.shape != slope.shape or actual.dtype != torch.bfloat16 or slope.dtype != torch.float32
                or actual.device != slope.device or gain.device != actual.device or gain.ndim != 0
                or gain.dtype != torch.float32 or slope.requires_grad):
            raise ValueError('Expected a BF16 native output, aligned frozen FP32 slope and one FP32 gain')
        ctx.save_for_backward(slope)
        return actual

    @staticmethod
    @once_differentiable
    def backward(ctx, cotangent):
        slope, = ctx.saved_tensors
        return cotangent, (cotangent.float() * slope).sum(dtype=torch.float32), None


def _slope_moments(analytic, physical, valid):
    """Per-coordinate sums, divided by valid token count for equal prompt weighting."""
    a, s = analytic[valid].double(), physical[valid].double()
    return torch.stack((a.square().sum(), s.square().sum(), (a*s).sum(),
                        (s == 0).sum(), s.new_tensor(s.numel()))) / len(s)


def _slope_audit(moments):
    a2, s2, dot, zero, count = moments
    return dict(ste_secant_cosine=dot/math.sqrt(a2*s2) if a2*s2 > 0 else None,
                secant_to_ste_norm=math.sqrt(s2/a2) if a2 > 0 else None,
                zero_secant_fraction=zero/count, moments=moments)


class NativeShadowKV:
    """Prepare after construction of the frozen NativePixArtVJP on the same pipeline.

    Enter at(trace, gain_leaf) for the entire trajectory_vjp call inside the caller's
    deterministic-down control. The context yields one JSON-serializable slope audit.
    Each prompt needs two extra native text projections per K/V module.
    """
    @torch.no_grad()
    def __init__(self, pipe, ops, center=(.5, .5), h=.125):
        self.transformer = pipe.transformer
        self.ops = ops
        self.center = torch.as_tensor(center, dtype=torch.float32, device=ops.device).detach().clone()
        self.h = float(h)
        if (ops._active or self.transformer.training or self.center.shape != (2,)
                or not self.center.isfinite().all() or not math.isfinite(self.h) or self.h <= 0):
            raise ValueError('Require inactive frozen native operators, two finite gains and positive radius')
        if (set(ops.kv) != set(LAYERS) or any(self.transformer.get_submodule(k) is not ops.layers[k] for k in LAYERS)
                or any(p.requires_grad for p in self.transformer.parameters())):
            raise ValueError('K/V parents differ from the frozen native transformer')
        # Temporary in-place packing requires each registered parameter to own its storage.
        up_storages = [m.native.proj_up.untyped_storage().data_ptr() for m in ops.layers.values()]
        if len(set(up_storages)) != len(up_storages):
            raise ValueError('Shared native up-parameter storage')
        center64 = self.center.cpu().double()
        limits = torch.stack((center64 - self.h, center64 + self.h))
        if (not torch.isfinite(limits).all() or not torch.equal(limits, limits.float().double())
                or not torch.all(limits[1] > limits[0])):
            raise ValueError('Physical probe gains must be distinct and representable in FP32')

        self.endpoints = {}
        packer = NunchakuWeightPacker(4)
        for name in LAYERS:
            _, _, old, new, _, axis, original = ops.kv[name]
            parameter = ops.layers[name].native.proj_up
            if (axis != int(name.endswith('to_v')) or parameter.dtype != torch.bfloat16
                    or not torch.equal(parameter, original) or parameter.device != ops.device):
                raise ValueError('Changed native SVD32 up parameter at '+name)
            pair = []
            for gain in limits[:, axis].tolist():
                logical = physical_up(old, new, gain)
                packed = packer.pack_lowrank_weight(logical, down=False)
                if (packed.shape != parameter.shape or not torch.isfinite(logical).all()
                        or not torch.equal(packer.unpack_lowrank_weight(packed, down=False), logical)):
                    raise ValueError('Invalid native up packing at '+name)
                pair.append(packed.to(parameter.device))
            self.endpoints[name] = pair

    @torch.no_grad()
    def _captions(self, trace):
        conditioning = trace['conditioning']
        em, mask = (conditioning[k].detach().to(self.ops.device)
                    for k in ('encoder_hidden_states', 'encoder_attention_mask'))
        if (em.shape != (2, 300, 4096) or em.dtype != torch.bfloat16 or not em.isfinite().all()
                or mask.shape != (2, 300) or not ((mask == 0) | (mask == 1)).all()
                or not (mask.sum(1) > 0).all()):
            raise ValueError('Expected paired CFG caption embeddings and nonempty binary token masks')
        width = self.ops.layers[LAYERS[0]].in_features
        x = self.transformer.caption_projection(em).view(2, 300, width).contiguous()
        if x.dtype != torch.bfloat16 or not x.isfinite().all():
            raise ValueError('Invalid projected CFG captions')
        return x, mask.bool()

    @torch.no_grad()
    def _probe(self, name, x, mask):
        layer = self.ops.layers[name]
        parameter = layer.native.proj_up
        center_packed = self.ops._bank[name][0]
        if not torch.equal(parameter, center_packed):
            raise ValueError('Physical center is missing at '+name)
        normal_quantize = layer.native.quantize
        intermediates = []

        def capture(*args, **kwargs):
            packed = normal_quantize(*args, **kwargs)
            h = hidden_rows(packed[2], x.shape[0]*x.shape[1], self.ops.lut)
            intermediates.append(h.reshape(*x.shape[:2], 32))
            return packed

        outputs = []
        try:
            with patch.object(layer.native, 'quantize', capture):
                for endpoint in self.endpoints[name]:
                    parameter.copy_(endpoint)
                    y = layer(x)
                    if (layer.last_execution != 'native_nvfp4_baseline' or y.shape != (*x.shape[:2], layer.out_features)
                            or y.dtype != torch.bfloat16 or len(intermediates) != len(outputs) + 1):
                        raise ValueError('Unexpected native endpoint path at '+name)
                    # FP32 copies preserve the exact BF16 endpoint values even if the native buffer is reused.
                    outputs.append(y.float())
        finally:
            parameter.copy_(center_packed)
        lo, hi = outputs
        slope = (hi-lo) / (2*self.h)
        if not torch.equal(*intermediates) or not torch.isfinite(slope).all():
            raise ValueError('Inconsistent native down hidden or invalid endpoint difference at '+name)
        direction = self.ops.kv[name][4]
        with torch.autocast(device_type=x.device.type, enabled=False):
            analytic = intermediates[0].float() @ direction.T
        moments = torch.stack([_slope_moments(analytic[i], slope[i], mask[i]) for i in range(2)])
        if not moments.isfinite().all():
            raise ValueError('Nonfinite native slope moments at '+name)
        return slope, moments

    @contextmanager
    def at(self, trace, gain_leaf):
        if (self.ops._active or torch.is_inference_mode_enabled() or not gain_leaf.is_leaf
                or gain_leaf.dtype != torch.float32 or gain_leaf.device != self.ops.device
                or not gain_leaf.requires_grad or not torch.equal(gain_leaf.detach(), self.center)):
            raise ValueError('Expected an inactive center and a matching grad-enabled FP32 [K,V] leaf')
        x, mask = self._captions(trace)
        # The constant center disables the old gain derivative. Its input Jacobians and
        # regular native forward path continue to be used by all 280 parent operators.
        with self.ops.at(self.center), ExitStack() as stack:
            if kv_signature(self.transformer) != trace['kv_sha256']:
                raise ValueError('Local physical center differs from the captured K/V weights')
            last_input = None
            last_version = None

            def check_captions(actual):
                nonlocal last_input, last_version
                ver = None if actual.is_inference() else actual._version
                if ver is None or actual is not last_input or ver != last_version:
                    if actual.dtype != x.dtype or actual.device != x.device or not torch.equal(actual, x):
                        raise ValueError('Deployed K/V call did not receive the measured projected CFG captions')
                    last_input, last_version = actual, ver

            layer_moments = []
            for name in LAYERS:
                slope, moments = self._probe(name, x, mask)
                layer_moments.append(moments)
                layer = self.ops.layers[name]
                axis = self.ops.kv[name][5]
                normal = layer.forward

                def forward(actual, _normal=normal, _slope=slope, _axis=axis):
                    check_captions(actual)
                    y = _normal(actual)
                    if not torch.is_grad_enabled():
                        return y
                    return _GainSecant.apply(y, gain_leaf[_axis], _slope)

                stack.enter_context(patch.object(layer, 'forward', forward))

            values = torch.stack(layer_moments).cpu()
            branches = {}
            axes = [self.ops.kv[layer][5] for layer in LAYERS]
            for branch, label in enumerate(('negative', 'positive')):
                branches[label] = {key: _slope_audit(values[[i for i, a in enumerate(axes) if a == axis],
                                                            branch].sum(0).tolist())
                                   for axis, key in enumerate(('K', 'V'))}
            yield dict(physical_endpoint_calls=2*len(LAYERS), valid_tokens=mask.sum(1).tolist(),
                       center=self.center.tolist(), h=self.h, kv_sha256=trace['kv_sha256'],
                       moment_order=['ste_squared', 'physical_squared', 'ste_dot_physical',
                                     'physical_zero_count', 'count'],
                       weighting='Each active token has weight 1/n_active within each CFG branch and prompt.',
                       layer_moments=dict(zip(LAYERS, values.tolist(), strict=True)), branches=branches)
