"""Capture PixArt's terminal native FP4 inputs and replay its physical FF bias."""
from __future__ import annotations

from contextlib import ExitStack
from io import BytesIO
from inspect import signature
import math
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from pixart_bias_search import score_precision
from pixart_clean_vjp import decoded_rgb_uint8
from pixart_terminal_cpu_scorer import cpu_features_and_vjp
import pixart_terminal_gradient as pilot


def metadata(t):
    return {'shape': list(t.shape), 'stride': list(t.stride()), 'dtype': str(t.dtype), 'device': str(t.device)}


def host(t):
    return t.detach().to('cpu', copy=True)


def check_scoring_repeat(actual, expected):
    a = np.asarray(actual).reshape(-1).astype(np.float64)
    b = np.asarray(expected).reshape(-1).astype(np.float64)
    if a.shape != (2048,) or b.shape != a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid Clean-FID features in the replay check")
    err = a - b
    relative = float(np.linalg.norm(err)/max(np.linalg.norm(b), 1e-12))
    maximum = float(np.abs(err).max())
    if relative > 1e-5 or maximum > 5e-5:
        raise ValueError(f"PNG and replay feature discrepancy: relative L2 {relative}, max abs {maximum}")
    return {"scorer_repeat_relative_l2": relative, "scorer_repeat_max_abs": maximum}


def layer_for(pipe):
    layer = pipe.transformer.transformer_blocks[-1].ff.net[2]
    if (layer.outer != 'unit' or layer.spatial or layer.native.precision != 'nvfp4'
            or layer.physical_out != layer.out_features or layer.native.bias is None):
        raise ValueError('Expected ordinary native PixArt FF output with a physically folded bias')
    return layer


def capture_packed(pipe, row, steps, resolution):
    """Return (CPU capture dict, original PIL) from one ordinary complete trajectory."""
    layer = layer_for(pipe)
    native = layer.native
    actual = native.forward_quant
    sig = signature(actual)
    if list(sig.parameters) != ['quantized_x', 'ascales', 'lora_act', 'output']:
        raise ValueError(f'Unsupported native forward_quant signature {sig}')
    calls, packed = 0, {}

    def count(_m, _a):
        nonlocal calls
        calls += 1

    def collect(*args, **kwargs):
        if calls != steps:
            return actual(*args, **kwargs)
        if packed:
            raise ValueError('Repeated native FF projection at terminal step')
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        out = bound.arguments['output']
        if out is None:
            raise ValueError('Registered ordinary native forward requires a preallocated output')
        result = actual(*args, **kwargs)
        if result.data_ptr() != out.data_ptr():
            raise ValueError('Native output does not alias the supplied output buffer')
        # The real kernel accepts and returns these buffers; its inputs are read-only.
        # Save the realized low-rank accumulation. Re-running quantize can change it.
        for dst, src in [('qact', 'quantized_x'), ('ascales', 'ascales'), ('lora_act', 'lora_act')]:
            tensor = bound.arguments[src]
            packed[dst] = host(tensor)
            packed[dst + '_meta'] = metadata(tensor)
        packed.update(packed_bias=host(native.bias), output_meta=metadata(out), precision=native.precision,
                      positional=list(sig.parameters)[:len(args)], keywords=list(kwargs), wtscale=float(native.wtscale),
                      act_unsigned=bool(native.act_unsigned), physical_in=layer.physical_in, physical_out=layer.physical_out,
                      rank=layer.physical_rank, kernel_output=host(result))
        return result

    with ExitStack() as stack:
        stack.enter_context(pipe.transformer.register_forward_pre_hook(count))
        stack.enter_context(patch.object(native, 'forward_quant', collect))
        captured, image = pilot.capture(pipe, row, steps, resolution)
    if calls != steps or not packed:
        raise ValueError('Missing actual terminal native FF call')
    ff = captured['ff']
    n = ff.shape[0] * ff.shape[1]
    padded = packed['qact'].shape[0]
    if (ff.ndim != 3 or packed['qact'].dtype != torch.uint8 or packed['ascales'].dtype != torch.float8_e4m3fn
            or packed['lora_act'].dtype != torch.float32 or packed['packed_bias'].dtype != torch.bfloat16
            or padded != (n + 255) // 256 * 256 or packed['qact'].shape != (padded, layer.physical_in // 2)
            or packed['ascales'].shape != (layer.physical_in // 16, padded)
            or packed['lora_act'].shape != (padded, layer.physical_rank)
            or packed['output_meta']['shape'] != [n, layer.physical_out]):
        raise ValueError('Unexpected native FP4 token, rank, channel geometry or buffer dtype')
    pilot.exact_tensor('captured native forward_quant output', packed.pop('kernel_output').reshape_as(ff), ff)
    packed.update(unpadded_rows=n, padded_rows=padded, logical_ff_shape=list(ff.shape))
    captured['packed'] = packed
    return captured, image


def move_suffix(c, device):
    # Move only suffix state; packed activations and the decoder output are large
    # and have separate lifetimes. The scheduler stores its sigmas on CPU.
    keys = ['gate', 'residual', 'embedded', 'timesteps', 't', 'x_t']
    def for_grad(t):
        moved = t.to(device)
        return moved.clone() if moved.is_inference() else moved

    return {**{k: for_grad(c[k]) for k in keys}, 'history': [for_grad(v) if v is not None else None for v in c['history']],
            'sigmas': c['sigmas'].cpu(), 'step_index': c['step_index'], 'lower_order_nums': c['lower_order_nums']}


@torch.no_grad()
def actual_ff(pipe, capture, logical_bias, require_original):
    layer = layer_for(pipe)
    native = layer.native
    device = native.bias.device
    p = capture['packed']
    if (not isinstance(logical_bias, torch.Tensor) or logical_bias.shape != (layer.out_features,)
            or not torch.isfinite(logical_bias).all() or p['wtscale'] != float(native.wtscale)
            or p['precision'] != native.precision or p['act_unsigned'] != bool(native.act_unsigned)
            or p['rank'] != layer.physical_rank or p['physical_in'] != layer.physical_in or p['physical_out'] != layer.physical_out):
        raise ValueError('Invalid physical bias or incompatible native layer')
    packed = pilot.pack_bias(logical_bias.to(device)).detach()
    baseline = torch.equal(packed, p['packed_bias'].to(device))
    if require_original and not baseline:
        raise ValueError('Requested original replay at a physically different checkpoint')
    args = {}
    for key, arg in [('qact', 'quantized_x'), ('ascales', 'ascales'), ('lora_act', 'lora_act')]:
        t = p[key].to(device)
        m = metadata(t)
        if any(m[f] != p[key + '_meta'][f] for f in ('shape', 'stride', 'dtype')):
            raise ValueError(f'Incompatible saved packed buffer {key}')
        args[arg] = t
    om = p['output_meta']
    if om['dtype'] != str(native.bias.dtype):
        raise ValueError('Native output dtype changed')
    args['output'] = torch.empty_strided(om['shape'], om['stride'], dtype=native.bias.dtype, device=device)
    original = native.bias.detach().clone()
    try:
        native.bias.copy_(packed)
        result = native.forward_quant(*(args[k] for k in p['positional']), **{k: args[k] for k in p['keywords']})
        ff = result.reshape(p['logical_ff_shape'])
        if baseline:
            pilot.exact_tensor('native forward_quant at captured bias', ff, capture['ff'].to(device))
    finally:
        native.bias.copy_(original)
    return ff, baseline


def suffix(pipe, c, ff):
    transformer = pipe.transformer
    h = c['gate'] * ff + c['residual']
    shift, scale = (transformer.scale_shift_table[None] + c['embedded'][:, None]).chunk(2, dim=1)
    h = transformer.proj_out(transformer.norm_out(h) * (1 + scale) + shift).squeeze(1)
    p = transformer.config.patch_size
    height, width = c['x_t'].shape[-2:]
    h = h.reshape(-1, height // p, width // p, p, p, transformer.out_channels)
    pred = torch.einsum('nhwpqc->nchpwq', h).reshape(-1, transformer.out_channels, height, width)
    uncond, cond = pred.chunk(2)
    guided = (uncond + 4.5 * (cond - uncond)).chunk(2, dim=1)[0]
    sched = type(pipe.scheduler).from_config(pipe.scheduler.config)
    sched.set_timesteps(len(c['timesteps']), device=ff.device)
    pilot.exact_tensor('timesteps', sched.timesteps, c['timesteps'])
    pilot.exact_tensor('sigmas', sched.sigmas.cpu(), c['sigmas'])
    sched._step_index = c['step_index']
    sched.lower_order_nums = c['lower_order_nums']
    sched.model_outputs = list(c['history'])
    latent = sched.step(guided, c['t'], c['x_t'], return_dict=False)[0]
    return pred, guided, latent


def decode(pipe, latent):
    return pipe.vae.decode(latent.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor, return_dict=False)[0]


def forward(pipe, capture, logical_bias, evaluator, verify_original):
    with torch.no_grad():
        ff, original = actual_ff(pipe, capture, logical_bias, verify_original)
        c = move_suffix(capture, ff.device)
        pred, guided, latent = suffix(pipe, c, ff)
        decoded = decode(pipe, latent)
        pixels = decoded_rgb_uint8(decoded)[0]
        if original:
            for name, current in [('prediction', pred), ('guided', guided), ('x0', latent), ('decoded', decoded)]:
                pilot.exact_tensor(name, current, capture[name].to(current.device))
            if not np.array_equal(pixels, decoded_rgb_uint8(capture['decoded'])[0]):
                raise ValueError('Native replay RGB differs from captured pipeline RGB')
        image = Image.fromarray(pixels)
        with score_precision(), BytesIO() as encoded:
            image.save(encoded, format='PNG', compress_level=0)
            encoded.seek(0)
            features = torch.from_numpy(evaluator.fid_features([encoded]))
        if features.shape != (1, 2048) or not torch.isfinite(features).all():
            raise ValueError('Invalid replay clean FID features')
    return ff, c, latent, decoded, image, features, {'capture_bias_exact': original}


def replay_packed(pipe, capture, logical_bias, gpu_evaluator, *, verify_original=False):
    """Return (actual replay PIL, clean feature[2048] numpy, audit) at a physical BF16 bias."""
    _, _, _, _, image, features, audit = forward(pipe, capture, logical_bias, gpu_evaluator, verify_original)
    return image, features[0].numpy(), audit


def packed_bias_vjp(pipe, capture, logical_bias, gpu_evaluator, cpu_evaluator, cotangent, *, expected_feature=None,
                    verify_original=False):
    """Return CPU FP32 logical-channel VJP for the physically folded bias and an audit.

    Actual native GEMM computes the primal FF tensor at the current packed bias. Its additive
    BF16 bias uses an identity STE in the backward pass, reducing all token/CFG gradients in FP32.
    Other timesteps, inputs, low-rank activations and all model weights remain fixed.
    """
    ff, c, latent, decoded, _, features, audit = forward(pipe, capture, logical_bias, gpu_evaluator, verify_original)
    if expected_feature is not None:
        reference = torch.as_tensor(expected_feature).reshape_as(features).cpu().float()
        audit.update(check_scoring_repeat(features, reference))
    weights = torch.as_tensor(cotangent, device='cpu', dtype=torch.float32).reshape_as(features)
    with score_precision():
        grad_pixels, agreement = cpu_features_and_vjp(decoded.detach().cpu(), cpu_evaluator, weights, features)
    with torch.enable_grad():
        leaf = latent.detach().requires_grad_()
        pixels = decode(pipe, leaf)
        pilot.exact_tensor('VAE backward replay at current bias', pixels, decoded)
        del decoded
        grad_latent, = torch.autograd.grad(pixels, leaf, grad_pixels.to(pixels))
        del pixels, leaf, grad_pixels
        terminal = ff.detach().requires_grad_()
        _, _, x0 = suffix(pipe, c, terminal)
        pilot.exact_tensor('backward replay terminal latent', x0, latent)
        grad_ff, = torch.autograd.grad(x0, terminal, grad_latent)
        gradient = grad_ff.sum(dim=(0, 1), dtype=torch.float32).cpu()
    audit.update(agreement, feature_cotangent_norm=float(weights.norm()), latent_cotangent_norm=float(grad_latent.float().norm()),
                 physical_bias_logical_gradient_norm=float(gradient.norm()))
    if not all(math.isfinite(audit[k]) and audit[k] > 0 for k in ('feature_cotangent_norm', 'latent_cotangent_norm', 'physical_bias_logical_gradient_norm')):
        raise ValueError(f'Degenerate terminal physical bias VJP {audit}')
    return gradient, audit
