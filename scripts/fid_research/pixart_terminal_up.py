"""Replay and differentiate the packed rank32 up matrix of the last PixArt FF block."""
from io import BytesIO

import numpy as np
from PIL import Image
import torch

from blackwell_quant.research.deterministic_down import analytic_offsets, unpack_hidden
from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
from pixart_terminal_packed import (check_scoring_repeat, cpu_features_and_vjp, decode,
                                    decoded_rgb_uint8, layer_for, metadata, move_suffix,
                                    pilot, score_precision, suffix)


def pack_up(logical_up):
    if (logical_up.shape != (1152, 32) or logical_up.dtype != torch.bfloat16
            or not torch.isfinite(logical_up).all()):
        raise ValueError("Expected a finite physical PixArt BF16 [1152,32] up matrix")
    return NunchakuWeightPacker(4).pack_lowrank_weight(logical_up.contiguous(), down=False)


def canonical_up(pipe):
    """Return the installed up matrix in logical [output,rank] order, BF16 on CPU."""
    layer = layer_for(pipe)
    if (layer.rank, layer.physical_rank, layer.out_features) != (32, 32, 1152):
        raise ValueError("Expected the SVD32 PixArt terminal FF output")
    packed = layer.native.proj_up.detach().cpu()
    logical = NunchakuWeightPacker(4).unpack_lowrank_weight(packed, down=False)
    if not torch.equal(pack_up(logical), packed):
        raise ValueError("Up packing did not round-trip")
    return logical.clone()


@torch.no_grad()
def physical_ff(pipe, capture, logical_up):
    """Run native.forward_quant on captured buffers, temporarily installing only proj_up."""
    layer = layer_for(pipe)
    native = layer.native
    p = capture["packed"]
    device = native.proj_up.device
    if ((p["rank"], p["physical_out"], p["physical_in"]) != (layer.physical_rank, layer.physical_out, layer.physical_in)
            or (layer.rank, layer.physical_rank, layer.out_features) != (32, 32, 1152)
            or p["precision"] != native.precision or p["wtscale"] != float(native.wtscale)
            or p["act_unsigned"] != bool(native.act_unsigned)
            or not torch.equal(native.bias, p["packed_bias"].to(device))):
        raise ValueError("Native layer differs from packed capture")
    args = {}
    for key, arg in [("qact", "quantized_x"), ("ascales", "ascales"), ("lora_act", "lora_act")]:
        t = p[key].to(device)
        shape = metadata(t)
        if any(shape[k] != p[key + "_meta"][k] for k in ("shape", "stride", "dtype")):
            raise ValueError(f"Changed packed buffer {key}")
        args[arg] = t
    output = p["output_meta"]
    if output["dtype"] != str(torch.bfloat16) or list(output["shape"]) != [p["unpadded_rows"], 1152]:
        raise ValueError("Invalid captured FF output geometry")
    args["output"] = torch.empty_strided(output["shape"], output["stride"], dtype=torch.bfloat16, device=device)
    candidate = pack_up(logical_up).to(device)
    baseline = torch.equal(candidate, native.proj_up)
    original = None if baseline else native.proj_up.detach().clone()
    try:
        if original is not None:
            native.proj_up.copy_(candidate)
        ff = native.forward_quant(*(args[k] for k in p["positional"]), **{k:args[k] for k in p["keywords"]})
        if ff.data_ptr() != args["output"].data_ptr():
            raise ValueError("Native forward_quant did not populate the supplied output")
        ff = ff.reshape(p["logical_ff_shape"])
    finally:
        if original is not None:
            native.proj_up.copy_(original)
    if baseline:
        pilot.exact_tensor("native FF at original up", ff, capture["ff"].to(ff.device))
    return ff, baseline


@torch.no_grad()
def forward(pipe, capture, logical_up, evaluator):
    ff, baseline = physical_ff(pipe, capture, logical_up)
    c = move_suffix(capture, ff.device)
    pred, guided, latent = suffix(pipe, c, ff)
    decoded = decode(pipe, latent)
    rgb = decoded_rgb_uint8(decoded)[0]
    if baseline:
        for key, value in [("prediction", pred), ("guided", guided), ("x0", latent), ("decoded", decoded)]:
            pilot.exact_tensor("original up " + key, value, capture[key].to(value.device))
        if not np.array_equal(rgb, decoded_rgb_uint8(capture["decoded"])[0]):
            raise ValueError("Original-up replay changed captured RGB")
    image = Image.fromarray(rgb)
    with score_precision(), BytesIO() as buffer:
        image.save(buffer, format="PNG", compress_level=0)
        buffer.seek(0)
        feature = torch.from_numpy(evaluator.fid_features([buffer]))
    if feature.shape != (1, 2048) or not torch.isfinite(feature).all():
        raise ValueError("Invalid Clean-FID feature after up replay")
    return ff, c, latent, decoded, image, feature, baseline


def replay_up(pipe, capture, logical_up, gpu_evaluator):
    """Return (PIL image, 2048 float features) from the actual native terminal replay."""
    _, _, _, _, image, features, _ = forward(pipe, capture, logical_up, gpu_evaluator)
    return image, features.numpy()[0]


def gradient_and_moment(grad_ff, packed_hidden):
    """Unit LoRA scales: native FP32 accumulation is rounded to BF16 before the up MMA."""
    grad = grad_ff.detach().reshape(-1, grad_ff.shape[-1]).cpu().float()
    n = grad.shape[0]
    if (grad.shape[1] != 1152 or packed_hidden.shape != ((n+255)//256*256, 32)
            or packed_hidden.dtype != torch.float32 or n == 0):
        raise ValueError("Incompatible token, channel or rank layout")
    hidden = unpack_hidden(packed_hidden.detach().cpu(), analytic_offsets())[:n].bfloat16().float()
    gradient = grad.T @ hidden
    moment = hidden.T @ hidden / n
    if not torch.isfinite(gradient).all() or not torch.isfinite(moment).all():
        raise ValueError("Nonfinite up gradient or activation moment")
    return gradient, moment


def up_vjp(pipe, capture, logical_up, gpu_evaluator, cpu_evaluator, cotangent, expected_feature=None):
    """Return (FP32 CPU output-by-rank gradient, token-averaged uncentered 32x32 moment, audit).

    The primal uses native BF16 up and captured FP4 inputs. The derivative
    uses the straight-through derivative for the native FF output rounding.
    """
    ff, c, latent, decoded, _, features, baseline = forward(pipe, capture, logical_up, gpu_evaluator)
    audit = {"capture_up_exact": baseline, "logical_rows": capture["packed"]["unpadded_rows"]}
    if expected_feature is not None:
        audit.update(check_scoring_repeat(features.numpy(), np.asarray(expected_feature).reshape(-1)))
    weights = torch.as_tensor(cotangent, dtype=torch.float32, device="cpu").reshape_as(features)
    with score_precision():
        grad_pixels, agreement = cpu_features_and_vjp(decoded.detach().cpu(), cpu_evaluator, weights, features)
    with torch.enable_grad():
        leaf = latent.detach().requires_grad_()
        pixels = decode(pipe, leaf)
        pilot.exact_tensor("up VJP decoded pixels", pixels, decoded)
        del decoded
        grad_latent, = torch.autograd.grad(pixels, leaf, grad_pixels.to(pixels))
        del pixels, leaf, grad_pixels
        terminal = ff.detach().requires_grad_()
        _, _, x0 = suffix(pipe, c, terminal)
        pilot.exact_tensor("up VJP terminal latent", x0, latent)
        grad_ff, = torch.autograd.grad(x0, terminal, grad_latent)
    gradient, moment = gradient_and_moment(grad_ff, capture["packed"]["lora_act"])
    audit.update(agreement, feature_cotangent_norm=float(weights.norm()),
                 latent_cotangent_norm=float(grad_latent.float().norm()),
                 physical_up_logical_gradient_norm=float(gradient.norm()), activation_second_moment_trace=float(moment.trace()))
    if not np.isfinite(gradient.norm().item()) or not gradient.norm() > 0:
        raise ValueError("Degenerate up VJP")
    return gradient, moment, audit
