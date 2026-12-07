"""Differentiate PixArt terminal FID with respect to the native FP4 weight microscales."""

import math
from io import BytesIO

import numpy as np
from PIL import Image
import torch

from blackwell_quant.native import unpack_native_activation
from pixart_terminal_packed import (
    check_scoring_repeat,
    cpu_features_and_vjp,
    decode,
    decoded_rgb_uint8,
    layer_for,
    metadata,
    move_suffix,
    pilot,
    score_precision,
    suffix,
)


FP8 = torch.float8_e4m3fn
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _scale_bytes(scales):
    if scales.dtype != FP8:
        raise ValueError("Expected E4M3FN weight microscales")
    raw = scales.contiguous().view(torch.uint8)
    if bool((raw > 126).any()):
        raise ValueError("Expected nonnegative finite E4M3FN weight microscales")
    return raw


def pack_scales(logical):
    """Map E4M3FN [N,K/16] to the wscales passed to SM120 GEMM (warp_n=128)."""
    n, groups = logical.shape
    if n % 128 or groups % 4 or min(n, groups) == 0:
        raise ValueError("Expected complete 128-channel and 64-input tiles")
    tile = _scale_bytes(logical).reshape(n // 128, 4, 4, 8, groups // 4, 4)
    return tile.permute(0, 4, 3, 2, 1, 5).contiguous().view(FP8).reshape(groups, n)


def unpack_scales(packed):
    groups, n = packed.shape
    if n % 128 or groups % 4 or min(n, groups) == 0:
        raise ValueError("Invalid native microscale geometry")
    tile = _scale_bytes(packed).reshape(n // 128, groups // 4, 8, 4, 4, 4)
    return tile.permute(0, 4, 3, 2, 1, 5).contiguous().view(FP8).reshape(n, groups)


def unpack_weight(packed):
    """Read physical Nunchaku int8 bytes into exact E2M1 [output,input] values."""
    n, half_k = packed.shape
    k = half_k * 2
    if packed.dtype not in (torch.int8, torch.uint8) or n % 128 or k % 128:
        raise ValueError("Invalid packed FP4 weight geometry")
    words = packed.contiguous().view(torch.int32).reshape(n // 128, k // 64, 1, 8, 8, 4, 2, 2, 1, 1)
    shift = torch.arange(0, 32, 4, dtype=torch.int32, device=packed.device)
    codes = ((words >> shift) & 15).permute(0, 3, 6, 4, 8, 1, 2, 7, 5, 9).reshape(n, k)
    return torch.tensor(E2M1, dtype=torch.float32, device=packed.device)[codes.long()]


def step_scales(original, gradient, fraction, *, ascent=False):
    """Change at most fraction*N entries by one representable ULP; zero scales stay fixed.

    For a FID derivative in physical scale units, sort by the predicted improvement
    using the actual (asymmetric) E4M3 step. Stable ties use logical row-major order.
    """
    if (
        gradient.shape != original.shape
        or gradient.device != original.device
        or not gradient.is_floating_point()
        or not torch.isfinite(gradient).all()
        or not 0 <= fraction <= 1
    ):
        raise ValueError("Invalid microscale gradient or budget")
    raw = _scale_bytes(original)
    budget = math.floor(fraction * raw.numel())
    if not budget:
        return original.clone()
    direction = gradient.sign() if ascent else -gradient.sign()
    neighbor = (raw.to(torch.int16) + direction.to(torch.int16)).clamp(1, 126).byte()
    neighbor = torch.where(raw != 0, neighbor, raw)
    delta = neighbor.view(FP8).float() - original.float()
    gain = gradient.double() * delta
    if not ascent:
        gain = -gain
    gain = gain.flatten()
    order = gain.argsort(descending=True, stable=True)[:budget]
    selected = order[gain[order] > 0]
    out = raw.flatten().clone()
    out[selected] = neighbor.flatten()[selected]
    return out.reshape_as(original).view(FP8)


def _native(pipe):
    layer = layer_for(pipe)
    native = layer.native
    if (
        (layer.rank, layer.physical_rank, layer.physical_in, layer.physical_out) != (32, 32, 4608, 1152)
        or native.wscales.shape != (288, 1152)
        or native.qweight.shape != (1152, 2304)
        or native.wcscales is None
        or not torch.all(native.wcscales == 1)
        or not math.isfinite(native.wtscale)
        or native.wtscale <= 0
    ):
        raise ValueError("Expected PixArt's terminal rank32 FP4 layer with unit channel scales")
    return native


def canonical_scales(pipe):
    """Logical E4M3FN [1152,288], copied to CPU from the installed native module."""
    packed = _native(pipe).wscales.detach().cpu()
    logical = unpack_scales(packed)
    if not torch.equal(pack_scales(logical).view(torch.uint8), packed.view(torch.uint8)):
        raise ValueError("E4M3 weight scales did not round-trip")
    return logical.clone()


@torch.no_grad()
def physical_ff(pipe, capture, logical_scales):
    """Run the captured native GEMM, temporarily substituting only its wscales bytes."""
    native = _native(pipe)
    p = capture["packed"]
    device = native.wscales.device
    candidate = pack_scales(logical_scales).to(device)
    if (
        candidate.shape != native.wscales.shape
        or (p["rank"], p["physical_in"], p["physical_out"]) != (32, 4608, 1152)
        or p["precision"] != native.precision
        or p["act_unsigned"] != native.act_unsigned
        or p["wtscale"] != native.wtscale
        or not torch.equal(native.bias, p["packed_bias"].to(device))
    ):
        raise ValueError("Incompatible native PixArt scale checkpoint")
    args = {}
    for key, name in (("qact", "quantized_x"), ("ascales", "ascales"), ("lora_act", "lora_act")):
        v = p[key].to(device)
        saved = p[key + "_meta"]
        actual = metadata(v)
        if any(actual[k] != saved[k] for k in ("shape", "stride", "dtype")):
            raise ValueError(f"Incompatible native packed buffer {key}")
        args[name] = v
    out = p["output_meta"]
    if out["dtype"] != str(torch.bfloat16) or out["shape"] != [p["unpadded_rows"], 1152]:
        raise ValueError("Unexpected captured FF output")
    args["output"] = torch.empty_strided(out["shape"], out["stride"], dtype=torch.bfloat16, device=device)
    baseline = torch.equal(candidate.view(torch.uint8), native.wscales.view(torch.uint8))
    saved = None if baseline else native.wscales.detach().clone()
    try:
        if saved is not None:
            native.wscales.copy_(candidate)
        result = native.forward_quant(
            *(args[k] for k in p["positional"]), **{k: args[k] for k in p["keywords"]}
        )
        if result.data_ptr() != args["output"].data_ptr():
            raise ValueError("Native GEMM did not return the preallocated output")
        ff = result.reshape(p["logical_ff_shape"])
    finally:
        if saved is not None:
            native.wscales.copy_(saved)
    if baseline:
        pilot.exact_tensor("original native scales", ff, capture["ff"].to(device))
    return ff, baseline


@torch.no_grad()
def scale_gradient(grad_ff, qweight, qact, ascales, wtscale):
    """dL/dS[o,g] for the continuous extension of native 16-weight scales.

    qweight, qact and ascales have native layouts. grad_ff contains only logical
    tokens. The MMA result times alpha is rounded to BF16 before the bias and
    LoRA epilogues. Backward uses identity STE for these BF16 roundings.
    """
    n, half_k = qweight.shape
    k = half_k * 2
    rows = grad_ff.numel() // n
    padded = (rows + 255) // 256 * 256
    if (
        not rows
        or grad_ff.shape[-1] != n
        or qact.shape != (padded, half_k)
        or qact.dtype != torch.uint8
        or ascales.shape != (k // 16, padded)
        or ascales.dtype != FP8
        or not math.isfinite(wtscale)
        or wtscale <= 0
    ):
        raise ValueError("Invalid native scale VJP input")
    device = grad_ff.device
    grad = grad_ff.detach().reshape(rows, n).float()
    # Both activation layouts begin with a 256-row tile in physical memory.
    # Consume four tiles at a time to limit FP32 and gather temporaries.
    acts = qact.reshape(-1, 256, half_k)
    ms = ascales.reshape(-1, 256 * (k // 16))
    dw = torch.zeros(n, k, dtype=torch.float32, device=device)
    with score_precision():
        for start in range(0, len(acts), 4):
            end = min(start + 4, len(acts))
            count = (end - start) * 256
            first = start * 256
            valid = min(rows - first, count)
            codes, scales = unpack_native_activation(
                acts[start:end].reshape(count, half_k).to(device),
                ms[start:end].reshape(k // 16, count).to(device),
            )
            x = codes[:valid].reshape(valid, -1, 16).mul_(scales[:valid].float().unsqueeze(-1))
            dw.addmm_(grad[first : first + valid].T, x.reshape(valid, k))
    codes = unpack_weight(qweight.detach().to(device))
    gradient = (dw * codes).reshape(n, -1, 16).sum(-1).mul_(wtscale)
    if not torch.isfinite(gradient).all():
        raise ValueError("Nonfinite scale gradient")
    return gradient.cpu()


@torch.no_grad()
def _forward(pipe, capture, scales, evaluator):
    ff, baseline = physical_ff(pipe, capture, scales)
    c = move_suffix(capture, ff.device)
    pred, guided, latent = suffix(pipe, c, ff)
    decoded = decode(pipe, latent)
    rgb = decoded_rgb_uint8(decoded)[0]
    if baseline:
        for key, value in (("prediction", pred), ("guided", guided), ("x0", latent), ("decoded", decoded)):
            pilot.exact_tensor("original scales " + key, value, capture[key].to(value.device))
        if not np.array_equal(rgb, decoded_rgb_uint8(capture["decoded"])[0]):
            raise ValueError("Original scales changed captured RGB")
    image = Image.fromarray(rgb)
    with score_precision(), BytesIO() as buffer:
        image.save(buffer, format="PNG", compress_level=0)
        buffer.seek(0)
        feature = torch.from_numpy(evaluator.fid_features([buffer]))
    if feature.shape != (1, 2048) or not torch.isfinite(feature).all():
        raise ValueError("Invalid Clean-FID feature")
    return ff, c, latent, decoded, image, feature, baseline


def replay_scales(pipe, capture, scales, gpu_evaluator):
    """Return the actual native replay's PIL image and 2048-dimensional Clean-FID feature."""
    _, _, _, _, image, features, _ = _forward(pipe, capture, scales, gpu_evaluator)
    return image, features[0].numpy()


def scale_vjp(pipe, capture, scales, gpu_evaluator, cpu_evaluator, cotangent, expected_feature=None):
    """Return (CPU FP32 [1152,288] derivative w.r.t. physical E4M3 values, audit)."""
    ff, c, latent, decoded, _, features, baseline = _forward(pipe, capture, scales, gpu_evaluator)
    audit = {"capture_scales_exact": baseline, "logical_rows": capture["packed"]["unpadded_rows"]}
    if expected_feature is not None:
        audit.update(check_scoring_repeat(features.numpy(), expected_feature))
    weights = torch.as_tensor(cotangent, dtype=torch.float32, device="cpu").reshape_as(features)
    with score_precision():
        grad_pixels, agreement = cpu_features_and_vjp(
            decoded.detach().cpu(), cpu_evaluator, weights, features
        )
    with torch.enable_grad():
        leaf = latent.detach().requires_grad_()
        pixels = decode(pipe, leaf)
        pilot.exact_tensor("scale VJP decoded pixels", pixels, decoded)
        del decoded
        (grad_latent,) = torch.autograd.grad(pixels, leaf, grad_pixels.to(pixels))
        del pixels, leaf, grad_pixels
        terminal = ff.detach().requires_grad_()
        _, _, x0 = suffix(pipe, c, terminal)
        pilot.exact_tensor("scale VJP terminal latent", x0, latent)
        (grad_ff,) = torch.autograd.grad(x0, terminal, grad_latent)
    p = capture["packed"]
    gradient = scale_gradient(grad_ff, _native(pipe).qweight, p["qact"], p["ascales"], p["wtscale"])
    if not gradient.norm() > 0:
        raise ValueError("Degenerate physical weight scale gradient")
    audit.update(
        agreement,
        feature_cotangent_norm=float(weights.norm()),
        latent_cotangent_norm=float(grad_latent.float().norm()),
        physical_scale_gradient_norm=float(gradient.norm()),
        ff_cotangent_norm=float(grad_ff.float().norm()),
    )
    return gradient, audit
