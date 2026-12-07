"""CPU numerical and native-layout checks for terminal PixArt FP4 scale updates."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker

from blackwell_quant.native import pack_native_activation
from pixart_terminal_scale import (
    E2M1,
    FP8,
    canonical_scales,
    metadata,
    pack_scales,
    physical_ff,
    scale_gradient,
    step_scales,
    unpack_scales,
    unpack_weight,
)


def check_layout_and_gradient():
    gen = torch.Generator().manual_seed(285139)
    n, k, rows = 256, 384, 1031
    packer = NunchakuWeightPacker(4)
    logical = torch.randint(0, 127, (n, k // 16), generator=gen, dtype=torch.uint8).view(FP8)
    packed = packer.pack_scale(logical.bfloat16(), group_size=16)
    assert torch.equal(pack_scales(logical).view(torch.uint8), packed.view(torch.uint8))
    assert torch.equal(unpack_scales(packed).view(torch.uint8), logical.view(torch.uint8))
    codes = torch.randint(0, 16, (n, k), dtype=torch.int32, generator=gen)
    weight = packer.pack_weight(codes.clone())
    lut = torch.tensor(E2M1)
    assert torch.equal(unpack_weight(weight).view(torch.int32), lut[codes.long()].view(torch.int32))
    padded = (rows + 255) // 256 * 256
    inputs = lut[torch.randint(0, 16, (padded, k), generator=gen)]
    magnitudes = torch.rand(padded, k // 16, generator=gen).to(FP8)
    inputs[rows:] = 6.0  # nonzero padded rows must not enter the derivative
    x, sx = pack_native_activation(inputs, magnitudes)
    dy = torch.randn(1, rows, n, generator=gen).bfloat16()
    alpha = 0.00427
    grad = scale_gradient(dy, weight, x, sx, alpha)
    values = logical.double().requires_grad_()
    dense = (values.unsqueeze(-1) * lut[codes.long()].double().reshape(n, -1, 16)).reshape(n, k)
    features = (
        inputs[:rows].double().reshape(rows, -1, 16) * magnitudes[:rows].double()[:, :, None]
    ).reshape(rows, k)
    y = ((features @ dense.T) * alpha).bfloat16()
    (ref,) = torch.autograd.grad(y, values, grad_outputs=dy[0])
    torch.testing.assert_close(grad.double(), ref, rtol=5e-5, atol=2e-5)
    return {
        "max_gradient_abs_error_vs_fp64": float((grad - ref).abs().max()),
        "rows": rows,
        "padded_rows": padded,
    }


def test_discrete_step():
    raw = torch.tensor([[0, 1, 126, 56, 56, 56, 56, 55, 57, 126]], dtype=torch.uint8)
    matrix = raw.view(FP8)
    g = torch.tensor([[50.0, 9.0, -9.0, 1.0, -1.0, 0.0, 1.0, -2.0, 1.0, 0.1]])
    for ascent in (False, True):
        weight = g if ascent else -g
        for n in (0, 1, 4, len(g[0])):
            result = step_scales(matrix, g, n / len(g[0]), ascent=ascent)
            actual = result.view(torch.uint8)
            diffs = actual.short() - raw.short()
            assert (diffs.abs() <= 1).all() and (diffs != 0).sum() <= n
            allowed = raw.ne(0)
            down = torch.where(allowed, (raw.short() - 1).clamp_min(1), raw).byte().view(FP8).float()
            up = torch.where(allowed, (raw.short() + 1).clamp_max(126), raw).byte().view(FP8).float()
            gains = (
                torch.max(weight * (up - matrix.float()), weight * (down - matrix.float()))
                .clamp_min(0)
                .flatten()
            )
            optimal = gains.sort(descending=True).values[:n].sum()
            torch.testing.assert_close((weight * (result.float() - matrix.float())).sum(), optimal)


def test_swap_restoration():
    logical = torch.ones(1152, 288).to(FP8)
    original = pack_scales(logical)
    native = SimpleNamespace(
        qweight=torch.zeros(1152, 2304, dtype=torch.int8),
        wscales=original.clone(),
        bias=torch.zeros(1152, dtype=torch.bfloat16),
        wcscales=torch.ones(1152),
        wtscale=0.27,
        precision="nvfp4",
        act_unsigned=False,
    )
    layer = SimpleNamespace(
        native=native,
        outer="unit",
        rank=32,
        physical_rank=32,
        spatial=False,
        physical_in=4608,
        physical_out=1152,
        out_features=1152,
    )
    pipe = SimpleNamespace(
        transformer=SimpleNamespace(
            transformer_blocks=[SimpleNamespace(ff=SimpleNamespace(net=[None, None, layer]))]
        )
    )
    qact = torch.zeros(256, 2304, dtype=torch.uint8)
    ascales = torch.zeros(288, 256, dtype=FP8)
    lora = torch.zeros(256, 32)
    base = torch.zeros(2, 1152, dtype=torch.bfloat16)
    p = dict(
        rank=32,
        physical_in=4608,
        physical_out=1152,
        precision="nvfp4",
        wtscale=0.27,
        act_unsigned=False,
        packed_bias=native.bias,
        unpadded_rows=2,
        qact=qact,
        ascales=ascales,
        lora_act=lora,
        output_meta=metadata(base),
        logical_ff_shape=[2, 1, 1152],
        positional=["quantized_x", "ascales", "lora_act"],
        keywords=["output"],
    )
    for key in ("qact", "ascales", "lora_act"):
        p[key + "_meta"] = metadata(p[key])
    capture = {"packed": p, "ff": base.reshape(2, 1, 1152)}

    def kernel(quantized_x, ascales, lora_act, output):
        out = unpack_scales(native.wscales).float()[:, 0] - 1
        return output.copy_(out.expand_as(output))

    native.forward_quant = kernel
    assert torch.equal(canonical_scales(pipe).view(torch.uint8), logical.view(torch.uint8))
    ff, same = physical_ff(pipe, capture, logical)
    assert same and torch.equal(ff, capture["ff"])
    other = logical.clone()
    other.view(torch.uint8)[1, 0] += 1
    ff, same = physical_ff(pipe, capture, other)
    assert not same and (ff[..., 1] == 0.125).all()
    assert torch.equal(native.wscales.view(torch.uint8), original.view(torch.uint8))

    def fail(*args, **kwargs):
        raise RuntimeError("forced failure")

    native.forward_quant = fail
    try:
        physical_ff(pipe, capture, other)
    except RuntimeError as error:
        assert str(error) == "forced failure"
    else:
        raise AssertionError("Expected simulated failure")
    assert torch.equal(native.wscales.view(torch.uint8), original.view(torch.uint8))


def test_layout_and_gradient():
    check_layout_and_gradient()


def audit_real_capture(path):
    """Compare a real native FF capture with its independently decoded CPU path."""
    from safetensors import safe_open
    from blackwell_quant.artifacts import load_state
    from blackwell_quant.native import unpack_native_activation
    from blackwell_quant.research.deterministic_down import analytic_offsets, unpack_hidden
    from blackwell_quant.runtime import ROOT
    from deepcompressor.backend.nunchaku.convert import convert_to_nunchaku_w4x4y16_linear_state_dict

    name = "transformer_blocks.27.ff.net.2"
    state = load_state(ROOT / "artifacts/calibration/pixart/svd_iter_r32" / (name + ".pt"))
    with safe_open(
        ROOT / "artifacts/models/pixart/transformer/diffusion_pytorch_model.safetensors", framework="pt"
    ) as weights:
        bias = weights.get_tensor(name + ".bias").bfloat16()
    up = state["up"].bfloat16()
    packed = convert_to_nunchaku_w4x4y16_linear_state_dict(
        state["residual"].bfloat16(),
        scale=state["global_scale"],
        subscale=state["scales"].reshape(1152, 1, 288, 1),
        smooth=state["smooth"].bfloat16(),
        bias=bias,
        lora=(state["down"].bfloat16(), up),
        float_point=True,
    )
    scales = unpack_scales(packed["wscales"]).float()
    assert torch.equal(scales, state["scales"])
    codes = unpack_weight(packed["qweight"])
    weight = (codes.reshape(1152, 288, 16) * scales[:, :, None]).reshape(1152, 4608)
    c = torch.load(path, weights_only=True, map_location="cpu")
    p = c["packed"]
    assert state["global_scale"].item() == p["wtscale"]
    x, sx = unpack_native_activation(p["qact"][:256], p["ascales"].flatten()[: 256 * 288].reshape(288, 256))
    inputs = (x.reshape(256, 288, 16) * sx.float()[:, :, None]).reshape(256, 4608)
    hidden = unpack_hidden(p["lora_act"], analytic_offsets())[:256].bfloat16().float()
    base = ((inputs @ weight.T) * p["wtscale"]).bfloat16()
    # The CUDA kernel rounds alpha * MMA to BF16, adds bias, then adds LoRA.
    result = ((base + bias).float() + hidden @ up.float().T).bfloat16()
    captured = c["ff"].reshape(-1, 1152)[:256].float()
    difference = result.float() - captured
    rms = difference.square().mean().sqrt()
    relative = rms / captured.square().mean().sqrt()
    assert relative < 1.0e-3
    return {
        "id": c["id"],
        "scale_count": scales.numel(),
        "scale_min": float(scales.min()),
        "scale_max": float(scales.max()),
        "zero_scales": int((scales == 0).sum()),
        "alpha": p["wtscale"],
        "observations": captured.numel(),
        "cpu_and_native_exact": int((difference == 0).sum()),
        "max_abs": float(difference.abs().max()),
        "cpu_reconstruction_rms": float(rms),
        "cpu_reconstruction_relative_rms": float(relative),
        "residual_max_abs": float((state["residual"] - weight * p["wtscale"]).abs().max()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture", type=Path, help="also audit a saved 1024px terminal capture against the real weights"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = check_layout_and_gradient()
    test_discrete_step()
    test_swap_restoration()
    print(result)
    if args.capture:
        print(audit_real_capture(args.capture))
