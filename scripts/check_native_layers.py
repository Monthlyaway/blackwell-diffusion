#!/usr/bin/env python3
"""Meaningful numerical checks of custom native NVFP4 layers on Blackwell.

Run: PYTHONPATH=src:vendor/deepcompressor .venv/bin/python scripts/check_native_layers.py
No speedup is inferred from these accuracy checks.
"""
import argparse
import json
from pathlib import Path
import statistics
import time
import torch

from blackwell_quant.native import (build_native, activation_outer_scale, pack_native_activation,
                                    unpack_native_activation)
from blackwell_quant.quantizer import NVFP4Tensor, nvfp4, spatial_balanced_nvfp4
from blackwell_quant.calibration import search_block_scales
from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker


def difference(y, reference):
    delta = y.float() - reference.float()
    return {"relative_mse": float(delta.square().mean() / reference.float().square().mean().clamp_min(1e-20)),
            "max_abs": float(delta.abs().max()), "rmse": float(delta.square().mean().sqrt())}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/native_layers.json"))
    parser.add_argument("--packing-probe", action="store_true", help="Compare candidate activation packer to native bytes")
    parser.add_argument("--spatial-check", action="store_true", help="Validate I6 CUDA output, profiler and latency overhead")
    args = parser.parse_args()
    torch.manual_seed(20261205)
    torch.backends.cuda.matmul.allow_tf32 = False
    dtype, device = torch.bfloat16, "cuda"
    cases = []
    configurations = [
        ("baseline", 256, 256, 0, "unit", 1, False, False),
        ("lowrank_bias", 256, 384, 32, "unit", 1, False, False),
        ("smooth_rank8_padding", 257, 193, 8, "unit", 1, True, False),
        ("permutation", 256, 256, 16, "unit", 1, True, True),
        ("token_outer", 256, 256, 16, "token", 1, True, False),
        ("group_outer", 257, 193, 8, "group", 7, True, True),
        ("tensor_outer", 256, 256, 32, "tensor", 1, True, False),
        ("selected_i3_scales", 256, 256, 16, "unit", 1, True, False),
    ]
    for name, k, n, rank, outer, group, smoothing, permuting in configurations:
        x = torch.randn(2, 73, k, device=device, dtype=dtype)
        if outer != "unit":
            x = (x.float() * torch.logspace(-3, 1, 73, device=device)[None, :, None]).to(dtype)
            x[:, 0] = 0
        smooth = torch.exp(torch.linspace(-1, 1, k, device=device)).to(dtype) if smoothing else torch.ones(k, device=device, dtype=dtype)
        permutation = torch.randperm(k, device=device) if permuting else None
        weight = torch.randn(n, k, device=device, dtype=dtype) * 0.03
        down = torch.randn(rank, k, device=device, dtype=dtype) * 0.07
        up = torch.randn(n, rank, device=device, dtype=dtype) * 0.09
        bias = torch.randn(n, device=device, dtype=dtype) * 0.2
        xp = x if permutation is None else x[..., permutation]
        # Parameters deliberately start in original coordinates; permute them
        # before quantization, matching the public pre-permuted convention.
        if permutation is not None:
            weight, down, smooth = weight[:, permutation], down[:, permutation], smooth[permutation]
        if name == "selected_i3_scales":
            selected = search_block_scales(weight.float(), method="weight_mse")
            wq, scales, gs = selected.weight, selected.scales, selected.global_scale
        else:
            rep = nvfp4(weight, return_metadata=True)
            wq, scales, gs = rep.values, rep.block_scale, rep.outer_scale
        scale_args = {} if name == "baseline" else {"scales": scales, "global_scale": gs}
        module = build_native(weight if name == "baseline" else wq, down, up, smooth=smooth, bias=bias,
                              permutation=permutation, outer=outer, token_group=group, **scale_args)
        y = module(x)
        z = xp / smooth
        if outer == "unit":
            z_native = z
            g = 1.0
            # The fused down projection sees raw X, with down/s cast to BF16.
            low = xp.float() @ (down.float() / smooth.float()).to(dtype).float().T
        else:
            g = activation_outer_scale(z, outer, group)
            z_native = (z.float() / g).to(dtype)
            low = z_native.float() @ down.float().T
        aq = nvfp4(z_native, outer="unit", round_scale_first=False)
        # Nunchaku converts FP32 low-rank accumulators back to layer dtype
        # before the up projection, then accumulates into the output epilogue.
        ref = aq.float() @ wq.float().T + low.to(dtype).float() @ up.float().T
        ref = ref * g + bias.float()
        error = difference(y, ref)
        ideal = nvfp4(z, outer=outer, token_group=group, round_scale_first=False).float() @ wq.float().T
        ideal += (z.float() @ down.float().T) @ up.float().T + bias.float()
        assert torch.isfinite(y).all(), name
        assert error["relative_mse"] < 1e-3, (name, error)
        assert module.native.wtscale == float(gs), "FP32 selected outer scale changed"
        # The packed scale bytes must exactly retain the selected scales.
        raw_scales = scales.float().reshape(n, -1)
        pad_scales = torch.nn.functional.pad(raw_scales, (0, module.physical_in//16-raw_scales.shape[1], 0, module.physical_out-n), value=1)
        packed_scales = NunchakuWeightPacker(4).pack_scale(pad_scales.to(dtype), group_size=16)
        assert torch.equal(module.native.wscales.view(torch.uint8), packed_scales.view(torch.uint8)), name
        if outer != "unit":
            assert torch.equal(y[:, 0], bias.expand_as(y[:, 0])), "bias was scaled by token outer scale"
        if rank == 8:
            assert module.physical_rank == 16
        # 2D and non-contiguous input support must agree with batched execution.
        batch_reference = module(x[:1])[0] if outer == "tensor" else y[0]
        assert torch.equal(module(x[0]), batch_reference), name
        row = {"case": name, "native_vs_convention_reference": error,
               "native_vs_ideal_reference": difference(y, ideal), "metadata": module.metadata}
        cases.append(row)
        print(json.dumps({"case": name, **error}), flush=True)

    report = {"status": "passed", "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
              "relative_mse_tolerance": 1e-3, "cases": cases,
              "note": "Native numerical checks only; these runs are not latency benchmarks"}
    if args.packing_probe:
        report["packing_probe"] = packing_probe()
        report["activation_midpoint_probe"] = activation_midpoint_probe()
    if args.spatial_check:
        report["spatial"] = spatial_checks(args.output.parent)
        report["note"] = "Numeric checks plus separately scoped native spatial-layer latency overhead; no full-model speed claim"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {args.output}")


def packing_probe():
    """Check a proposed activation layout; this does not enable native I6."""
    from deepcompressor.backend.utils import fp_quantize
    from nunchaku.ops.quantize import svdq_quantize_w4a4_act_fuse_lora_cuda
    packer = NunchakuWeightPacker(4, warp_n=256)
    m, k, r = 512, 256, 16
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -.5, -1., -1.5, -2., -3., -4., -6.], device="cuda", dtype=torch.bfloat16)
    x = lut[torch.randint(len(lut), (m, k), device="cuda")]
    x[:, ::16] = 6
    raw_scales = torch.pow(2., torch.randint(-4, 4, (m, k//16), device="cuda")).to(x.dtype)
    x = (x.reshape(m, k//16, 16) * raw_scales[..., None]).reshape(m, k)
    # Zero low-rank factors remove unrelated packing from this activation test.
    q, scales, _ = svdq_quantize_w4a4_act_fuse_lora_cuda(
        x, lora_down=torch.zeros(k, r, device="cuda", dtype=x.dtype),
        smooth=torch.ones(k, device="cuda", dtype=x.dtype), fp4=True,
    )
    codes = fp_quantize((x.reshape(m, k//16, 16) / raw_scales[..., None]).reshape(m, k).float()).int()
    candidate = packer.pack_weight(codes).view(torch.uint8)
    swap = candidate.view(torch.int32).reshape(m//256, k//64, 16, 32, 2, 2).transpose(-1, -2).contiguous().view(torch.uint8).reshape_as(q)
    packed_scales = NunchakuWeightPacker(4, warp_n=32).pack_scale(raw_scales, 16)
    packed_scales = packed_scales.reshape(m//256, 8, k//64, 32, 4).permute(0, 2, 1, 3, 4).contiguous().reshape_as(scales)
    assert torch.equal(swap, q), "proposed FP4 activation packer does not match native CUDA bytes"
    assert torch.equal(packed_scales.view(torch.uint8), scales.view(torch.uint8)), "activation microscale packing differs"
    result = {"weight_packer_byte_match_fraction": float((candidate == q).float().mean()),
              "swapped_register_packer_byte_match_fraction": float((swap == q).float().mean()),
              "microscale_packer_byte_match_fraction": float((packed_scales.view(torch.uint8) == scales.view(torch.uint8)).float().mean()),
              "activation_scale_shape": list(scales.shape), "probe_only": True,
              "note": "Exact on representable-code/dyadic-scale input; full I6 verification is in the optional spatial checks"}
    print(json.dumps({"packing_probe": result}), flush=True)
    return result


def activation_midpoint_probe():
    """Locate remaining native-vs-reference activation code disagreements."""
    from nunchaku.ops.quantize import svdq_quantize_w4a4_act_fuse_lora_cuda
    m, k, rank = 512, 256, 16
    torch.manual_seed(77)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    q, _, _ = svdq_quantize_w4a4_act_fuse_lora_cuda(
        x, lora_down=torch.zeros(k, rank, device="cuda", dtype=x.dtype),
        smooth=torch.ones(k, device="cuda", dtype=x.dtype), fp4=True,
    )
    # Invert the verified register transpose and official weight packing map.
    words = q.view(torch.int32).reshape(m//256, k//64, 16, 32, 2, 2).transpose(-1, -2).contiguous()
    words = words.reshape(m//256, k//64, 1, 16, 8, 4, 2, 2, 1, 1)
    codes = (words >> torch.arange(0, 32, 4, device="cuda", dtype=torch.int32)) & 15
    codes = codes.permute(0, 3, 6, 4, 8, 1, 2, 7, 5, 9).reshape(m, k)
    lut = x.new_tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])
    native_values = lut[codes.long()]
    rep = nvfp4(x, outer="unit", return_metadata=True, round_scale_first=False)
    mask = native_values != rep.codes.reshape(m, k)
    blocks = x.float().reshape(m, k//16, 16)
    normalized = (blocks / (blocks.abs().amax(-1, keepdim=True) / 6)).reshape(m, k)
    mismatch_values = torch.unique(normalized[mask].abs())
    boundaries = x.new_tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.]).float()
    distances = (mismatch_values[:, None] - boundaries[None, :]).abs().amin(-1)
    assert (distances < 1e-6).all(), "native code mismatch away from rounding midpoints"
    return {"mismatched_codes": int(mask.sum()), "total_codes": m*k,
            "normalized_absolute_values": mismatch_values.tolist(),
            "all_within_1e_6_of_e2m1_midpoints": True,
            "explanation": "Native approximate reciprocal/multiply and FP32 divide may resolve exact midpoints differently"}


def spatial_checks(output_dir):
    """Use explicit FP32 spatial reference, real FP4 kernel trace, and matched latency scopes."""
    torch.manual_seed(20261206)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for outer, group in [("unit", 1), ("token", 1), ("group", 7)]:
        b, t, k, n, rank = 2, 64, 257, 193, 8
        x = torch.randn(b, t, k, device="cuda", dtype=torch.bfloat16)
        smooth = torch.exp(torch.linspace(-1, 1, k, device="cuda")).bfloat16()
        perm = torch.randperm(k, device="cuda")
        down = torch.randn(rank, k, device="cuda", dtype=x.dtype) * .04
        up = torch.randn(n, rank, device="cuda", dtype=x.dtype) * .08
        bias = torch.randn(n, device="cuda", dtype=x.dtype) * .1
        weight = torch.randn(n, k, device="cuda", dtype=x.dtype) * .03
        smooth, down, weight = smooth[perm], down[:, perm], weight[:, perm]
        rep = nvfp4(weight, return_metadata=True)
        module = build_native(rep.values, down, up, smooth=smooth, bias=bias, scales=rep.block_scale,
                              global_scale=rep.outer_scale, permutation=perm, outer=outer, token_group=group,
                              spatial=True, spatial_strength=4., image_tokens=True)
        xp = x[..., perm]
        z = xp / smooth
        g = 1.0 if outer == "unit" else activation_outer_scale(z, outer, group)
        native_input = xp if outer == "unit" else (z.float()/g).to(x.dtype)
        target = z if outer == "unit" else native_input
        native_input = torch.nn.functional.pad(native_input, (0, module.physical_in-k))
        target = torch.nn.functional.pad(target, (0, module.physical_in-k))
        original_q, original_s, original_lora = module.native.quantize(native_input.reshape(-1, module.physical_in))
        codes, raw_scales = unpack_native_activation(original_q, original_s)
        codes = codes[:b*t].reshape(b, t, module.physical_in//16, 16)
        raw_scales = raw_scales[:b*t].reshape(b, t, module.physical_in//16, 1)
        initial_values = (codes*raw_scales.float()).reshape_as(target).to(x.dtype)
        initial = NVFP4Tensor(initial_values, codes, raw_scales, x.new_ones((), dtype=torch.float32))
        selected = spatial_balanced_nvfp4(target, outer="unit", strength=4., round_scale_first=False,
                                          return_metadata=True, initial_metadata=initial)
        zero_strength = spatial_balanced_nvfp4(target, outer="unit", strength=0., round_scale_first=False,
                                               return_metadata=True, initial_metadata=initial)
        assert torch.equal(zero_strength.codes, initial.codes), "strength-zero changes native baseline codes"
        custom, custom_s = pack_native_activation(selected.codes.reshape(-1, module.physical_in),
                                                   selected.block_scale.reshape(-1, module.physical_in//16))
        captured = {}
        real_forward_quant = module.native.forward_quant

        def spy(packed, scales, lora, output=None):
            captured.update(packed=packed.clone(), scales=scales.clone(), lora=lora.clone())
            return real_forward_quant(packed, scales, lora, output)

        module.native.forward_quant = spy
        y = module(x)
        module.native.forward_quant = real_forward_quant
        assert module.last_execution == "native_nvfp4_spatial"
        assert torch.equal(captured["packed"], custom), "custom I6 codes did not reach native forward_quant"
        assert torch.equal(captured["scales"].view(torch.uint8), custom_s.view(torch.uint8))
        assert torch.allclose(captured["lora"], original_lora, atol=1e-5, rtol=1e-5), "lowrank branch changed"
        changed = int((selected.codes != initial.codes).sum())
        assert changed > 0, "spatial test did not alter activation codes"
        def spatial_objective(meta):
            dequant = (meta.codes*meta.block_scale.float()).reshape_as(target)
            err = dequant - target.float()
            h = int(t**.5)
            tiles = err.reshape(b, h//2, 2, h//2, 2, module.physical_in)
            tiles = tiles.permute(0, 1, 3, 2, 4, 5).reshape(-1, 4, module.physical_in)
            mse, mean_error = float(tiles.square().mean()), float(tiles.mean(1).square().mean())
            return {"mse": mse, "tile_mean_squared_error": mean_error, "objective": mse+4*mean_error}
        before_objective, after_objective = spatial_objective(initial), spatial_objective(selected)
        assert after_objective["objective"] <= before_objective["objective"]+1e-6
        aq = (selected.codes*selected.block_scale.float()).reshape_as(target)[..., :k]
        low = (xp.float() @ (down.float()/smooth.float()).bfloat16().float().T if outer == "unit"
               else native_input[..., :k].float() @ down.float().T)
        reference = aq.float() @ rep.values.float().T + low.to(x.dtype).float() @ up.float().T
        reference = reference*g + bias.float()
        error = difference(y, reference)
        assert error["relative_mse"] < 1e-3, (outer, error)
        module.spatial = False
        baseline = module(x)
        module.spatial = True
        assert not torch.equal(baseline, y), "I6 output equals baseline despite changed codes"
        # Text/mixed/non-image data, even square length, must retain baseline.
        module.image_tokens = False
        assert torch.equal(module(x), baseline)
        module.image_tokens = True
        for fallback_x in [x[:, :63], x[:, :49], x[0]]:
            module.spatial = True
            result = module(fallback_x)
            assert module.last_execution == "native_nvfp4_baseline"
            module.spatial = False
            assert torch.equal(result, module(fallback_x))
        module.spatial = True
        records.append({"outer": outer, "changed_activation_codes": changed, "relative_output_difference_from_baseline": difference(y, baseline),
                        "native_vs_spatial_reference": error, "lowrank_unchanged": True,
                        "custom_packed_codes_observed_at_gemm_input": True, "non_image_fallbacks_exact": True,
                        "activation_objective_before": before_objective, "activation_objective_after": after_objective})
        print(json.dumps({"spatial_case": outer, "changed_codes": changed, **error}), flush=True)

    # Profile the last module separately from timed measurements.
    from torch.profiler import ProfilerActivity, profile
    trace_path = output_dir / "native_spatial_trace.json"
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        module(x)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))
    events = json.loads(trace_path.read_text())["traceEvents"]
    kernels = sorted({e.get("name", "") for e in events if e.get("cat") == "kernel"})
    fp4 = [name for name in kernels if "gemm_w4a4_fp4" in name]
    dense_ops = sorted({e.get("name") for e in events if e.get("name") in ("aten::mm", "aten::addmm", "aten::bmm")})
    assert fp4, "real native FP4 GEMM kernel absent from spatial trace"
    assert not dense_ops, "unexpected torch dense matmul in spatial native forward"
    timing = spatial_latency()
    return {"status": "passed", "cases": records, "profiler_trace": str(trace_path),
            "native_fp4_kernels": fp4, "aten_dense_matmul_ops": dense_ops,
            "latency": timing, "native_i6_verified": True,
            "scope": "FP4 GEMM is native; coordinate rounding/unpack/pack currently use PyTorch CUDA transforms"}


def spatial_latency():
    """Report full layer overhead, including all transform/packing work."""
    k, n, rank = 3072, 3072, 32
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)*.01
    down = torch.randn(rank, k, device="cuda", dtype=weight.dtype)*.01
    up = torch.randn(n, rank, device="cuda", dtype=weight.dtype)*.01
    module = build_native(weight, down, up, spatial=True, image_tokens=True)
    results = []
    for tokens in (256, 1024):
        x = torch.randn(1, tokens, k, device="cuda", dtype=weight.dtype)
        measurements = {}
        for enabled in (False, True):
            module.spatial = enabled
            for _ in range(2):
                module(x)
            torch.cuda.synchronize()
            wall, cuda = [], []
            for _ in range(8):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                began = time.perf_counter()
                start.record()
                module(x)
                end.record()
                torch.cuda.synchronize()
                wall.append((time.perf_counter()-began)*1000)
                cuda.append(start.elapsed_time(end))
            measurements["spatial" if enabled else "baseline"] = {
                "wall_ms": wall, "wall_median_ms": statistics.median(wall),
                "cuda_event_ms": cuda, "cuda_event_median_ms": statistics.median(cuda)}
        ratio = measurements["spatial"]["wall_median_ms"] / measurements["baseline"]["wall_median_ms"]
        results.append({"shape": [1, tokens, k, n], "rank": rank, "measurements": measurements,
                        "spatial_over_baseline_wall_ratio": ratio})
        print(json.dumps({"latency_shape": [1, tokens, k, n], "spatial_over_baseline_wall_ratio": ratio}), flush=True)
    return {"warmup": 2, "repeats": 8, "scope": "whole native linear forward including I6 transforms, launch overhead and synchronization",
            "cases": results, "interpretation": "prototype overhead only; not an end-to-end model acceleration claim"}


if __name__ == "__main__":
    main()
