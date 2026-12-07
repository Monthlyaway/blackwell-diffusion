"""Audit real FLUX groups on CPU, then compare installed fused CUDA operators.

CPU schema check (does not initialize CUDA):
  PYTHONPATH=src .venv/bin/python scripts/validate_flux_fused.py schema
CPU captured-group check:
  ... validate_flux_fused.py structure --groups DIR --source DIR [--states DIR]
GPU check, only after the GPU owner has scheduled it:
  PYTHONPATH=src:vendor/deepcompressor .venv/bin/python \
    scripts/validate_flux_fused.py numeric --groups DIR --states DIR

Numeric mode installs all 304 groups into the actual Nunchaku V2 model, checks
representative groups (or --all-groups) on held-out real BF16 activations, and
compares fused QKV/norm/rotary and fused GELU paths with explicit operations.
This is deployment validation, not an image-quality or speed benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from blackwell_quant.artifacts import load_state
from blackwell_quant.flux_fused import flux_group_specs, install_flux_groups


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "artifacts/models/flux_native/svdq-fp4_r32-flux.1-schnell.safetensors"


def legacy_prefix(name):
    """Inverse of installed V2 convert_flux_state_dict for W4A4 groups only."""
    if name.startswith("single_"):
        return name.replace(".attn.to_qkv", ".qkv_proj").replace(".attn.to_out", ".out_proj")
    for modern, legacy in (
        (".attn.to_qkv", ".qkv_proj"), (".attn.add_qkv_proj", ".qkv_proj_context"),
        (".attn.to_out.0", ".out_proj"), (".attn.to_add_out", ".out_proj_context"),
        (".ff.net.0.proj", ".mlp_fc1"), (".ff.net.2", ".mlp_fc2"),
        (".ff_context.net.0.proj", ".mlp_context_fc1"), (".ff_context.net.2", ".mlp_context_fc2"),
    ):
        if name.endswith(modern):
            return name[:-len(modern)] + legacy
    raise ValueError(name)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def identical(actual, expected, name):
    check((actual is None) == (expected is None), name + ": None mismatch")
    if actual is not None:
        check(actual.dtype == expected.dtype and torch.equal(actual, expected), name + ": tensor mismatch")


def schema(args):
    """Compare both real checkpoint headers; no weight data or CUDA needed."""
    from nunchaku.models.transformers.transformer_flux_v2 import convert_flux_state_dict
    folder = ROOT / "artifacts/models/flux/transformer"
    index = json.loads((folder / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    source_shapes = {}
    for file in sorted(set(index.values())):
        with safe_open(folder / file, framework="pt", device="cpu") as handle:
            source_shapes.update({key: handle.get_slice(key).get_shape() for key in handle.keys()})
    with safe_open(args.checkpoint, framework="pt", device="cpu") as handle:
        native_shapes = {key: handle.get_slice(key).get_shape() for key in handle.keys()}
        native_meta = handle.metadata()
    converted = convert_flux_state_dict(native_shapes)
    groups = {}
    for deployed, names, columns in flux_group_specs():
        shapes = [source_shapes[name + ".weight"] for name in names]
        check(len({s[1] for s in shapes}) == 1, deployed + ": inputs differ")
        out_features, in_features = sum(s[0] for s in shapes), shapes[0][1]
        if columns:
            in_features = columns[1] - columns[0]
        prefix = legacy_prefix(deployed)
        expected = {"qweight": [out_features, in_features // 2],
                    "wscales": [in_features // 16, out_features],
                    "smooth": [in_features], "smooth_orig": [in_features], "bias": [out_features]}
        for suffix, shape in expected.items():
            check(native_shapes.get(prefix + "." + suffix) == shape, f"{deployed}/{suffix}: {shape}")
        check(converted.get(deployed + ".qweight") == expected["qweight"],
              deployed + ": installed V2 name conversion differs from exporter")
        rank = native_shapes[prefix + ".lora_down"][1]
        check(native_shapes[prefix + ".lora_down"] == [in_features, rank], deployed + ": down")
        check(native_shapes[prefix + ".lora_up"] == [out_features, rank], deployed + ": up")
        # This pinned official checkpoint uses BF16 per-output-channel scales;
        # the V2 loader defaults the absent global GEMM alpha to 1.0.
        outer = native_shapes.get(prefix + ".wtscale")
        channel = native_shapes.get(prefix + ".wcscales")
        check(outer in (None, [], [1]) and channel in (None, [out_features]),
              deployed + ": unsupported outer/channel scale shape")
        check(outer is not None or channel is not None, deployed + ": no outer/channel scale")
        groups[deployed] = {"shape": [out_features, in_features], "official_packed_rank": rank,
                            "lowrank_elements_per_rank": in_features + out_features,
                            "official_outer_scale": "scalar" if outer is not None else "default_1",
                            "official_channel_scale": channel is not None}
    covered = {legacy_prefix(name) + ".qweight" for name in groups}
    all_w4a4 = {key.replace(".lora_down", ".wscales") for key in native_shapes if key.endswith(".lora_down")}
    check({key.replace(".qweight", ".wscales") for key in covered} == all_w4a4,
          "Group specification does not cover exactly every official W4A4 matrix")
    original = {name for _, names, _ in flux_group_specs() for name in names}
    fused_budget = sum(row["lowrank_elements_per_rank"] for row in groups.values())
    original_budget = sum(sum(source_shapes[name + ".weight"]) for name in original)
    check(not torch.cuda.is_initialized(), "CPU audit initialized CUDA")
    return {"status": "passed", "groups": groups, "count": len(groups), "original_linear_count": len(original),
            "native_metadata": native_meta,
            "lowrank_elements_per_rank": {"fused": fused_budget, "generic": original_budget},
            "cuda_initialized": False}


def nontargets(args):
    """Compare preserved real BF16 tensors, excluding deliberate AWQ policy."""
    from nunchaku.models.transformers.transformer_flux_v2 import convert_flux_state_dict
    folder = ROOT / "artifacts/models/flux/transformer"
    index = json.loads((folder / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    excluded = {name + "." + suffix for name, _, _ in flux_group_specs() for suffix in ("weight", "bias")}
    report = {"matched": [], "mismatched": [],
              "policy": "Every preserved common BF16 weight/bias, excluding replaced W4A4 biases and fixed W4A16 adaptive norms."}
    with ExitStack() as stack:
        sources = {file: stack.enter_context(safe_open(folder / file, framework="pt", device="cpu"))
                   for file in sorted(set(index.values()))}
        quant = stack.enter_context(safe_open(args.checkpoint, framework="pt", device="cpu"))
        mapping = convert_flux_state_dict({key: key for key in quant.keys()})
        for name, native_key in mapping.items():
            if name not in index or name in excluded or not name.endswith((".weight", ".bias")):
                continue
            if name.startswith(("transformer_blocks.", "single_transformer_blocks.")) and any(
                    part in name for part in (".norm1.linear.", ".norm1_context.linear.", ".norm.linear.")):
                continue
            actual = quant.get_tensor(native_key)
            expected = sources[index[name]].get_tensor(name)
            equal = actual.dtype == expected.dtype and torch.equal(actual, expected)
            row = {"name": name, "shape": list(actual.shape), "dtype": str(actual.dtype)}
            if not equal:
                row["max_abs"] = float((actual.float() - expected.float()).abs().max())
            report["matched" if equal else "mismatched"].append(row)
    report["count"] = len(report["matched"]) + len(report["mismatched"])
    report["status"] = "passed" if not report["mismatched"] else "mismatched"
    report["cuda_initialized"] = torch.cuda.is_initialized()
    check(not report["cuda_initialized"], "CPU audit initialized CUDA")
    return report


def structure(args):
    """Read real captures and independently reconstruct every matrix group."""
    check(args.groups is not None and args.source is not None, "structure requires --groups and --source")
    report = []
    for name, names, columns in flux_group_specs():
        group = torch.load(args.groups / (name + ".pt"), map_location="cpu", weights_only=True)
        inputs = [torch.load(args.source / (n + ".pt"), map_location="cpu", weights_only=True) for n in names]
        weight = torch.cat([r["weight"] for r in inputs])
        biases = [r.get("bias") for r in inputs]
        bias = None if all(b is None for b in biases) else torch.cat([
            torch.zeros(r["weight"].shape[0], dtype=r["weight"].dtype) if b is None else b
            for r, b in zip(inputs, biases, strict=True)])
        if columns:
            weight = weight[:, columns[0]:columns[1]]
            if columns[0] == 0 and bias is not None:
                bias = torch.zeros_like(bias)
        identical(group["weight"], weight, name + "/weight")
        identical(group.get("bias"), bias, name + "/bias")
        for key in ("x", "profiles", "spatial_x", "x_holdout", "spatial_x_holdout"):
            expected = inputs[0].get(key)
            for record in inputs[1:]:
                identical(record.get(key), expected, name + "/shared_" + key)
            if columns and expected is not None:
                expected = expected[..., columns[0]:columns[1]]
            identical(group.get(key), expected, name + "/" + key)
        info = group["fused_group"]
        check(info["deployed_module"] == name and info["source_layers"] == names and
              info["input_columns"] == columns, name + ": provenance")
        row = {"name": name, "weight_shape": list(weight.shape), "samples": len(group["x"])}
        if args.states:
            state = load_state(args.states / (name + ".pt"))
            check(state["residual"].shape == weight.shape, name + ": residual shape")
            rank = state["down"].shape[0]
            check(state["down"].shape == (rank, weight.shape[1]) and
                  state["up"].shape == (weight.shape[0], rank), name + ": low-rank shape")
            check(state["config"].get("activation_outer", "unit") == "unit" and
                  state.get("permutation") is None and not state["config"].get("spatial", False),
                  name + ": online transform unsupported by fused export")
            row["rank"] = rank
            row["physical_rank"] = max(16, (rank + 15) // 16 * 16)
        report.append(row)
        print("STRUCTURE", name, flush=True)
    check(not torch.cuda.is_initialized(), "CPU audit initialized CUDA")
    return {"status": "passed", "count": len(report), "groups": report, "cuda_initialized": False}


def difference(value, reference):
    delta = value.float() - reference.float()
    return {"relative_mse": float(delta.square().mean() / reference.float().square().mean().clamp_min(1e-20)),
            "rmse": float(delta.square().mean().sqrt()), "max_abs": float(delta.abs().max())}


def real_input(folder, name, rows):
    record = torch.load(folder / (name + ".pt"), map_location="cpu", weights_only=True)
    x = record["x"]
    # Spread across all captured prompts and steps, rather than taking a prefix.
    index = torch.linspace(0, len(x) - 1, min(rows, len(x))).long()
    return x[index].unsqueeze(0).to(device="cuda", dtype=torch.bfloat16), record


def convention_reference(x, state, bias):
    from blackwell_quant.quantizer import nvfp4
    dtype = x.dtype
    smooth = state["smooth"].to(device=x.device, dtype=dtype)
    down = state["down"].to(device=x.device, dtype=dtype)
    up = state["up"].to(device=x.device, dtype=dtype)
    residual = state["residual"].to(device=x.device, dtype=torch.float32)
    q = nvfp4(x / smooth, outer="unit", round_scale_first=False).float()
    output = F.linear(q, residual)
    if len(down):
        # Converter divides BF16 factors in FP64 and casts back to BF16.
        raw_down = (down.double() / smooth.double()).to(dtype).float()
        lowrank = F.linear(x.float(), raw_down).to(dtype).float()
        output += F.linear(lowrank, up.float())
    if bias is not None:
        output += bias.to(device=x.device, dtype=dtype).float()
    return output


@torch.inference_mode()
def numeric(args):
    from nunchaku import NunchakuFluxTransformer2DModelV2
    from nunchaku.models.embeddings import pack_rotemb
    from nunchaku.ops.fused import fused_gelu_mlp, fused_qkv_norm_rottary

    check(args.groups is not None and args.states is not None, "numeric requires --groups and --states")
    sample_groups = args.holdout or args.groups
    torch.backends.cuda.matmul.allow_tf32 = False
    transformer = NunchakuFluxTransformer2DModelV2.from_pretrained(
        args.checkpoint, device="cuda", torch_dtype=torch.bfloat16).eval()
    metadata = install_flux_groups(transformer, args.states, args.groups)
    names = [name for name, _, _ in flux_group_specs()]
    if not args.all_groups:
        prefixes = tuple(f"transformer_blocks.{i}." for i in (0, 9, 18)) + tuple(
            f"single_transformer_blocks.{i}." for i in (0, 18, 37))
        names = [name for name in names if name.startswith(prefixes)]
    report, fusion_report = [], []
    for name in names:
        x, source = real_input(sample_groups, name, args.rows)
        state = load_state(args.states / (name + ".pt"))
        core = transformer.get_submodule(name)
        value = core(x)
        reference = convention_reference(x, state, source.get("bias"))
        error = difference(value, reference)
        check(torch.isfinite(value).all() and error["relative_mse"] < args.tolerance,
              f"{name}: native/reference failed: {error}")
        saved = core.state_dict()
        expected_scale = float(state["global_scale"])
        check(float(saved["wtscale"]) == expected_scale and float(core.wtscale) == expected_scale,
              name + ": scale serialization mismatch")
        core.wtscale = -1.0
        core.load_state_dict(saved, strict=True)
        check(float(core.wtscale) == expected_scale, name + ": scale reload mismatch")
        zero = core(torch.zeros_like(x[:, :1]))
        expected_bias = torch.zeros_like(zero) if source.get("bias") is None else source["bias"].to(zero).expand_as(zero)
        identical(zero, expected_bias, name + "/zero_input_bias")
        row = {"name": name, "rows": x.shape[1], "native_vs_reference": error,
               "rank": metadata[name]["rank"], "physical_rank": metadata[name]["physical_rank"],
               "outer_scale_roundtrip": True, "zero_input_bias": True}
        if name.endswith((".to_qkv", ".add_qkv_proj")):
            row["qkv_slice_errors"] = [difference(v, r) for v, r in zip(value.chunk(3, -1), reference.chunk(3, -1))]
            attn = transformer.get_submodule(name.rsplit(".", 1)[0])
            nq, nk = ((attn.norm_added_q, attn.norm_added_k) if name.endswith(".add_qkv_proj") else
                      (attn.norm_q, attn.norm_k))
            # Identity RoPE still exercises the actual fused RMSNorm/RoPE epilogue.
            # The kernel only activates this epilogue when rotary_emb is supplied.
            padded_rows = (x.shape[1] + 255) // 256 * 256
            rotation = torch.zeros(1, padded_rows, 64, 1, 2, dtype=torch.float32, device=x.device)
            rotation[..., 1] = 1
            fused = fused_qkv_norm_rottary(x, core, nq, nk, pack_rotemb(rotation))
            q, k, v = value.chunk(3, -1)
            explicit = torch.cat([nq(q.reshape(1, x.shape[1], -1, 128)).reshape_as(q),
                                  nk(k.reshape(1, x.shape[1], -1, 128)).reshape_as(k), v], -1)
            norm_error = difference(fused, explicit)
            check(norm_error["relative_mse"] < args.fusion_tolerance, f"{name}: fused QKV {norm_error}")
            row["fused_norm_identity_rotary_vs_explicit"] = norm_error
        report.append(row)
        print("NUMERIC", json.dumps(row), flush=True)
        del x, source, state, value, reference, saved

    for name in names:
        if name.endswith(".net.0.proj"):
            second = name.replace(".net.0.proj", ".net.2")
        elif name.endswith(".mlp_fc1"):
            second = name.replace(".mlp_fc1", ".mlp_fc2")
        else:
            continue
        x, _ = real_input(sample_groups, name, args.rows)
        first, last = transformer.get_submodule(name), transformer.get_submodule(second)
        fused = fused_gelu_mlp(x, first, last)
        explicit = last(F.gelu(first(x), approximate="tanh"))
        error = difference(fused, explicit)
        check(torch.isfinite(fused).all() and error["relative_mse"] < args.fusion_tolerance,
              f"{name}: fused MLP mismatch: {error}")
        fusion_report.append({"first": name, "second": second, "fused_vs_explicit": error})
        print("FUSED_MLP", json.dumps(fusion_report[-1]), flush=True)
    return {"status": "passed", "gpu": torch.cuda.get_device_name(), "nunchaku": importlib.metadata.version("nunchaku"),
            "installed_groups": len(metadata), "checked_groups": len(report), "numeric": report,
            "fused_mlp": fusion_report, "samples_source": str(sample_groups),
            "independent_holdout": args.holdout is not None,
            "note": "Real captured activations; identical candidate weights across checks. No task-quality or speed claim."}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("schema", "nontargets", "structure", "numeric"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--states", type=Path)
    parser.add_argument("--holdout", type=Path, help="Prepared groups from independent held-out prompts")
    parser.add_argument("--all-groups", action="store_true", help="Numeric check every group, instead of early/middle/late blocks")
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--fusion-tolerance", type=float, default=3e-3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    check(args.rows > 0, "rows must be positive")
    # Bound CPU memory and avoid oversubscribing the root's calibration workers.
    torch.set_num_threads(4)
    report = globals()[args.mode](args)
    report["command_config"] = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    report["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    output = args.output or ROOT / f"results/flux_fused_{args.mode}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["status"].upper(), args.mode, output, flush=True)
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
