"""CPU audit of the pinned third-party SANA SVDQuant NVFP4 release and its BF16 reference."""

import argparse
from contextlib import ExitStack
import importlib.metadata
import json
import math
from pathlib import Path
import sysconfig

from atomic_metadata import atomic_write_text
from download_sana_public_nvfp4 import FILES, MODELDIR, REPO, REV, ROOT, digest, verify

OUT = ROOT / "results/sana/public_nvfp4_baseline_v1"
LOCAL = ROOT / "artifacts/models/sana/transformer"
LOCAL_MODEL = LOCAL / "diffusion_pytorch_model.bf16.safetensors"
LOCAL_REPO = "Lawrence-cj/Sana_1600M_1024px_BF16_diffusers_ch5632"
LOCAL_REV = "ac84fc8e1cabb9802e3f4763ca4e5c6a287693ab"
PROJECTIONS = {
    "attn.out_proj": (2304, 2304),
    "attn.pag_to_v": (2304, 2304),
    "attn.qkv_proj": (6912, 2304),
    "cross_attn.out_proj": (2304, 2304),
    "cross_attn.q_linear": (2304, 2304),
    "ff.inverted_conv": (11264, 2304),
    "ff.point_conv": (2304, 5632),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_weights(expected_sha256):
    """Check the pinned receipt and current paths/sizes; use --check to rehash model bytes."""
    path = OUT / "weights.json"
    require(digest(path) == expected_sha256, "CPU weight receipt hash mismatch")
    data = json.loads(path.read_text())
    require((data["repo"], data["revision"]) == (REPO, REV), "Wrong external checkpoint")
    for name, (size, sha) in FILES.items():
        require(data["files"][name] == {"bytes": size, "sha256": sha}, name)
        require((MODELDIR / name).stat().st_size == size, name)
    return data


def signature_table():
    result = {
        "cross_attn.kv_linear.weight": ("BF16", [4480, 2240]),
        "cross_attn.kv_linear.bias": ("BF16", [4480]),
        "ff.depth_conv.weight": ("BF16", [11264, 3, 3, 1]),
        "ff.depth_conv.bias": ("BF16", [11264]),
        "scale_shift_table": ("BF16", [6, 2240]),
    }
    for group, (n, k) in PROJECTIONS.items():
        for name, sig in {
            "qweight": ("I8", [n, k // 2]),
            "wscales": ("F8_E4M3", [k // 16, n]),
            "wcscales": ("BF16", [n]),
            "lora_up": ("BF16", [n, 32]),
            "lora_down": ("BF16", [k, 32]),
            "smooth": ("BF16", [k]),
            "bias": ("BF16", [n]),
        }.items():
            result[group + "." + name] = sig
    return result


def compare(a, b):
    """Elementwise errors vs local b; chunking bounds scratch space and preserves precision."""
    require(a.shape == b.shape, f"Cannot compare {a.shape} with {b.shape}")
    r = {"elements": b.numel(), "mismatches": 0, "squared_error": 0., "squared_reference": 0., "max_abs": 0.}
    for x, y in zip(a.reshape(-1).split(1 << 20), b.reshape(-1).split(1 << 20), strict=True):
        y = y.double()
        diff = x.double() - y
        r["mismatches"] += int(diff.count_nonzero())
        r["max_abs"] = max(r["max_abs"], diff.abs().max().item())
        r["squared_error"] += diff.square().sum().item()
        r["squared_reference"] += y.square().sum().item()
    r["relative_l2"] = math.sqrt(r["squared_error"] / r["squared_reference"]) if r["squared_reference"] else None
    return r


def occupancy(x):
    return {"elements": x.numel(), "nonzero": int(x.count_nonzero()), "max_abs": float(x.abs().max())}


def combined_error(rows):
    sq_err = sum(row["squared_error"] for row in rows)
    sq_ref = sum(row["squared_reference"] for row in rows)
    return {"elements": sum(row["elements"] for row in rows),
            "mismatches": sum(row["mismatches"] for row in rows),
            "max_abs": max(row["max_abs"] for row in rows),
            "relative_l2": math.sqrt(sq_err / sq_ref) if sq_ref else None}


def deinterleave(x):
    # CUDA load_act_to_fpsum<true> consumes adjacent [value, gate] half2;
    # diffusers GLUMBConv.forward chunks two contiguous halves.
    return x.unflatten(0, (-1, 2)).transpose(0, 1).reshape_as(x)


def check_block(i, fp, bf):
    import torch
    from flux_dev_packed_weight_audit import PACK, packed_rows, packed_vector
    from pixart_terminal_scale import E2M1

    pre = f"transformer_blocks.{i}."

    def pub(name):
        return fp.get_tensor(pre + name)

    def local(name):
        return bf.get_tensor(pre + name)

    diffs, pad = {}, {}
    hidden = 5632
    loc_rows = torch.cat((torch.arange(5600, hidden), torch.arange(hidden + 5600, hidden * 2)))
    native_rows = torch.arange(2 * 5600, hidden * 2)
    for kind in ("weight", "bias"):
        k, v = pub("cross_attn.kv_linear." + kind).chunk(2)
        for component, x in (("k", k), ("v", v)):
            name = "attn2.to_" + component + "." + kind
            diffs[name] = compare(x, local(name))
        depth = pub("ff.depth_conv." + kind)
        if kind == "weight":
            depth = depth.permute(0, 3, 1, 2)
        ref = local("ff.conv_depth." + kind)
        diffs["ff.conv_depth." + kind] = compare(deinterleave(depth), ref)
        diffs["unmapped_ff.conv_depth." + kind] = compare(depth, ref)
        pad["public.depth_" + kind] = occupancy(depth[native_rows])
        pad["local.depth_" + kind] = occupancy(ref[loc_rows])
        pad["local.inverted_" + kind] = occupancy(local("ff.conv_inverted." + kind)[loc_rows])
    pad["local.point_weight"] = occupancy(local("ff.conv_point.weight")[:, 5600:])
    diffs["scale_shift_table"] = compare(pub("scale_shift_table"), local("scale_shift_table"))
    biases, scale_ranges = {}, {}
    paired_biases = {"attn.out_proj": "attn1.to_out.0", "cross_attn.out_proj": "attn2.to_out.0",
                     "cross_attn.q_linear": "attn2.to_q", "ff.inverted_conv": "ff.conv_inverted"}
    for source in PROJECTIONS:
        native = packed_vector(pub(source + ".bias"))
        biases[source] = occupancy(native)
        scale_ranges[source] = {}
        for name in ("wscales", "smooth", "wcscales"):
            scale = pub(source + "." + name)
            if name == "wscales":
                raw = scale.view(torch.uint8)
                require(int(raw.max()) <= 126, source + " invalid or signed microscale")
                lo, hi = (v.view(torch.float8_e4m3fn).float().item() for v in (raw.min(), raw.max()))
            else:
                require(bool(scale.isfinite().all()), source + " nonfinite " + name)
                lo, hi = float(scale.min()), float(scale.max())
            scale_ranges[source][name] = [lo, hi]
        if source in paired_biases:
            name = paired_biases[source] + ".bias"
            ref = local(name)
            actual = deinterleave(native) if source == "ff.inverted_conv" else native
            diffs[name] = compare(actual[:ref.numel()], ref)
            if source == "ff.inverted_conv":
                pad["public.inverted_bias"] = occupancy(native[native_rows])

    def lowrank(name, down):
        raw = pub(name)
        logical = PACK.unpack_lowrank_weight(raw, down=down)
        require(torch.equal(PACK.pack_lowrank_weight(logical, down=down), raw), "rank-32 pack mismatch")
        return logical

    up = "ff.inverted_conv"
    down = "ff.point_conv"
    pad["public.inverted_lora_up"] = occupancy(lowrank(up + ".lora_up", False)[native_rows])
    pad["public.point_lora_down"] = occupancy(lowrank(down + ".lora_down", True)[:, 5600:])
    values = torch.tensor(E2M1)
    up_codes, up_micro = packed_rows(pub(up + ".qweight"), pub(up + ".wscales"), native_rows)
    up_vals = values[up_codes.long()]
    up_effective = (up_vals.reshape(len(native_rows), -1, 16) * up_micro.float()[..., None]
                    * packed_vector(pub(up + ".wcscales"))[native_rows, None, None])
    pad["public.inverted_e2m1"] = occupancy(up_vals)
    pad["public.inverted_scaled_e2m1"] = occupancy(up_effective)
    # Read the last two K tiles per output tile. They preserve the physical order
    # expected by packed_rows while avoiding unpacking irrelevant input channels.
    q, micro = pub(down + ".qweight"), pub(down + ".wscales")
    n, k = q.shape[0], q.shape[1] * 2
    tail_q = q.view(n // 128, k // 64, -1)[:, -2:].contiguous().view(n, 64)
    tail_s = micro.view(torch.uint8).view(n // 128, k // 64, -1)[:, -2:].contiguous().view(8, n)
    codes, scales = packed_rows(tail_q, tail_s.view(torch.float8_e4m3fn), torch.arange(n))
    vals = values[codes[:, -32:].long()]
    effective = (vals.reshape(n, 2, 16) * scales[:, -2:].float()[..., None]
                 * packed_vector(pub(down + ".wcscales"))[:, None, None])
    pad["public.point_e2m1"] = occupancy(vals)
    pad["public.point_scaled_e2m1"] = occupancy(effective)
    return {"layer": i, "difference_vs_local_bf16": diffs, "ff_padding": pad, "packed_biases": biases,
            "scale_min_max": scale_ranges}


def pinned_sources():
    site = Path(sysconfig.get_path("purelib"))
    nunchaku = ROOT / "vendor/nunchaku/src"
    paths = [
        site / "nunchaku/models/transformers/transformer_sana.py", site / "nunchaku/models/transformers/utils.py",
        site / "nunchaku/utils.py", *site.glob("nunchaku/_C*.so"),
        site / "diffusers/models/transformers/sana_transformer.py", site / "diffusers/models/attention_processor.py",
        site / "diffusers/pipelines/sana/pipeline_sana.py",
        nunchaku / "Module.h", nunchaku / "Linear.cpp", nunchaku / "SanaModel.cpp", nunchaku / "kernels/dwconv.cu",
        *(nunchaku / "kernels/zgemm" / item for item in ("gemm_base.cuh", "gemm_w4a4.cuh",
          "gemm_w4a4_launch_impl.cuh", "gemm_w4a4_launch_bf16_fp4.cu")),
        ROOT / "vendor/deepcompressor/deepcompressor/backend/nunchaku/utils.py",
        Path(__file__).resolve(), ROOT / "scripts/fid_research/download_sana_public_nvfp4.py",
        ROOT / "scripts/fid_research/flux_dev_packed_weight_audit.py", ROOT / "scripts/fid_research/pixart_terminal_scale.py",
    ]
    require(len(list(site.glob("nunchaku/_C*.so"))) == 1, "Missing unique Nunchaku binary")
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def audit():
    import torch
    from nunchaku.models.transformers.transformer_sana import NunchakuSanaTransformer2DModel
    from safetensors import safe_open
    from diffusers import SanaTransformer2DModel

    torch.set_num_threads(2)
    for name in FILES:
        verify(MODELDIR / name)
    outer, outer_path, block_path = NunchakuSanaTransformer2DModel._build_model_legacy(
        MODELDIR, local_files_only=True, torch_dtype=torch.bfloat16)
    require(Path(outer_path) == MODELDIR / "unquantized_layers.safetensors"
            and Path(block_path) == MODELDIR / "transformer_blocks.safetensors", "Legacy filename mapping")
    with torch.device("meta"):
        reference = SanaTransformer2DModel.from_config(SanaTransformer2DModel.load_config(str(LOCAL))).to(torch.bfloat16)
    local_meta = reference.state_dict()
    outer_meta = {k: v for k, v in outer.state_dict().items() if not k.startswith("transformer_blocks.")}
    require(all(x.is_meta and x.dtype == torch.bfloat16 for x in outer_meta.values()), "Wrong legacy outer dtype")
    sig = signature_table()
    with ExitStack() as scope:
        def opent(path):
            return scope.enter_context(safe_open(path, framework="pt", device="cpu"))
        block, shell, local = opent(block_path), opent(outer_path), opent(LOCAL_MODEL)
        require(set(local.keys()) == set(local_meta), "BF16 diffusers state keys disagree")
        for name, param in local_meta.items():
            sl = local.get_slice(name)
            require(list(param.shape) == sl.get_shape() and sl.get_dtype() == "BF16", name)
        require(set(block.keys()) == {f"transformer_blocks.{i}.{s}" for i in range(20) for s in sig},
                "Unexpected packed block fields")
        for i in range(20):
            for suffix, (dtype, shape) in sig.items():
                key = f"transformer_blocks.{i}.{suffix}"
                sl = block.get_slice(key)
                require((sl.get_dtype(), sl.get_shape()) == (dtype, shape), key)
        require(set(shell.keys()) == set(outer_meta) == {k for k in local.keys() if not k.startswith("transformer_blocks.")}
                and len(outer_meta) == 16, "Legacy shell keys")
        nonblock = {}
        for name, param in sorted(outer_meta.items()):
            x, y = shell.get_tensor(name), local.get_tensor(name)
            require(x.shape == param.shape and x.dtype == torch.float32, name)
            nonblock[name] = {"released_f32": compare(x, y), "loaded_bf16": compare(x.to(param.dtype), y)}
        blocks = [check_block(i, block, local) for i in range(20)]

    release_config = json.loads((MODELDIR / "config.json").read_text())
    local_config = json.loads((LOCAL / "config.json").read_text())
    diff = {k: [release_config.get(k), local_config.get(k)] for k in release_config.keys() | local_config.keys()
            if release_config.get(k) != local_config.get(k)}
    summary = {name: combined_error([r[name] for r in nonblock.values()]) for name in ("released_f32", "loaded_bf16")}
    summary["aligned_block_tensors"] = combined_error([r for b in blocks for k, r in b["difference_vs_local_bf16"].items()
                                                       if not k.startswith("unmapped_")])
    return {
        "schema": 1, "repo": REPO, "revision": REV,
        "files": {name: {"bytes": size, "sha256": sha} for name, (size, sha) in FILES.items()},
        "local_reference": {"repo": LOCAL_REPO, "revision": LOCAL_REV,
                            "weights_sha256": digest(LOCAL_MODEL), "config_sha256": digest(LOCAL / "config.json")},
        "runtime_versions": {p: importlib.metadata.version(p) for p in ("diffusers", "nunchaku", "torch", "safetensors")},
        "source_sha256": pinned_sources(),
        "scope": {"blocks": 20, "packed_groups": 140, "pag_disabled_active_groups": 120,
                  "pag_only_groups": 20, "block_tensor_signatures_checked": 1080,
                  "rank": 32, "microscale_group_size": 16, "per_block_signatures": sig,
                  "cross_attention_kv": "BF16", "outer_stored": "F32", "outer_loaded": "BF16",
                  "cpu_only": True, "release_attribution": "third-party public SVDQuant-format checkpoint"},
        "comparison": {"config_difference_public_local": diff, "effective_ff_width": {"public_native": 5632, "local": 5632},
                       "ff_mapping": "native adjacent (value, gate) pairs; local contiguous halves; tail [5600,5632)",
                       "self_attention_out_bias": "native self-attention has bias=false; released out_proj.bias exists",
                       "summary": summary, "nonblock": nonblock, "blocks": blocks},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Recompute the audit and compare to its frozen bytes")
    args = parser.parse_args()
    data = audit()
    payload = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path = OUT / "weights.json"
    if args.check:
        require(path.read_text() == payload, "Stored audit does not reproduce")
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, payload)
    verify_weights(digest(path))
    print(f"{digest(path)}  {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
