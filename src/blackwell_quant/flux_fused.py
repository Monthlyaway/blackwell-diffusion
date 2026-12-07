"""Calibrate/export the exact matrix groups consumed by fused Nunchaku FLUX.

The official checkpoint supplies fixed W4A16 adaptive-norm projections and all
non-target weights. Every W4A4 matrix is replaced by the requested candidate.
This policy is shared by custom candidates and is recorded explicitly.
"""
from __future__ import annotations
import copy
import json
from pathlib import Path
import torch
from .artifacts import load_state


_INPUT_KEYS = ("x", "profiles", "spatial_x", "x_holdout", "spatial_x_holdout")


def _validate_record(record, name):
    weight = record["weight"]
    if weight.ndim != 2 or min(weight.shape) < 1:
        raise ValueError(f"{name}: expected nonempty [out,in] weight")
    if record.get("x") is None:
        raise ValueError(f"{name}: missing calibration inputs")
    for key in _INPUT_KEYS:
        value = record.get(key)
        if value is not None and (value.ndim < 2 or value.shape[-1] != weight.shape[1]):
            raise ValueError(f"{name}/{key}: input channels do not match weight")
    if record.get("bias") is not None and record["bias"].shape != (weight.shape[0],):
        raise ValueError(f"{name}: bias does not match output channels")


def _save_weight_scale(module, state_dict, prefix, local_metadata):
    # The fused operators require the bare SVDQ core, which stores GEMM alpha
    # as a Python float. Use the official checkpoint key rather than losing
    # alpha when NativeQuantLinear's wrapper/buffer is discarded.
    state_dict[prefix + "wtscale"] = torch.tensor(module.wtscale, dtype=torch.float32)


def _load_weight_scale(module, state_dict, prefix, local_metadata, strict,
                       missing_keys, unexpected_keys, error_msgs):
    key = prefix + "wtscale"
    value = state_dict.pop(key, None)
    if value is None:
        missing_keys.append(key)
    else:
        value = torch.as_tensor(value, dtype=torch.float32)
        if value.numel() != 1 or not torch.isfinite(value).all() or not (value > 0).all():
            error_msgs.append(f"{key}: expected one positive finite scale")
        else:
            module.wtscale = float(value.item())


def flux_group_specs():
    """(deployed V2 module name, source Linear names, optional input slice)."""
    specs = []
    for i in range(19):
        block = f"transformer_blocks.{i}"
        specs.append((block+".attn.to_qkv", [block+f".attn.to_{letter}" for letter in "qkv"], None))
        specs.append((block+".attn.add_qkv_proj", [block+f".attn.add_{letter}_proj" for letter in "qkv"], None))
        for suffix in ("attn.to_out.0", "attn.to_add_out", "ff.net.0.proj", "ff.net.2", "ff_context.net.0.proj", "ff_context.net.2"):
            specs.append((block+"."+suffix, [block+"."+suffix], None))
    for i in range(38):
        block = f"single_transformer_blocks.{i}"
        specs.append((block+".attn.to_qkv", [block+f".attn.to_{letter}" for letter in "qkv"], None))
        specs.append((block+".mlp_fc1", [block+".proj_mlp"], None))
        # Upstream ConcatLinear assigns the original bias to the last slice.
        specs.append((block+".attn.to_out", [block+".proj_out"], (0,3072)))
        specs.append((block+".mlp_fc2", [block+".proj_out"], (3072,15360)))
    return specs


def prepare_flux_groups(source, destination):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Source captures and prepared groups need separate directories")
    specs = flux_group_specs()
    missing = sorted({name for _, names, _ in specs for name in names
                      if not (source / (name + ".pt")).is_file()})
    if missing:
        raise FileNotFoundError(f"Missing source captures: {missing}")
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {}
    source_shapes = {}
    for deployed, names, columns in specs:
        records = [torch.load(source/(name+".pt"), map_location="cpu", weights_only=True) for name in names]
        for name, record in zip(names, records, strict=True):
            _validate_record(record, name)
            source_shapes[name] = list(record["weight"].shape)
        state = copy.copy(records[0])
        if len(records)>1:
            # Fused QKV must actually share calibration inputs, not merely shapes.
            for record in records[1:]:
                for key in _INPUT_KEYS:
                    left, right = state.get(key), record.get(key)
                    if ((left is None) != (right is None) or
                        (left is not None and (left.dtype != right.dtype or not torch.equal(left, right)))):
                        raise ValueError(f"Fused QKV input mismatch at {deployed}/{key}")
            state["weight"] = torch.cat([record["weight"] for record in records])
            biases = [record.get("bias") for record in records]
            state["bias"] = None if all(value is None for value in biases) else torch.cat([
                value if value is not None else torch.zeros(record["weight"].shape[0], dtype=record["weight"].dtype)
                for value,record in zip(biases,records,strict=True)])
        if columns is not None:
            start, stop = columns
            if state["weight"].shape != (3072,15360):
                raise ValueError("Unexpected FLUX single-block output projection shape")
            state["weight"] = state["weight"][:,start:stop].contiguous()
            for key in _INPUT_KEYS:
                if state.get(key) is not None:
                    state[key] = state[key][...,start:stop].contiguous()
            if start == 0 and state.get("bias") is not None:
                state["bias"] = torch.zeros_like(state["bias"])
        if "token_info" in state:
            state["token_info"] = copy.deepcopy(state["token_info"])
            state["token_info"]["source_weight_shapes"] = [source_shapes[name] for name in names]
            state["token_info"]["original_weight_shape"] = list(state["weight"].shape)
            if "shapes" in state["token_info"]:
                state["token_info"]["shapes"] = [list(shape[:-1]) + [state["weight"].shape[1]]
                                                 for shape in state["token_info"]["shapes"]]
        state["fused_group"] = {"deployed_module":deployed,"source_layers":names,"input_columns":columns,
                                "lowrank_rank_is_per_fused_group":True,
                                "lowrank_elements_per_rank":sum(state["weight"].shape),
                                "bias_policy":"zero" if columns and columns[0] == 0 else "source"}
        temporary = destination/(deployed+".pt.tmp")
        torch.save(state,temporary)
        temporary.replace(destination/(deployed+".pt"))
        manifest[deployed] = dict(state["fused_group"], weight_shape=list(state["weight"].shape))
        print("GROUP",deployed,list(state["weight"].shape),flush=True)
        del records,state
    summary = {"source":str(source.resolve()), "layers":manifest,
               "lowrank_budget": {
                   "group_elements_per_rank":sum(row["lowrank_elements_per_rank"] for row in manifest.values()),
                   "original_linear_elements_per_rank":sum(sum(shape) for shape in source_shapes.values()),
                   "rank_convention":"one down/up pair per fused group; QKV shares down; split proj_out has two pairs",
                   "native_rank_padding":"physical rank = max(16, ceil(logical rank / 16) * 16)",
               }}
    temporary = destination/"manifest.json.tmp"
    temporary.write_text(json.dumps(summary,indent=2))
    temporary.replace(destination/"manifest.json")
    return manifest


@torch.no_grad()
def install_flux_groups(transformer, states, activation_groups):
    """Replace all fused W4A4 groups, preserving the official non-W4A4 policy.

    Only transformations with unchanged online operators are accepted. I4/I5/I6
    use the separate generic native wrapper until their fused paths are added.
    """
    from nunchaku.models.linear import SVDQW4A4Linear
    from .native import build_native
    states, activation_groups = Path(states), Path(activation_groups)
    specs = flux_group_specs()
    actual = {name: module for name,module in transformer.named_modules() if isinstance(module,SVDQW4A4Linear)}
    expected = {name for name,_,_ in specs}
    if set(actual) != expected:
        raise ValueError(f"Native architecture mismatch: missing={expected-set(actual)}, extra={set(actual)-expected}")
    for directory in (states, activation_groups):
        missing = sorted(name for name in expected if not (directory/(name+".pt")).is_file())
        if missing:
            raise FileNotFoundError(f"Missing fused artifacts in {directory}: {missing}")
    metadata = {}
    for name,names,columns in specs:
        state = load_state(states/(name+".pt"))
        config = state["config"]
        if config.get("activation_outer","unit") != "unit" or state.get("permutation") is not None or config.get("spatial",False):
            raise ValueError(f"{name}: requested online transform requires generic native backend")
        if config.get("activation_round_scale_first", False):
            raise ValueError(f"{name}: activation rounding convention differs from native NVFP4")
        source = torch.load(activation_groups/(name+".pt"),map_location="cpu",weights_only=True)
        group = source.get("fused_group", {})
        if (group.get("deployed_module") != name or group.get("source_layers") != names or
            group.get("input_columns") != columns):
            raise ValueError(f"{name}: source is not the matching prepared fused group")
        original = actual[name]
        shape = (original.out_features, original.in_features)
        if tuple(source["weight"].shape) != shape or tuple(state["residual"].shape) != shape:
            raise ValueError(f"{name}: source/artifact shape does not match native module {shape}")
        if state.get("layer", name) != name:
            raise ValueError(f"{name}: calibrated artifact belongs to {state['layer']}")
        rank = state["down"].shape[0]
        if state["down"].shape != (rank, shape[1]) or state["up"].shape != (shape[0], rank):
            raise ValueError(f"{name}: invalid low-rank factor shapes")
        if config.get("effective_rank", rank) != rank:
            raise ValueError(f"{name}: effective rank differs from saved factors")
        device, dtype = original.proj_down.device, original.proj_down.dtype
        if device.type == "meta":
            raise ValueError(f"{name}: materialize the official transformer before installing groups")
        bias = source.get("bias")
        params = {key: state[key].to(device) for key in ("residual","down","up","smooth","scales","global_scale")}
        params["residual"] = params["residual"].to(dtype)
        wrapper = build_native(**params,bias=None if bias is None else bias.to(device))
        core = wrapper.native
        core.register_state_dict_post_hook(_save_weight_scale)
        core.register_load_state_dict_pre_hook(_load_weight_scale)
        # Native converter supplies explicit zero bias where source has none.
        parent_name,_,leaf = name.rpartition(".")
        setattr(transformer.get_submodule(parent_name),leaf,core)
        metadata[name] = dict(wrapper.metadata, execution_system="nunchaku_fused_flux",
                              unchanged_components="official W4A16 adaptive norms and non-W4A4 weights",
                              lowrank_logical_elements=state["down"].numel()+state["up"].numel(),
                              lowrank_packed_elements=core.proj_down.numel()+core.proj_up.numel(),
                              lowrank_packed_bytes=sum(t.numel()*t.element_size() for t in (core.proj_down,core.proj_up)),
                              weight_global_scale=float(core.wtscale),
                              scale_state_dict_key=name+".wtscale",
                              source_calibration=str((states/(name+".pt")).resolve()))
        del state,source,params,wrapper,original
        del actual[name]
    torch.cuda.empty_cache()
    return metadata
