#!/usr/bin/env python3
"""Calibrate saved real-model Linear layers without loading a diffusion pipeline.

Run with PYTHONPATH=src. --self-test uses CPU synthetic data only. Production
inputs are per-layer .pt files containing x[tokens,in], weight[out,in], and
optional profiles[steps,in], x_holdout, spatial_x[batch,H*H,in],
spatial_x_holdout, bias. A separate --heldout-activations directory is preferred
for independent prompts/seeds. Random-token holdouts are explicitly identified
as such; they are not independent-image quality measurements.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from blackwell_quant.calibration import (
    gptq_nvfp4,
    iterative_svdquant,
    ridge_residual_compensation,
    search_block_scales,
    weighted_lowrank,
)
from blackwell_quant.quantizer import channel_permutation, nvfp4, round_e2m1, spatial_balanced_nvfp4
from blackwell_quant.artifacts import compact_state


DEFAULT_METHODS = (
    "naive_unsmoothed", "naive", "naive_gptq", "svd_iter_r32", "svd_iter_r32+gptq",
    "svd_iter_r16", "svd_iter_r8",
    "i1_activation", "i1_error", "i1_combined", "i2_ridge",
    "i3_four_over_six", "i3_weight_mse", "i3_output_mse",
    "i4_tensor", "i4_token", "i4_group4", "i4_group", "i4_group64", "i5_magnitude", "i5_temporal",
    "i5_correlation", "i6_spatial",
)


def method_config(name: str, defaults: dict | None = None) -> dict:
    """Components separated by '+' compose; r8/r16/r32 override branch rank."""
    config = {
        "method": name, "rank": 32, "lowrank_mode": "weight",
        "maxiter": 100, "early_stop": True, "compensate": False,
        "covariance_mode": "auto", "max_full_dim": 2048,
        "covariance_block_size": 256, "svd_oversample": 8, "svd_niter": 4,
        "lowrank_ridge": 1e-4, "combined_alpha": 0.5,
        "ridge_compensation": False, "ridge": 1e-3, "ridge_blend": 1.0,
        "ridge_mode": "auto", "ridge_sweeps": 2,
        "scale_search": "max", "scale_passes": 1,
        "gptq": False, "gptq_damp": 0.01, "gptq_block_size": 128,
        "gptq_act_order": True, "gptq_max_full_dim": 16384, "gptq_input": "reference",
        "activation_outer": "unit", "activation_round_scale_first": False,
        "weight_outer": "tensor", "weight_round_scale_first": True,
        "token_group": 1, "permutation_mode": None,
        "spatial_rounding": False, "spatial_tile": 2, "spatial_strength": 4.0,
        "smoothing": True, "smoothing_search": "full39", "smoothing_alpha": 0.5,
        "smoothing_beta": None, "smoothing_floor": 1e-4,
        "smoothing_ceiling": 1e4, "seed": 0,
    }
    if defaults:
        config.update(defaults)
    for component in name.lower().split("+"):
        if component == "naive":
            config["rank"] = 0
        elif component in {"naive_unsmoothed", "naive_gptq"}:
            config.update(rank=0, smoothing=False, gptq=component == "naive_gptq")
        elif component == "gptq":
            config["gptq"] = True
        elif component in {"svd_iter", "svd"}:
            pass
        elif re.fullmatch(r"(?:svd_iter_)?r\d+", component):
            config["rank"] = int(component.rsplit("r", 1)[1])
        elif component in {"i1_activation", "i1_error", "i1_combined"}:
            config["lowrank_mode"] = component.removeprefix("i1_")
        elif component == "i2_ridge":
            config["ridge_compensation"] = True
        elif component.startswith("i3_") and component[3:] in {"four_over_six", "weight_mse", "output_mse"}:
            config["scale_search"] = component[3:]
        elif component == "i4_token":
            config.update(activation_outer="token", token_group=1)
        elif component == "i4_tensor":
            config.update(activation_outer="tensor", activation_outer_image_only=True, activation_tensor_batch_size=1)
        elif component in {"i4_group", "i4_group1", "i4_group4", "i4_group16", "i4_group64"}:
            group = 16 if component == "i4_group" else int(component.removeprefix("i4_group"))
            config.update(activation_outer="group", token_group=group, activation_outer_image_only=True)
        elif component in {"full39", "compact7", "fixed"}:
            config["smoothing_search"] = component
        elif component.startswith("i5_") and component[3:] in {"magnitude", "temporal", "correlation"}:
            config["permutation_mode"] = component[3:]
        elif component == "i6_spatial":
            config["spatial_rounding"] = True
        else:
            raise ValueError(f"Unknown method component {component!r}; use --config-json for custom configurations")
    return config


def _load(path: Path) -> dict:
    value = torch.load(path, map_location="cpu", weights_only=True)
    return value if isinstance(value, dict) else {"weight": value}


def _spatial(value: torch.Tensor | None) -> bool:
    return value is not None and value.ndim == 3 and math.isqrt(value.shape[1]) ** 2 == value.shape[1]


@dataclass
class CalibrationData:
    train_source: torch.Tensor
    train_indices: torch.Tensor
    test_source: torch.Tensor
    test_indices: torch.Tensor
    spatial: bool
    split: dict

    def training(self) -> torch.Tensor:
        return self.train_source.reshape(-1, self.train_source.shape[-1])[self.train_indices]


def _sample(indices: torch.Tensor, maximum: int, generator: torch.Generator) -> torch.Tensor:
    if indices.numel() > maximum:
        indices = indices[torch.randperm(indices.numel(), generator=generator)[:maximum]]
    return indices.sort().values


def prepare_data(record: dict, heldout: dict | None, max_tokens: int, heldout_tokens: int,
                 seed: int, spatial_tile: int = 2) -> CalibrationData:
    """Use the same frozen split for EVERY method, including spatial transforms.

    If a genuine full spatial observation is available, all methods see its
    same sampled tokens. For a single frame without independent holdout,
    split entire tiles so spatial error feedback never crosses the split.
    Report this limited within-frame evidence explicitly. No random sequence
    is reshaped into a fabricated image grid.
    """
    generator = torch.Generator().manual_seed(seed)
    spatial = _spatial(record.get("spatial_x"))
    source = record["spatial_x"] if spatial else record["x"]
    if source.ndim not in {2, 3} or source.numel() == 0:
        raise ValueError("Calibration activations must be nonempty [tokens,in] or genuine spatial [batch,H*H,in]")
    count = source.numel() // source.shape[-1]
    external = None
    if heldout is not None:
        external = heldout.get("spatial_x") if spatial else heldout.get("x")
        if spatial and not _spatial(external):
            raise ValueError("Independent spatial holdout needs genuine spatial_x, not random x tokens")
    if external is None:
        external = record.get("spatial_x_holdout" if spatial else "x_holdout")
    if external is not None:
        if spatial and not _spatial(external):
            raise ValueError("spatial_x_holdout must have [batch,H*H,in] shape")
        if external.shape[-1] != source.shape[-1]:
            raise ValueError("Calibration and heldout channels differ")
        train = _sample(torch.arange(count), max_tokens, generator)
        test = _sample(torch.arange(external.numel() // external.shape[-1]), heldout_tokens, generator)
        test_source = external
        split_type = "separate_activation_records"
    elif spatial:
        batch, tokens, _ = source.shape
        side = math.isqrt(tokens)
        if side % spatial_tile:
            # Disjoint whole frames preserve geometry even for non-tileable grids.
            if batch < 2:
                raise ValueError("Spatial grid not tileable and no separate heldout frame is available")
            order = torch.randperm(batch, generator=generator)
            ntest = max(1, batch // 4)
            train = (order[ntest:, None] * tokens + torch.arange(tokens)).flatten()
            test = (order[:ntest, None] * tokens + torch.arange(tokens)).flatten()
            split_type = "disjoint_frames_within_record"
        else:
            idx = torch.arange(count).reshape(batch, side // spatial_tile, spatial_tile,
                                              side // spatial_tile, spatial_tile)
            groups = idx.permute(0, 1, 3, 2, 4).reshape(-1, spatial_tile * spatial_tile)
            if len(groups) < 2:
                raise ValueError("Need at least two spatial tiles or an external holdout")
            order = torch.randperm(len(groups), generator=generator)
            ntest = min(len(groups) - 1, max(1, len(groups) // 4))
            train, test = groups[order[ntest:]].flatten(), groups[order[:ntest]].flatten()
            split_type = "disjoint_spatial_tiles_within_record_not_independent_images"
        train, test = _sample(train, max_tokens, generator), _sample(test, heldout_tokens, generator)
        test_source = source
    else:
        if count < 2:
            raise ValueError("Need at least two calibration tokens or an external holdout")
        order = torch.randperm(count, generator=generator)
        ntest = min(count - 1, max(1, min(heldout_tokens, count // 4)))
        train, test = order[ntest:], order[:ntest]
        train, test = _sample(train, max_tokens, generator), _sample(test, heldout_tokens, generator)
        test_source = source
        split_type = "disjoint_tokens_within_record_not_independent_images"
    if train.numel() == 0 or test.numel() == 0:
        raise ValueError("Calibration/holdout split must be nonempty")
    return CalibrationData(source, train, test_source, test, spatial, {
        "type": split_type, "train_tokens": len(train), "heldout_tokens": len(test),
        "source_shape": list(source.shape), "heldout_source_shape": list(test_source.shape),
        "spatial": spatial, "split_seed": seed, "tile": spatial_tile,
        "heldout_is_final_image_metric": False,
    })


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _native_spatial_rounding(x: torch.Tensor, config: dict) -> torch.Tensor:
    """Shared I6 algorithm, explicitly using the deployment scale convention."""
    if not _spatial(x):
        raise ValueError("Spatial rounding requires real [batch,H*H,in] activations")
    side, tile = math.isqrt(x.shape[1]), config["spatial_tile"]
    if side % tile:
        raise ValueError("Spatial tile does not divide the actual image-token grid")
    return spatial_balanced_nvfp4(
        x, strength=config["spatial_strength"], tile=tile, outer=config["activation_outer"],
        token_group=config["token_group"], round_scale_first=config["activation_round_scale_first"])


def _activation(source: torch.Tensor, indices: torch.Tensor, smooth: torch.Tensor,
                permutation: torch.Tensor | None, config: dict, device: torch.device,
                apply_spatial: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize full true context before selecting fixed calibration tokens."""
    row_local = (not apply_spatial and (config["activation_outer"] == "unit"
                 or (config["activation_outer"] == "token" and config["token_group"] == 1)))
    if row_local:
        # These quantizers have no cross-token statistics. Selecting first is
        # exactly equivalent and avoids quantizing unused complete frames.
        selected = source.reshape(-1, source.shape[-1])[indices.to(source.device)]
        transformed = selected.to(device=device, dtype=torch.float32) / smooth
        if permutation is not None:
            transformed = transformed[..., permutation]
        return transformed, nvfp4(transformed, outer=config["activation_outer"], token_group=config["token_group"],
                                   round_scale_first=config["activation_round_scale_first"])
    if apply_spatial and config["activation_outer"] == "unit":
        # With unit outer scale, each genuine spatial tile is independent.
        # Gather whole ORIGINAL tiles containing requested tokens. A 2x2 tile
        # remains a real image neighborhood, not a reshaped random token list.
        side, tile = math.isqrt(source.shape[1]), config["spatial_tile"]
        per_frame = side * side
        frame, local = indices // per_frame, indices % per_frame
        row, column = local // side, local % side
        tiles_per_side = side // tile
        tile_ids = frame * tiles_per_side ** 2 + (row // tile) * tiles_per_side + column // tile
        unique, inverse = torch.unique(tile_ids, sorted=True, return_inverse=True)
        tile_frame, tile_local = unique // (tiles_per_side ** 2), unique % (tiles_per_side ** 2)
        top_left = tile_frame * per_frame + (tile_local // tiles_per_side) * tile * side + (tile_local % tiles_per_side) * tile
        offsets = (torch.arange(tile)[:, None] * side + torch.arange(tile)[None]).flatten()
        gather = top_left[:, None] + offsets[None]
        transformed = source.reshape(-1, source.shape[-1])[gather.to(source.device)].to(device=device, dtype=torch.float32) / smooth
        if permutation is not None:
            transformed = transformed[..., permutation]
        quantized = _native_spatial_rounding(transformed, config)
        position = (row % tile) * tile + column % tile
        return transformed[inverse.to(device), position.to(device)], quantized[inverse.to(device), position.to(device)]
    if not apply_spatial and config["activation_outer"] == "group" and source.ndim == 3 and source.shape[1] % config["token_group"] == 0:
        # Complete raster groups retain their original batch boundaries.
        group = config["token_group"]
        unique, inverse = torch.unique(indices // group, sorted=True, return_inverse=True)
        gather = unique[:, None] * group + torch.arange(group)[None]
        transformed = source.reshape(-1, source.shape[-1])[gather.to(source.device)].to(device=device, dtype=torch.float32) / smooth
        if permutation is not None:
            transformed = transformed[..., permutation]
        quantized = nvfp4(transformed, outer="group", token_group=group,
                         round_scale_first=config["activation_round_scale_first"])
        position = (indices % group).to(device)
        return transformed[inverse.to(device), position], quantized[inverse.to(device), position]
    transformed = source.to(device=device, dtype=torch.float32) / smooth
    if permutation is not None:
        transformed = transformed[..., permutation]
    if not apply_spatial and config["activation_outer"] == "tensor" and transformed.ndim == 3:
        # The full original call determines g; only requested rows need codes.
        batch = config.get("activation_tensor_batch_size", 1)
        if transformed.shape[0] % batch == 0 and transformed.shape[-1] % 16 == 0:
            call_tokens = batch * transformed.shape[1]
            complete = transformed.reshape(-1, call_tokens, transformed.shape[-1])
            raw_max = complete.abs().amax(dim=(1, 2)) * (1. / 6.)
            outer = (raw_max / 448.).clamp_min(1e-30)
            select = indices.to(device)
            rows = transformed.reshape(-1, transformed.shape[-1])[select]
            g = outer[select // call_tokens][:, None, None]
            blocks = rows.reshape(rows.shape[0], -1, 16)
            raw = blocks.abs().amax(-1, keepdim=True) * (1. / 6.)
            scale = ((raw / g).clamp(0, 448).to(torch.float8_e4m3fn).float() * g).clamp_min(1e-30)
            encoding = scale if config["activation_round_scale_first"] else raw.clamp_max(448. * g).clamp_min(1e-30)
            return rows, (round_e2m1(blocks / encoding) * scale).reshape_as(rows)
    def quantize(value):
        return (_native_spatial_rounding(value, config) if apply_spatial else nvfp4(
            value, outer=config["activation_outer"], token_group=config["token_group"],
            round_scale_first=config["activation_round_scale_first"]))
    if config["activation_outer"] == "tensor":
        if transformed.ndim != 3:
            raise ValueError("Tensor outer scaling requires complete real forward-call context")
        # Concatenated capture frames contain several independent calls. The
        # runtime tensor scale spans one call, including its actual CFG batch.
        quantized = torch.cat([quantize(chunk) for chunk in transformed.split(config.get("activation_tensor_batch_size", 1))])
    else:
        quantized = quantize(transformed)
    select = indices.to(device)
    return (transformed.reshape(-1, transformed.shape[-1])[select],
            quantized.reshape(-1, transformed.shape[-1])[select])


def _metrics(X: torch.Tensor, Xq: torch.Tensor, W: torch.Tensor, residual: torch.Tensor,
             down: torch.Tensor, up: torch.Tensor, bias: torch.Tensor | None) -> dict:
    squared_error = torch.zeros((), device=X.device)
    squared_reference = torch.zeros((), device=X.device)
    for first in range(0, X.shape[0], 256):
        x, xq = X[first:first + 256], Xq[first:first + 256]
        target = x @ W.T
        prediction = xq @ residual.T + (x @ down.T) @ up.T
        if bias is not None:
            target = target + bias
            prediction = prediction + bias
        squared_error += (prediction - target).square().sum()
        squared_reference += target.square().sum()
    return {"mse": float(squared_error / (X.shape[0] * W.shape[0])),
            "relative_mse": float(squared_error / squared_reference.clamp_min(1e-30)),
            "tokens": X.shape[0], "outputs": W.shape[0]}


def smoothing_pairs(search: str, alpha: float = 0.5, beta: float | None = None) -> list[tuple[float, float]]:
    """DeepCompressor beta=-2,num_grids=20 has EXACTLY 39 candidate pairs."""
    if search == "full39":
        values = [i / 20 for i in range(1, 20)]
        return [(0., 0.)] + [(a, 0.) for a in values] + [(a, 1 - a) for a in values]
    if search == "compact7":
        values = (0.25, 0.5, 0.75)
        return [(0., 0.)] + [(a, 0.) for a in values] + [(a, 1 - a) for a in values]
    if search == "fixed":
        return [(alpha, 1 - alpha if beta is None else beta)]
    if search == "none":
        return [(0., 0.)]
    raise ValueError("smoothing_search must be full39, compact7, fixed, or none")


def _permutation(Xraw: torch.Tensor, smooth: torch.Tensor, record: dict, config: dict,
                 device: torch.device) -> torch.Tensor | None:
    if not config["permutation_mode"]:
        return None
    profiles = record.get("profiles")
    if profiles is not None:
        profiles = profiles.to(device=device, dtype=torch.float32) / smooth
    return channel_permutation(Xraw / smooth, mode=config["permutation_mode"], temporal_profiles=profiles)


def _select_smoothing(W: torch.Tensor, Xraw: torch.Tensor, record: dict, data: CalibrationData,
                      config: dict, device: torch.device, cache: dict | None) -> tuple[torch.Tensor, dict]:
    """Select on calibration outputs only; include one-pass low-rank during search.

    Vendor smooth.py calls quantize_with_low_rank(kernel=None), whose processor
    takes ONE SVD branch for each smoothing candidate. Its subsequent low-rank
    calibrator performs the up-to-100 iterative SVD loop. We reproduce that
    order, not 39 complete 100-iteration runs. GPTQ is likewise applied after
    smoothing selection and the iterative branch calibration. All candidate
    scores and randomized-SVD settings are exported for review.
    """
    search = config["smoothing_search"] if config["smoothing"] else "none"
    fields = ("rank", "activation_outer", "activation_round_scale_first", "token_group", "permutation_mode",
              "spatial_rounding", "spatial_tile", "spatial_strength", "weight_outer", "weight_round_scale_first",
              "smoothing_alpha", "smoothing_beta", "smoothing_floor", "smoothing_ceiling",
              "svd_oversample", "svd_niter", "seed")
    key = json.dumps({"search": search, **{field: config[field] for field in fields}}, sort_keys=True)
    entries = cache.setdefault("smoothing", {}) if cache is not None else {}
    if key in entries:
        smooth, info = entries[key]
        return smooth, {**copy.deepcopy(info), "cache_hit": True}
    _synchronize(device)
    started = time.perf_counter()
    amax, wmax = Xraw.abs().amax(0).clamp_min(1e-8), W.abs().amax(0).clamp_min(1e-8)
    pairs = smoothing_pairs(search, config["smoothing_alpha"], config["smoothing_beta"])
    candidates = []
    reused_provisional = 0
    best_error = float("inf")
    best_smooth = None
    selected = None
    rank = min(config["rank"], min(W.shape))
    spatial = bool(config["spatial_rounding"] and data.spatial
                   and math.isqrt(data.train_source.shape[1]) % config["spatial_tile"] == 0)
    for alpha, beta in pairs:
        smooth = (amax.pow(alpha) / wmax.pow(beta)).clamp(config["smoothing_floor"], config["smoothing_ceiling"])
        if len(pairs) == 1:
            best_smooth, selected = smooth, (alpha, beta)
            break
        permutation = _permutation(Xraw, smooth, record, config, device)
        smoothed_weight = W * smooth
        if permutation is not None:
            smoothed_weight = smoothed_weight[:, permutation]
        x, xq = _activation(data.train_source, data.train_indices, smooth, permutation, config, device, spatial)
        # The provisional WEIGHT-only branch and its weight quantization do
        # not depend on the activation outer scale or spatial rounding. Reuse
        # them across the same layer's I4/I6 candidates; each activation and
        # complete output objective is still evaluated independently.
        provisional_key = (alpha, beta, rank, config["smoothing_floor"], config["smoothing_ceiling"],
                           config["svd_oversample"], config["svd_niter"], config["seed"],
                           config["weight_outer"], config["weight_round_scale_first"])
        shared = cache.setdefault("smoothing_provisional", {}) if cache is not None and permutation is None else {}
        entry = shared.get(provisional_key)
        if entry is None:
            down, up = weighted_lowrank(smoothed_weight, x, xq, rank, mode="weight",
                                        oversample=config["svd_oversample"], niter=config["svd_niter"], seed=config["seed"])
            quantized = nvfp4(smoothed_weight - up @ down, outer=config["weight_outer"],
                              round_scale_first=config["weight_round_scale_first"])
            if cache is not None and permutation is None:
                # Bound cached matrices to 1 GiB per layer; low-rank factors
                # are small and are retained even above that weight budget.
                used = cache.get("smoothing_provisional_weight_bytes", 0)
                size = quantized.numel() * quantized.element_size()
                saved_weight = quantized if used + size <= 1024 ** 3 else None
                cache["smoothing_provisional_weight_bytes"] = used + (size if saved_weight is not None else 0)
                shared[provisional_key] = (down, up, saved_weight)
        else:
            down, up, quantized = entry
            reused_provisional += 1
            if quantized is None:
                quantized = nvfp4(smoothed_weight - up @ down, outer=config["weight_outer"],
                                  round_scale_first=config["weight_round_scale_first"])
        error = _metrics(x, xq, smoothed_weight, quantized, down, up, None)["mse"]
        candidates.append({"alpha": alpha, "beta": beta, "calibration_mse": error})
        if error < best_error:
            best_error, best_smooth, selected = error, smooth, (alpha, beta)
    if best_smooth is None or selected is None:
        raise RuntimeError("Smoothing search did not produce a finite candidate")
    _synchronize(device)
    info = {
        "grid": search, "candidate_count": len(pairs), "selected_alpha": selected[0], "selected_beta": selected[1],
        "selection_metric": "calibration_layer_output_mse", "candidates": candidates,
        "selected_candidate_mse": best_error if candidates else None,
        "lowrank_enabled": rank > 0, "candidate_rank": rank, "candidate_lowrank_mode": "weight",
        "candidate_lowrank_iterations": 1, "candidate_gptq": False,
        "candidate_svd_q": min(rank + config["svd_oversample"], min(W.shape)) if rank else 0,
        "candidate_svd_niter": config["svd_niter"],
        "candidate_svd_randomized_approximation": bool(rank and rank + config["svd_oversample"] < min(W.shape)),
        "vendor_algorithm_grid": search == "full39", "exact_official_pipeline_reproduction": False,
        "seconds": time.perf_counter() - started, "cache_hit": False,
        "shared_provisional_candidates_reused": reused_provisional,
        "seconds_exclude_previously_computed_provisional_branches": reused_provisional > 0,
    }
    if cache is not None:
        entries[key] = (best_smooth, copy.deepcopy(info))
    return best_smooth, info


@torch.no_grad()
def calibrate_layer(record: dict, data: CalibrationData, config: dict, device: torch.device,
                    cache: dict | None = None) -> dict:
    """Return exportable state and measured layer reconstruction diagnostics."""
    config = copy.deepcopy(config)
    requested_config = copy.deepcopy(config)
    if config["spatial_rounding"] and config["activation_outer"] in {"token", "group"}:
        raise ValueError("I4 token/group plus I6 needs a spatial objective in original units in the native kernel; do not silently combine")
    config["activation_outer_requested"] = config["activation_outer"]
    if config["activation_outer"] in {"tensor", "group"}:
        if not data.spatial:
            if not config.get("activation_outer_image_only", False):
                raise ValueError("Shared activation scales require true token context; sampled rows cannot define groups")
            config["activation_outer"] = "unit"
        else:
            shapes = record.get("token_info", {}).get("shapes", [])
            batch_sizes = {shape[0] for shape in shapes if len(shape) == 3}
            if len(batch_sizes) > 1:
                raise ValueError("Variable captured batch sizes require separate outer-scale call records")
            if batch_sizes:
                config["activation_tensor_batch_size"] = next(iter(batch_sizes))
        config["activation_outer_scope"] = "image_stream_only; text/mixed streams retain baseline unit outer"
    _synchronize(device)
    started = time.perf_counter()
    original_W = record["weight"].to(device=device, dtype=torch.float32)
    if original_W.ndim != 2 or original_W.shape[1] % 16:
        raise ValueError("Quantized Linear weight must be [out,in] with in divisible by 16")
    if data.train_source.shape[-1] != original_W.shape[1]:
        raise ValueError("Activation channels do not match Linear weight")
    rank = min(config["rank"], min(original_W.shape))
    if rank < 0:
        raise ValueError("rank must be nonnegative")
    config["effective_rank"] = rank
    Xraw = data.training().to(device=device, dtype=torch.float32)
    smooth, smoothing_info = _select_smoothing(original_W, Xraw, record, data, config, device, cache)
    config["smoothing_alpha"] = smoothing_info["selected_alpha"]
    config["smoothing_beta"] = smoothing_info["selected_beta"]
    W = original_W * smooth
    permutation = _permutation(Xraw, smooth, record, config, device)
    if permutation is not None:
        W = W[:, permutation]
    spatial_applied = bool(config["spatial_rounding"] and data.spatial
                           and math.isqrt(data.train_source.shape[1]) % config["spatial_tile"] == 0)
    X, Xq = _activation(data.train_source, data.train_indices, smooth, permutation, config, device, spatial_applied)
    del Xraw

    def quantize_weight(value):
        return nvfp4(value, outer=config["weight_outer"], round_scale_first=config["weight_round_scale_first"])

    lowrank_options = {
        "ridge": config["lowrank_ridge"], "combined_alpha": config["combined_alpha"],
        "covariance_mode": config["covariance_mode"], "max_full_dim": config["max_full_dim"],
        "block_size": config["covariance_block_size"], "oversample": config["svd_oversample"],
        "niter": config["svd_niter"], "seed": config["seed"],
    }
    cache_fields = {key: config[key] for key in (
        "rank", "lowrank_mode", "maxiter", "early_stop", "compensate", "activation_outer",
        "activation_round_scale_first", "token_group", "permutation_mode", "spatial_rounding",
        "spatial_tile", "spatial_strength", "weight_outer", "weight_round_scale_first",
        "smoothing", "smoothing_alpha", "smoothing_beta", "smoothing_floor", "smoothing_ceiling")}
    cache_key = json.dumps({**cache_fields, "lowrank_options": lowrank_options}, sort_keys=True)
    cache_hit = cache is not None and cache.get("lowrank", (None,))[0] == cache_key
    baseline_seconds = 0.0
    lowrank_history = []
    best_iteration = None
    stopped_early = False
    if rank:
        if cache_hit:
            _, result, baseline_seconds = cache["lowrank"]
        else:
            _synchronize(device)
            base_started = time.perf_counter()
            result = iterative_svdquant(W, X, Xq, rank, quantize_weight, maxiter=config["maxiter"],
                                       early_stop=config["early_stop"], compensate=config["compensate"],
                                       mode=config["lowrank_mode"], lowrank_kwargs=lowrank_options)
            _synchronize(device)
            baseline_seconds = time.perf_counter() - base_started
            if cache is not None:
                # A one-entry cache reuses adjacent I2/I3 baselines without
                # retaining a full matrix for every method on the GPU.
                cache["lowrank"] = (cache_key, result, baseline_seconds)
        down, up = result.down, result.up
        residual = result.residual
        lowrank_history = result.errors
        best_iteration, stopped_early = result.best_iteration, result.stopped_early
    else:
        down, up = W.new_empty((0, W.shape[1])), W.new_empty((W.shape[0], 0))
        residual = W
    if config["ridge_compensation"]:
        residual = ridge_residual_compensation(
            residual, X, Xq, ridge=config["ridge"], blend=config["ridge_blend"],
            mode=config["ridge_mode"], max_full_dim=config["max_full_dim"],
            block_size=config["covariance_block_size"], sweeps=config["ridge_sweeps"])
    scale_history = []
    if config["scale_search"] == "max":
        representation = nvfp4(residual, outer=config["weight_outer"],
                               round_scale_first=config["weight_round_scale_first"], return_metadata=True)
        quantized_residual = representation.values
        scales = representation.block_scale.float().squeeze(-1)
        global_scale = representation.outer_scale
    else:
        if config["weight_outer"] != "tensor" or not config["weight_round_scale_first"]:
            raise ValueError("Scale search currently requires tensor outer scale and scale-first weight encoding")
        # The true residual target is W-L. After I2, optimize scale of the fitted
        # weights against X(W-L), not against the fitted continuous weights.
        target_residual = W - up @ down
        scale_X = X
        if config["ridge_compensation"] and config["scale_search"] == "output_mse":
            # search_block_scales fixes target=X@its W. Provide an explicit
            # target-equivalent activation only if exact, otherwise do not
            # silently relabel the objective. Joint search is below.
            searched = _search_fitted_output_scales(residual, target_residual, X, Xq,
                                                    passes=config["scale_passes"])
        else:
            searched = search_block_scales(residual, scale_X, Xq, method=config["scale_search"],
                                          passes=config["scale_passes"])
        quantized_residual, scales, global_scale = searched.weight, searched.scales, searched.global_scale
        scale_history = searched.errors
    gptq_info = None
    if config["gptq"]:
        if config["gptq_input"] not in {"reference", "quantized"}:
            raise ValueError("gptq_input must be reference (standard) or quantized (experimental)")
        _synchronize(device)
        gptq_started = time.perf_counter()
        gptq_result = gptq_nvfp4(
            residual, X if config["gptq_input"] == "reference" else Xq,
            scales=scales, global_scale=global_scale, damp=config["gptq_damp"],
            block_size=config["gptq_block_size"], act_order=config["gptq_act_order"],
            max_full_dim=config["gptq_max_full_dim"])
        quantized_residual = gptq_result.weight
        scales, global_scale = gptq_result.scales, gptq_result.global_scale
        _synchronize(device)
        gptq_info = {**gptq_result.diagnostics, "seconds": time.perf_counter() - gptq_started,
                     "input": config["gptq_input"], "stage": "after_smoothing_iterative_lowrank_and_scale_selection"}
    _synchronize(device)
    calibration_seconds = time.perf_counter() - started

    metric_started = time.perf_counter()
    bias = record.get("bias")
    if bias is not None:
        bias = bias.to(device=device, dtype=torch.float32)
    train_metrics = _metrics(X, Xq, W, quantized_residual, down, up, bias)
    Xt, Xqt = _activation(data.test_source, data.test_indices, smooth, permutation, config, device, spatial_applied)
    heldout_metrics = _metrics(Xt, Xqt, W, quantized_residual, down, up, bias)
    _synchronize(device)
    metric_seconds = time.perf_counter() - metric_started
    transformed_error = float((X @ W.T - data.training().to(device=device, dtype=torch.float32) @ original_W.T).abs().max())
    # Factorization is approximate whenever its randomized subspace is smaller
    # than the matrix dimension; the exact q and power iterations are recorded.
    actual_covariance = config["covariance_mode"]
    if actual_covariance == "auto":
        actual_covariance = "full" if W.shape[1] <= config["max_full_dim"] else "block"
    config.update({
        "actual_covariance_mode": actual_covariance if config["lowrank_mode"] != "weight" else "none",
        "svd_randomized": bool(rank and rank + config["svd_oversample"] < min(W.shape)),
        "svd_q": min(rank + config["svd_oversample"], min(W.shape)) if rank else 0,
        # Native and reference wrappers permute first. Export correspondingly
        # permuted smooth so this equals the calibration (x/s_original)[...,P].
        "deployed_input_order": "x[..., permutation] / smooth",
        "outer": config["activation_outer"], "spatial": spatial_applied,
        "lowrank_input": "original_transformed_activation",
        "factor_storage_dtype": "float32", "residual_storage_dtype": "float32_dequantized_nvfp4",
        "spatial_applied": spatial_applied, "weight_scale_shape": list(scales.shape),
        "metrics_are_layer_reconstruction_only": True,
    })
    applied_status = "applied" if not config["spatial_rounding"] or spatial_applied else "spatial_inapplicable_baseline_fallback"
    return {
        "down": down.cpu(), "up": up.cpu(), "residual": quantized_residual.cpu(),
        "smooth": (smooth if permutation is None else smooth[permutation]).cpu(),
        "permutation": None if permutation is None else permutation.cpu(),
        "scales": scales.cpu(), "global_scale": global_scale.cpu(),
        "method": config["method"], "config": config, "status": applied_status,
        "requested_config": requested_config,
        "weight_shape": list(W.shape), "split": data.split,
        "calibration_indices": data.train_indices, "heldout_indices": data.test_indices,
        "metrics": {"calibration": train_metrics, "heldout": heldout_metrics,
                    "equivalent_transform_max_abs_error": transformed_error},
        "iterations": {"output_mse": lowrank_history, "best_iteration": best_iteration,
                       "stopped_early": stopped_early, "scale_search": scale_history},
        "smoothing_search": smoothing_info, "gptq": gptq_info,
        "timing": {"calibration_seconds": calibration_seconds, "metric_seconds": metric_seconds,
                   "baseline_seconds": baseline_seconds, "baseline_cache_hit": cache_hit,
                   "standalone_calibration_estimate_seconds": calibration_seconds + (baseline_seconds if cache_hit else 0)
                       + (smoothing_info["seconds"] if smoothing_info["cache_hit"] else 0),
                   "device": str(device)},
    }


def _search_fitted_output_scales(fitted, target, X, Xq, passes=1):
    """I2+I3 coordinate search with the ORIGINAL residual as the output target.

    Kept here because the independent calibration module's public signature
    intentionally uses one W for representation and reference. All scale
    candidates are legal E4M3; complete cross-block output residual is updated.
    """
    return search_block_scales(fitted, X, Xq, method="output_mse",
                               target_weight=target, passes=passes)


def self_test() -> None:
    """Small CPU end-to-end export checks; never report as actual-model results."""
    torch.set_num_threads(2)
    torch.manual_seed(219)
    weight = torch.randn(24, 32).bfloat16()
    spatial = torch.randn(2, 16, 32).bfloat16()
    holdout = torch.randn(2, 16, 32).bfloat16()
    record = {"weight": weight, "x": spatial.reshape(-1, 32), "spatial_x": spatial,
              "spatial_x_holdout": holdout, "profiles": torch.rand(4, 32), "bias": torch.randn(24)}
    data = prepare_data(record, None, 32, 32, 0)
    summaries = []
    with tempfile.TemporaryDirectory(prefix="blackwell_calibration_cpu_") as tmp:
        for method in (*DEFAULT_METHODS, "i1_error+i2_ridge+i3_output_mse+r4"):
            config = method_config(method, {"maxiter": 3, "max_full_dim": 64, "rank": 4,
                                            "smoothing_search": "fixed"})
            # The matrix's large-rank method labels should retain their exact requested ranks.
            state = calibrate_layer(record, data, config, torch.device("cpu"))
            destination = Path(tmp) / f"{method}.pt"
            torch.save(state, destination)
            loaded = _load(destination)
            assert loaded["residual"].shape == weight.shape
            assert loaded["config"]["activation_outer"] == ("tensor" if method == "i4_tensor" else "token" if method == "i4_token" else
                    "group" if method.startswith("i4_group") else "unit")
            assert loaded["config"]["activation_round_scale_first"] is False
            assert math.isfinite(loaded["metrics"]["heldout"]["mse"])
            assert loaded["split"]["type"] == "separate_activation_records"
            assert loaded["metrics"]["equivalent_transform_max_abs_error"] < 3e-4
            # Follow the actual runtime's permutation-before-smoothing order.
            probe = data.training().float()
            original_probe = probe
            if loaded["permutation"] is not None:
                probe = probe[:, loaded["permutation"]]
            probe = probe / loaded["smooth"]
            exact_weight = weight.float() * loaded["smooth"] if loaded["permutation"] is None else (
                weight.float()[:, loaded["permutation"]] * loaded["smooth"])
            torch.testing.assert_close(probe @ exact_weight.T, original_probe @ weight.float().T,
                                       rtol=1e-4, atol=1e-4)
            # Reconstruct legal FP4 numbers using the SAVED scale, with no scale re-estimation.
            effective = loaded["scales"][..., None] * loaded["global_scale"]
            values = loaded["residual"].reshape(*loaded["scales"].shape, 16)
            codes = values / effective.clamp_min(1e-30)
            torch.testing.assert_close(round_e2m1(codes) * effective, values, rtol=2e-5, atol=2e-6)
            summaries.append({"method": method, "heldout_mse": loaded["metrics"]["heldout"]["mse"]})
        # Non-spatial data must never acquire a made-up square grid.
        plain = {"weight": weight, "x": torch.randn(48, 32), "profiles": torch.rand(4, 32)}
        plain_data = prepare_data(plain, None, 24, 12, 4)
        state = calibrate_layer(plain, plain_data, method_config("i6_spatial", {"rank": 4, "maxiter": 2}), torch.device("cpu"))
        assert state["status"] == "spatial_inapplicable_baseline_fallback"
        assert not set(plain_data.train_indices.tolist()) & set(plain_data.test_indices.tolist())
        # The final strong baseline really searches all 39 vendor pairs with a
        # low-rank branch enabled, then runs its separate iterative calibration.
        full = calibrate_layer(record, data, method_config("svd_iter+r4", {
            "maxiter": 3, "smoothing_search": "full39"}), torch.device("cpu"))
        trace = full["smoothing_search"]
        assert trace["candidate_count"] == len(trace["candidates"]) == 39
        assert [(c["alpha"], c["beta"]) for c in trace["candidates"]] == smoothing_pairs("full39")
        assert trace["lowrank_enabled"] and trace["candidate_lowrank_iterations"] == 1
        assert trace["selected_candidate_mse"] == min(c["calibration_mse"] for c in trace["candidates"])
        assert full["metrics"]["calibration"]["mse"] <= trace["selected_candidate_mse"] + 1e-4
        # Independent scalar GPTQ oracle. Block updates must match this full
        # sequential update even across 16-column scale-group boundaries.
        X = torch.randn(96, 32)
        X[:, 3] = 0
        W = torch.randn(7, 32)
        initial = search_block_scales(W, method="max")
        got = gptq_nvfp4(W, X, scales=initial.scales, global_scale=initial.global_scale,
                         block_size=7, output_chunk=3)
        H = 2 * X.T @ X / len(X)
        dead = H.diagonal() == 0
        H[dead, dead] = 1
        order = H.diagonal().argsort(descending=True, stable=True)
        H = H[order][:, order] + got.diagnostics["actual_diagonal_damping"] * torch.eye(32)
        upper = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
        work = W.clone()
        work[:, dead] = 0
        work = work[:, order]
        oracle = torch.empty_like(work)
        for col in range(W.shape[1]):
            effective = initial.scales[:, order[col] // 16] * initial.global_scale
            q = round_e2m1(work[:, col] / effective.clamp_min(1e-30)) * effective
            oracle[:, col] = q
            error = (work[:, col] - q) / upper[col, col]
            work[:, col:] -= error[:, None] * upper[col, col:][None]
        expected = torch.empty_like(oracle)
        expected[:, order] = oracle
        torch.testing.assert_close(got.weight, expected, rtol=0, atol=1e-6)
        assert got.diagnostics["hessian"] == "full" and got.diagnostics["dead_columns"] == 1
        effective = got.scales[..., None] * got.global_scale
        q = got.weight.reshape(7, 2, 16)
        torch.testing.assert_close(round_e2m1(q / effective) * effective, q, rtol=1e-6, atol=1e-6)
    print(json.dumps({"status": "passed", "synthetic_cpu_only": True, "methods": summaries,
                      "strong_baselines": {"full39_lowrank_smoothing": "passed", "full_hessian_gptq_scalar_oracle": "passed"}}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activations", type=Path)
    parser.add_argument("--heldout-activations", type=Path)
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--weights", type=Path, help="Fallback combined weights.pt; per-layer files use less memory")
    parser.add_argument("--model", default="model")
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/calibration"))
    parser.add_argument("--methods", nargs="+", default=["all"])
    parser.add_argument("--config-json", type=Path, help="List of complete configs or {name: override_dict}")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--heldout-tokens", type=int, default=512)
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--smoothing-search", choices=["full39", "compact7", "fixed", "none"], default="full39")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layers", nargs="*", help="Optional exact layer names")
    parser.add_argument("--layer-regex", help="Regex filter over complete layer names")
    parser.add_argument("--limit-layers", type=int, help="Process at most this many matching layer files")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--compact-artifacts", action="store_true", help="Losslessly store residual FP4 codes and E4M3 scales")
    parser.add_argument("--allow-large-cpu", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.activations is None:
        parser.error("--activations is required outside --self-test")
    if args.max_tokens < 1 or args.heldout_tokens < 1:
        parser.error("Token limits must be positive")
    defaults = {"maxiter": args.maxiter, "seed": args.seed, "smoothing_search": args.smoothing_search}
    names = list(DEFAULT_METHODS) if args.methods == ["all"] else args.methods
    configs = [method_config(name, defaults) for name in names]
    if args.config_json:
        payload = json.loads(args.config_json.read_text())
        configs = []
        items = payload.items() if isinstance(payload, dict) else ((c["method"], c) for c in payload)
        for name, overrides in items:
            base = method_config("svd_iter", defaults)
            base.update(overrides)
            base["method"] = name
            configs.append(base)
    if not configs:
        parser.error("No method configurations selected")
    device = torch.device(args.device)
    weights = _load(args.weights) if args.weights else None
    output_base = args.output_root / args.model
    output_base.mkdir(parents=True, exist_ok=True)
    manifest_path = output_base / "calibration_manifest.jsonl"
    files = sorted(p for p in args.activations.rglob("*.pt") if p.name != "weights.pt")
    failures = 0
    matched = 0
    for path in files:
        relative = path.relative_to(args.activations)
        layer = ".".join(relative.with_suffix("").parts)
        if args.layers and layer not in args.layers:
            continue
        if args.layer_regex and not re.search(args.layer_regex, layer):
            continue
        if args.limit_layers is not None and matched >= args.limit_layers:
            break
        matched += 1
        try:
            record = _load(path)
            if "x" not in record:
                continue
            if "weight" not in record:
                if args.weights_dir:
                    record.update(_load(args.weights_dir / relative))
                elif weights is not None:
                    entry = weights.get(layer, weights.get(f"{layer}.weight"))
                    if entry is None:
                        raise KeyError(f"Weight missing for {layer}")
                    record.update(entry if isinstance(entry, dict) else {"weight": entry})
                else:
                    raise ValueError(f"{path} lacks weight; supply --weights-dir or --weights")
            if device.type == "cpu" and record["weight"].numel() > 4_000_000 and not args.allow_large_cpu:
                raise RuntimeError("Large matrix calibration needs --device cuda; --allow-large-cpu explicitly overrides")
            heldout_path = args.heldout_activations / relative if args.heldout_activations else None
            heldout = _load(heldout_path) if heldout_path else None
            # Freeze one split and smoothing source for every method.
            tiles = {c["spatial_tile"] for c in configs if c["spatial_rounding"]}
            if len(tiles) > 1 and heldout is None and "spatial_x_holdout" not in record:
                raise ValueError("Different spatial tiles require a separate heldout record to avoid split leakage")
            data = prepare_data(record, heldout, args.max_tokens, args.heldout_tokens, args.seed,
                                next(iter(tiles), 2))
            if device.type == "cuda":
                # These bounded real activation captures fit on the device.
                # Reusing them avoids copying the same complete contexts over
                # PCIe for every smoothing-grid candidate and online variant.
                shared_source = data.test_source is data.train_source
                source_bytes = data.train_source.numel() * data.train_source.element_size()
                if not shared_source:
                    source_bytes += data.test_source.numel() * data.test_source.element_size()
                if source_bytes <= 4 * 1024 ** 3:
                    data.train_source = data.train_source.to(device)
                    data.test_source = data.train_source if shared_source else data.test_source.to(device)
            source_paths = [path]
            if heldout_path:
                source_paths.append(heldout_path)
            if args.weights_dir:
                source_paths.append(args.weights_dir / relative)
            elif args.weights:
                source_paths.append(args.weights)
            source_signature = [{"path": str(p.resolve()), "bytes": p.stat().st_size,
                                 "mtime_ns": p.stat().st_mtime_ns} for p in source_paths]
            cache = {}
            for config in configs:
                method = config["method"]
                if Path(method).name != method or method in {".", ".."}:
                    raise ValueError("Method names must be simple directory names")
                destination = output_base / method / f"{layer}.pt"
                if destination.exists() and not args.overwrite:
                    existing = _load(destination)
                    compatible = (existing.get("requested_config") == config
                                  and existing.get("split") == data.split
                                  and existing.get("source_signature") == source_signature
                                  and torch.equal(existing.get("calibration_indices", torch.empty(0)), data.train_indices)
                                  and torch.equal(existing.get("heldout_indices", torch.empty(0)), data.test_indices))
                    del existing
                    if not compatible:
                        raise RuntimeError(f"Existing artifact {destination} has a different/unrecorded calibration configuration; "
                                           "use --overwrite or a separate output root. A fixed-alpha baseline cannot substitute for full39.")
                    print(json.dumps({"layer": layer, "method": method, "status": "existing_skipped"}), flush=True)
                    continue
                try:
                    state = calibrate_layer(record, data, config, device, cache)
                    state.update(layer=layer, model=args.model, source=str(path), source_signature=source_signature)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    temporary = destination.with_suffix(".pt.tmp")
                    torch.save(compact_state(state) if args.compact_artifacts else state, temporary)
                    temporary.replace(destination)
                    report = {key: state[key] for key in ("layer", "model", "method", "status", "config", "metrics", "iterations", "timing", "split", "smoothing_search", "gptq")}
                    report["artifact"] = str(destination)
                    with manifest_path.open("a") as stream:
                        stream.write(json.dumps(report) + "\n")
                    print(json.dumps({"layer": layer, "method": method, "status": state["status"],
                                      "heldout_mse": state["metrics"]["heldout"]["mse"],
                                      "seconds": state["timing"]["calibration_seconds"]}), flush=True)
                    del state
                except Exception as error:
                    failures += 1
                    report = {"layer": layer, "method": method, "status": "failed", "error": repr(error)}
                    with manifest_path.open("a") as stream:
                        stream.write(json.dumps(report) + "\n")
                    print(json.dumps(report), flush=True)
                    if args.fail_fast:
                        raise
            del cache, record, data
        except Exception as error:
            failures += 1
            print(json.dumps({"layer": layer, "status": "layer_failed", "error": repr(error)}), flush=True)
            if args.fail_fast:
                raise
    if failures:
        raise SystemExit(f"{failures} calibration failures; inspect manifest and console output")


if __name__ == "__main__":
    main()
