#!/usr/bin/env python3
"""I5 joint-output refinement of existing calibrated magnitude-group states.

Uses the baseline's exact saved calibration/heldout indices. Selection reads
training tokens only; heldout scores are reported afterward. Existing baseline
files are never modified. Run with PYTHONPATH=src.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import torch

from blackwell_quant.permutation import joint_output_permutation
from blackwell_quant.quantizer import nvfp4
from blackwell_quant.artifacts import load_state, compact_state
from calibrate_layers import _metrics, _synchronize


def refine(state, record, heldout, device, trials=64, search_tokens=256, search_outputs=256, seed=0):
    config = state["config"]
    if (config.get("activation_outer") != "unit" or config.get("activation_round_scale_first", False)
            or config.get("spatial", False) or config.get("scale_search") != "max"
            or config.get("ridge_compensation", False) or config.get("gptq", False)
            or config.get("weight_outer") != "tensor" or not config.get("weight_round_scale_first", True)):
        raise ValueError("Joint grouping currently requires unit-outer, nonspatial, max/6, non-GPTQ residual baseline")
    if state.get("permutation") is None:
        raise ValueError("Start from a calibrated I5 grouping to preserve its smoothing and low-rank baseline")
    source_key = "spatial_x" if state["split"]["spatial"] else "x"
    source = record[source_key]
    expected_shape = state["split"]["source_shape"]
    if list(source.shape) != expected_shape:
        raise ValueError("Source shape differs from baseline calibration record")
    if state["split"]["type"] == "separate_activation_records":
        external = heldout.get(source_key) if heldout is not None else record.get(source_key + "_holdout")
        if external is None:
            raise ValueError("The exact independent heldout record used by the baseline is required")
    else:
        external = source
    if list(external.shape) != state["split"]["heldout_source_shape"]:
        raise ValueError("Heldout source shape differs from baseline")
    permutation = state["permutation"].to(device)
    smooth = state["smooth"].to(device).float()
    down, up = state["down"].to(device).float(), state["up"].to(device).float()
    weight = record["weight"].to(device).float()[:, permutation] * smooth
    raw = source.reshape(-1, source.shape[-1])[state["calibration_indices"]].to(device).float()
    x = raw[:, permutation] / smooth
    residual = weight - up @ down
    bias = record.get("bias")
    bias = None if bias is None else bias.to(device).float()
    parent_metrics = _metrics(x, nvfp4(x, outer="unit", round_scale_first=False),
                              weight, state["residual"].to(device), down, up, bias)
    parent_x, parent_weight = x, weight
    _synchronize(device)
    started = time.perf_counter()
    result = joint_output_permutation(residual, x, trials=trials, search_tokens=search_tokens,
                                      search_outputs=search_outputs, seed=seed)
    _synchronize(device)
    seconds = time.perf_counter() - started
    order = result.permutation
    permutation, smooth, down, weight = permutation[order], smooth[order], down[:, order], weight[:, order]
    x = x[:, order]
    test = external.reshape(-1, external.shape[-1])[state["heldout_indices"]].to(device).float()
    test = test[:, permutation] / smooth
    bias = record.get("bias")
    bias = None if bias is None else bias.to(device).float()
    metrics = {"calibration": _metrics(x, nvfp4(x, outer="unit", round_scale_first=False),
                                       weight, result.weight, down, up, bias),
               "heldout": _metrics(test, nvfp4(test, outer="unit", round_scale_first=False),
                                    weight, result.weight, down, up, bias),
               "equivalent_transform_max_abs_error": float((x @ weight.T - raw @ record["weight"].to(device).float().T).abs().max())}
    output = copy.deepcopy(state)
    output.update(method="i5_joint_output", permutation=permutation.cpu(), smooth=smooth.cpu(),
                  down=down.cpu(), up=up.cpu(), residual=result.weight.cpu(), scales=result.scales.cpu(),
                  global_scale=result.global_scale.cpu(), metrics=metrics,
                  permutation_search=dict(result.diagnostics, seconds=seconds),
                  parent_method=state["method"])
    proposed_mse = metrics["calibration"]["mse"]
    identity_order = torch.equal(order, torch.arange(len(order), device=order.device))
    fallback = identity_order or proposed_mse >= parent_metrics["mse"]
    output["permutation_search"].update(parent_full_calibration_mse=parent_metrics["mse"],
        proposal_had_identity_order=identity_order,
        proposed_full_calibration_mse=proposed_mse, exact_parent_fallback=fallback,
        reverted_by_full_calibration=fallback)
    if fallback:
        for key in ("permutation", "smooth", "down", "up", "residual", "scales", "global_scale"):
            output[key] = state[key].clone()
        parent_test = external.reshape(-1, external.shape[-1])[state["heldout_indices"]].to(device).float()
        parent_test = parent_test[:, state["permutation"].to(device)] / state["smooth"].to(device)
        output["metrics"] = {"calibration": parent_metrics,
            "heldout": _metrics(parent_test, nvfp4(parent_test, outer="unit", round_scale_first=False),
                parent_weight, state["residual"].to(device), state["down"].to(device), up, bias),
            "equivalent_transform_max_abs_error": float((parent_x @ parent_weight.T - raw @ record["weight"].to(device).float().T).abs().max())}
    output["config"].update(method="i5_joint_output", permutation_mode="joint_output")
    output["requested_config"] = dict(output["requested_config"], method="i5_joint_output",
                                      permutation_mode="joint_output", permutation_trials=trials,
                                      permutation_search_tokens=search_tokens, permutation_search_outputs=search_outputs,
                                      permutation_seed=seed)
    output["timing"]["permutation_search_seconds"] = seconds
    output["timing"]["calibration_seconds"] += seconds
    output["timing"]["standalone_calibration_estimate_seconds"] += seconds
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--states", type=Path, required=True)
    p.add_argument("--activations", type=Path, required=True)
    p.add_argument("--heldout-activations", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--trials", type=int, default=64)
    p.add_argument("--search-tokens", type=int, default=256)
    p.add_argument("--search-outputs", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit-layers", type=int)
    a = p.parse_args()
    if a.states.resolve() == a.output.resolve():
        raise ValueError("Output must differ from the original calibration directory")
    device = torch.device(a.device)
    torch.set_num_threads(a.threads)
    files = sorted(a.states.glob("*.pt"))
    if a.limit_layers:
        files = files[:a.limit_layers]
    if not files:
        raise FileNotFoundError("No baseline layer states found")
    a.output.mkdir(parents=True, exist_ok=True)
    for file in files:
        destination = a.output / file.name
        if destination.exists() and not a.overwrite:
            raise FileExistsError(f"Use a fresh output directory or --overwrite: {destination}")
        state = load_state(file)
        # Baseline source signatures include both calibration and heldout files.
        paths = [a.activations / file.name]
        if a.heldout_activations:
            paths.append(a.heldout_activations / file.name)
        expected = {entry["path"]: entry for entry in state.get("source_signature", [])}
        for path in paths:
            stat = path.stat()
            signature = {"path": str(path.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            if expected.get(signature["path"]) != signature:
                raise ValueError(f"Source differs from the baseline's recorded calibration input: {path}")
        record = torch.load(paths[0], map_location="cpu", weights_only=True)
        heldout = torch.load(paths[1], map_location="cpu", weights_only=True) if len(paths) > 1 else None
        output = refine(state, record, heldout, device, a.trials, a.search_tokens, a.search_outputs, a.seed)
        output["parent_artifact"] = str(file.resolve())
        output["parent_artifact_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
        temporary = destination.with_suffix(".pt.tmp")
        torch.save(compact_state(output), temporary)
        temporary.replace(destination)
        report = {"layer": file.stem, "metrics": output["metrics"],
                  "permutation_search": output["permutation_search"], "artifact": str(destination)}
        with (a.output / "manifest.jsonl").open("a") as stream:
            stream.write(json.dumps(report) + "\n")
        print(json.dumps({"layer": file.stem, "heldout_mse": output["metrics"]["heldout"]["mse"],
                          "swaps": output["permutation_search"]["accepted_proxy_swaps"],
                          "reverted": output["permutation_search"]["reverted_by_full_calibration"]}), flush=True)


if __name__ == "__main__":
    main()
