#!/usr/bin/env python3
"""One real saved-layer CPU check; no calibration or model execution."""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "vendor/deepcompressor"))
from blackwell_quant.artifacts import compact_state, expand_state
from blackwell_quant.research.fixed_grid import FixedNVFP4Grid
from deepcompressor.backend.utils import fp_quantize


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(state_path):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    saved = torch.load(state_path, map_location="cpu", weights_only=True)
    state = expand_state(saved)
    grid = FixedNVFP4Grid.from_state(saved)
    expanded_grid = FixedNVFP4Grid.from_state(state)
    weight = state["residual"]
    projected = grid.project(weight)
    assert torch.equal(projected, weight)
    assert torch.equal(grid.block_scales, expanded_grid.block_scales)
    repacked = compact_state(dict(state, residual=projected))
    restored = expand_state(repacked)
    assert torch.equal(restored["residual"], weight)
    assert torch.equal(repacked["scales"].float(), saved["scales"].float())
    # Preserve the actual saved nibble bytes, not merely an allclose residual.
    assert torch.equal(repacked["residual_nibbles"], saved["residual_nibbles"])

    order = torch.randperm(weight.shape[1], generator=torch.Generator().manual_seed(20261206))
    permuted = grid.project(weight[:, order], order)
    assert torch.equal(permuted[:, order.argsort()], weight)
    rows = slice(3, 19)
    columns = torch.tensor([31, 0, 17, 15, 16, 32, weight.shape[1]-1])
    assert torch.equal(grid.project(weight[rows][:, columns], columns, output_rows=rows),
                       weight[rows][:, columns])
    column = int(columns[0])
    assert torch.equal(grid.project(weight[:, column], column), weight[:, column])
    candidates = grid.candidates(columns, output_rows=rows)
    assert bool((weight[rows][:, columns, None] == candidates).any(-1).all())

    # Only the seven actual E2M1 midpoints, both signs, plus saturation.
    ties = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.])
    expected = torch.tensor([0., 1., 1., 2., 2., 4., 4.])
    unit = FixedNVFP4Grid(torch.ones(1, 1), torch.tensor(1.))
    values = torch.cat((ties, -ties, torch.tensor([9., -9.])))[None]
    wanted = torch.cat((expected, -expected, torch.tensor([6., -6.])))[None]
    assert torch.equal(unit.project(values), wanted)
    zero_grid = FixedNVFP4Grid(torch.zeros(1, 1), torch.tensor(1.))
    assert torch.equal(zero_grid.project(values), torch.zeros_like(values))
    assert torch.count_nonzero(zero_grid.candidates(0)) == 0

    # Deployment passes legal grid values through BF16 before two separate
    # divisions. Check this one layer's actual codes without invoking CUDA.
    # Vendor argmin has a different rule at arbitrary exact midpoints.
    lookup = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.,
                           -0., -.5, -1., -1.5, -2., -3., -4., -6.])
    midpoint_vendor_codes = (values[..., None] - lookup).abs().argmin(-1)
    midpoint_vendor_values = lookup[midpoint_vendor_codes]
    midpoint_differences = int((midpoint_vendor_values != wanted).sum())
    assert midpoint_differences == 6
    vendor_path = ROOT / "vendor/deepcompressor/deepcompressor/backend/utils.py"
    assert torch.equal(fp_quantize(values), midpoint_vendor_codes)
    scales = grid.block_scales[..., None]
    native_input = (weight.bfloat16().float() / grid.global_scale).reshape(*scales.shape[:2], 16)
    native_input = native_input / scales
    nonzero_blocks = scales.expand_as(native_input) > 0
    # The chosen real layer has no zero block, so the exact exporter expression
    # is defined here. Zero handling above is a physical-grid check only.
    assert bool(nonzero_blocks.all())
    native_codes = fp_quantize(native_input).reshape_as(weight)
    saved_codes = torch.stack((saved["residual_nibbles"] & 15,
                               saved["residual_nibbles"] >> 4), -1).reshape_as(weight).long()
    native_value_changes = int((lookup[native_codes] != lookup[saved_codes]).sum())
    assert native_value_changes == 0
    assert not torch.cuda.is_initialized()

    return {
        "state": str(state_path.relative_to(ROOT)), "state_sha256": sha256(state_path),
        "shape": list(weight.shape), "weights_checked": weight.numel(),
        "scale_blocks": grid.block_scales.numel(),
        "zero_scale_blocks": int((grid.block_scales == 0).sum()),
        "global_scale": float(grid.global_scale),
        "saved_value_reprojection_changed": int((projected != weight).sum()),
        "compact_expand_exact": True, "saved_nibbles_exact": True,
        "physical_visit_order_roundtrip_exact": True,
        "output_chunk_and_column_interfaces_exact": True,
        "candidate_grid_contains_saved_values": True,
        "signed_midpoints_and_saturation_checked": values.numel(),
        "zero_scale_projection_exact": True,
        "vendor_midpoint_value_differences": midpoint_differences,
        "actual_layer_bf16_export_changed_values": native_value_changes,
        "cuda_initialized": torch.cuda.is_initialized(),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "torch_version": torch.__version__,
        "code_sha256": {
            str(path.relative_to(ROOT)): sha256(path) for path in [
                Path(__file__).resolve(), ROOT / "src/blackwell_quant/research/fixed_grid.py",
                ROOT / "src/blackwell_quant/quantizer.py", ROOT / "src/blackwell_quant/artifacts.py", vendor_path]
        },
        "scope": "CPU projection/artifact and one-layer exporter-arithmetic check; no CUDA or solver run",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, default=ROOT / "artifacts/calibration/pixart/svd_iter_r32/transformer_blocks.0.attn1.to_q.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "results/research_oracles/native_fixed_grid.json")
    args = parser.parse_args()
    result = run(args.state.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
