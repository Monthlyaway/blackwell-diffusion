#!/usr/bin/env python3
"""CPU correctness checks; synthetic data is not a real-model result."""
import json

import torch

from blackwell_quant.permutation import joint_output_permutation
from blackwell_quant.quantizer import nvfp4
from calibrate_layers import calibrate_layer, method_config, prepare_data
from refine_permutation import refine


def main():
    torch.set_num_threads(2)
    torch.manual_seed(91)
    X = torch.randn(96, 48) * torch.linspace(.2, 4, 48)
    R = torch.randn(24, 48) * torch.linspace(3, .3, 48)
    result = joint_output_permutation(R, X, trials=32, search_tokens=96, search_outputs=24, seed=19)
    order = result.permutation
    torch.testing.assert_close(order.sort().values, torch.arange(48))
    # Independent complete-output calculation validates incremental cross-block
    # scoring, including changed activation AND weight quantization.
    xq = nvfp4(X[:, order], outer="unit", round_scale_first=False)
    represented = nvfp4(R[:, order], return_metadata=True)
    torch.testing.assert_close(represented.values, result.weight, rtol=1e-6, atol=1e-6)
    direct = float((xq @ result.weight.T - X @ R.T).square().mean())
    assert abs(direct - result.diagnostics["full_final_mse"]) < 1e-4
    assert direct <= result.diagnostics["full_initial_mse"] + 1e-4
    assert result.diagnostics["accepted_proxy_swaps"] > 0
    if not result.diagnostics["reverted_by_full_calibration"]:
        assert abs(direct - result.diagnostics["proxy_final_mse"]) < 1e-4
    for value in (R, torch.zeros_like(R)):
        unchanged = joint_output_permutation(value, X, trials=0)
        torch.testing.assert_close(unchanged.permutation, torch.arange(48))
        assert torch.isfinite(unchanged.weight).all()

    # Export composition must preserve x@W, then faithfully reproduce the
    # saved heldout score under the runtime's permute-before-smooth convention.
    record = {"x": X, "x_holdout": torch.randn(64, 48), "weight": R, "bias": torch.randn(24)}
    data = prepare_data(record, None, 96, 64, 2)
    config = method_config("i5_magnitude", {"smoothing_search": "fixed", "rank": 4, "maxiter": 3})
    state = calibrate_layer(record, data, config, torch.device("cpu"))
    refined = refine(state, record, None, torch.device("cpu"), 32, 96, 24, 19)
    p, s = refined["permutation"], refined["smooth"]
    heldout = record["x_holdout"][refined["heldout_indices"]]
    transformed = heldout[:, p] / s
    quantized = nvfp4(transformed, outer="unit", round_scale_first=False)
    prediction = quantized @ refined["residual"].T + (transformed @ refined["down"].T) @ refined["up"].T
    error = float((prediction - heldout @ R.T).square().mean())
    assert abs(error - refined["metrics"]["heldout"]["mse"]) < 1e-4
    assert refined["metrics"]["equivalent_transform_max_abs_error"] < 2e-4
    assert not refined["permutation_search"]["heldout_used_for_selection"]
    # Bad source/protocol must fail explicitly instead of calibrating a
    # different algorithm than the one exported to the native runtime.
    bad = dict(state, config=dict(state["config"], activation_outer="token"))
    try:
        refine(bad, record, None, torch.device("cpu"))
    except ValueError:
        pass
    else:
        raise AssertionError("Unsupported I4+I5 protocol accepted")
    print(json.dumps({"status": "passed", "data": "synthetic_cpu_implementation_check",
                      "checks": ["full_output_vs_incremental_objective", "legal_nvfp4_export",
                                 "permutation_composition", "independent_heldout_scoring", "protocol_guard"]}, indent=2))


if __name__ == "__main__":
    main()
