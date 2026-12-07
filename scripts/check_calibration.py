#!/usr/bin/env python3
"""Meaningful CPU checks for covariance layout, regression, and scale-search loss.

Run: PYTHONPATH=src python scripts/check_calibration.py
No model weights, downloads, or CUDA context are required.
"""

import json

import torch

from blackwell_quant.calibration import (
    _fp8_scales,
    _scaled_fp4,
    iterative_svdquant,
    ridge_residual_compensation,
    search_block_scales,
    weighted_lowrank,
)


def main() -> None:
    torch.set_num_threads(2)
    torch.manual_seed(17)
    W = torch.randn(12, 32)
    X = torch.randn(256, 32) * torch.linspace(0.1, 3.0, 32)
    Xq = X + 0.12 * torch.randn_like(X) * torch.linspace(3.0, 0.1, 32)
    report = {}

    # Full-rank decomposition must recover W with the correct Linear layout.
    for mode in ("weight", "activation", "error", "combined"):
        down, up = weighted_lowrank(W, X, Xq, min(W.shape), mode=mode)
        torch.testing.assert_close(up @ down, W, rtol=2e-4, atol=2e-4)
    report["full_rank_reconstruction"] = "passed"

    # On a tiny matrix q spans the whole space, so randomized SVD is exact.
    # Compare weighted loss against the analytic full SVD transformed solution.
    ridge = 1e-3
    H = (Xq - X).T @ (Xq - X) / X.shape[0]
    H += ridge * H.diagonal().mean() * torch.eye(32)
    C = torch.linalg.cholesky(H)
    down, up = weighted_lowrank(W, X, Xq, 4, mode="error", ridge=ridge, oversample=8)
    U, S, Vh = torch.linalg.svd(W @ C, full_matrices=False)
    optimal_residual = (W @ C) - (U[:, :4] * S[:4]) @ Vh[:4]
    actual = ((W - up @ down) @ C).square().sum()
    torch.testing.assert_close(actual, optimal_residual.square().sum(), rtol=2e-4, atol=2e-4)
    ordinary_down, ordinary_up = weighted_lowrank(W, X, Xq, 4)
    ordinary = ((W - ordinary_up @ ordinary_down) @ C).square().sum()
    assert actual <= ordinary + 1e-3
    report["weighted_objective"] = {"weighted": float(actual), "ordinary": float(ordinary)}

    # Exact ridge normal equations; this catches transposed weights and the
    # wrong ridge target (regularizing toward zero rather than original R).
    strength = 0.01
    adjusted = ridge_residual_compensation(W, X, Xq, ridge=strength, mode="full")
    lam = strength * Xq.square().mean()
    expected = torch.linalg.solve(
        Xq.T @ Xq / X.shape[0] + lam * torch.eye(32),
        Xq.T @ X @ W.T / X.shape[0] + lam * W.T,
    ).T
    torch.testing.assert_close(adjusted, expected, rtol=3e-4, atol=3e-4)
    objective = lambda weights: ((Xq @ weights.T - X @ W.T).square().sum() / X.shape[0]
                                 + lam * (weights - W).square().sum())
    block = ridge_residual_compensation(W, X, Xq, ridge=strength, mode="block", block_size=8, sweeps=12)
    assert objective(block) <= objective(W) + 1e-3
    torch.testing.assert_close(objective(block), objective(adjusted), rtol=1e-3, atol=1e-3)
    halfway = ridge_residual_compensation(W, X, Xq, ridge=strength, blend=0.5)
    torch.testing.assert_close(halfway, (adjusted + W) / 2)
    # Singular small-sample covariance must obtain numerical jitter, not fail.
    few = X[:3]
    singular = ridge_residual_compensation(W, few, few + 0.1, ridge=0)
    assert torch.isfinite(singular).all()
    report["ridge_objective"] = {"before": float(objective(W)), "full": float(objective(adjusted)),
                                 "block": float(objective(block))}

    # Non-diagonal cross-block correlation, not independent/diagonal input.
    Xcorr = torch.cat((X[:, :16], X[:, :16] + 0.05 * torch.randn_like(X[:, :16])), dim=1)
    Xqcorr = Xcorr + 0.08 * torch.randn_like(Xcorr)
    baseline = search_block_scales(W, Xcorr, Xqcorr, method="max")
    searched = search_block_scales(W, Xcorr, Xqcorr, method="output_mse", passes=2, output_chunk=5)
    direct = float((Xqcorr @ searched.weight.T - Xcorr @ W.T).square().mean())
    assert abs(direct - searched.errors[-1]) < 2e-5
    assert all(b <= a + 2e-5 for a, b in zip(searched.errors, searched.errors[1:]))
    torch.testing.assert_close(searched.scales, searched.scales.to(torch.float8_e4m3fn).float())
    # Re-encoding exported scales must exactly reproduce the selected weights.
    rebuilt = _scaled_fp4(W.reshape(-1, 16), searched.scales.flatten(), searched.global_scale).reshape_as(W)
    torch.testing.assert_close(rebuilt, searched.weight, rtol=0, atol=0)
    by_weight = search_block_scales(W, method="weight_mse")
    four_six = search_block_scales(W, method="four_over_six")
    base_w_error = (baseline.weight - W).square().sum()
    assert (by_weight.weight - W).square().sum() <= base_w_error + 1e-5
    assert (four_six.weight - W).square().sum() <= base_w_error + 1e-5
    report["output_scale_objective"] = searched.errors

    # Independently enumerate complete outputs for one sweep. This catches an
    # implementation that silently ignores cross-group terms in its objective.
    single = search_block_scales(W, Xcorr, Xqcorr, method="output_mse", passes=1)
    brute = baseline.weight.clone()
    multipliers = (1.0, 2 / 3, 0.8, 1.25, 1.5)
    for row in range(W.shape[0]):
        target = Xcorr @ W[row]
        for group in range(2):
            sl = slice(16 * group, 16 * (group + 1))
            best = brute[row].clone()
            best_error = (Xqcorr @ best - target).square().sum()
            ideal = W[row, sl].abs().max() / (6 * baseline.global_scale)
            for multiplier in multipliers:
                trial = brute[row].clone()
                scale = _fp8_scales((ideal * multiplier).reshape(1))
                trial[sl] = _scaled_fp4(W[row, sl][None], scale, baseline.global_scale)[0]
                trial_error = (Xqcorr @ trial - target).square().sum()
                if trial_error < best_error:
                    best, best_error = trial, trial_error
            brute[row] = best
    torch.testing.assert_close(single.weight, brute, rtol=0, atol=0)
    report["cross_block_bruteforce"] = "passed"

    # E2M1 midpoint rounding uses even encoding indices, with symmetric signs.
    midpoint = torch.tensor([[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.75]])
    rounded = _scaled_fp4(midpoint, torch.ones(1), torch.ones(()))
    torch.testing.assert_close(rounded, torch.tensor([[0., 1., 1., 2., 2., 4., 4., -1.]]))

    # Vendor-style iteration scores the low-rank branch on X, retaining the
    # best actual candidate even when a later iteration becomes worse.
    quantize = lambda value: search_block_scales(value, method="max").weight
    result = iterative_svdquant(W, Xcorr, Xqcorr, 4, quantize, maxiter=8)
    pred = Xqcorr @ result.quantized_residual.T + (Xcorr @ result.down.T) @ result.up.T
    measured = float((pred - Xcorr @ W.T).square().mean())
    assert abs(measured - min(result.errors)) < 2e-5
    assert result.best_iteration == min(range(len(result.errors)), key=lambda i: result.errors[i])
    torch.testing.assert_close(result.residual + result.up @ result.down, W)
    report["iterative_errors"] = result.errors

    # Zero tensors and rank zero are real edge cases, not NaN-producing paths.
    zero = search_block_scales(torch.zeros_like(W), method="weight_mse")
    assert torch.isfinite(zero.weight).all() and zero.weight.count_nonzero() == 0
    empty_down, empty_up = weighted_lowrank(W, X, Xq, 0, mode="error")
    assert empty_down.shape == (0, 32) and empty_up.shape == (12, 0)
    print(json.dumps({"status": "passed", "checks": report}, indent=2))


if __name__ == "__main__":
    main()
