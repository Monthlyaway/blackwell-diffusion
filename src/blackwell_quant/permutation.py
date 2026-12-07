"""Output-aware local channel grouping for native unit-outer NVFP4.

This offline candidate freezes the low-rank branch and changes only the common
column order of inputs, residual weights, and low-rank down projection.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .calibration import _scaled_fp4
from .quantizer import nvfp4


@dataclass
class PermutationSearchResult:
    permutation: torch.Tensor
    weight: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor
    diagnostics: dict


def _weight(weight, global_scale):
    blocks = weight.reshape(weight.shape[0], -1, 16)
    scales = ((blocks.abs().amax(-1) * (1. / 6)) / global_scale).clamp(0, 448)
    scales = scales.to(torch.float8_e4m3fn).float()
    quantized = _scaled_fp4(blocks.reshape(-1, 16), scales.flatten(), global_scale).reshape_as(weight)
    return quantized, scales


def _activation(x):
    return nvfp4(x, outer="unit", round_scale_first=False)


def _full_error(X, R, permutation, global_scale, token_chunk=256, output_chunk=256):
    qweight, scales = _weight(R[:, permutation], global_scale)
    total = X.new_zeros(())
    for first in range(0, len(X), token_chunk):
        x = X[first:first + token_chunk]
        xq = _activation(x[:, permutation])
        for row in range(0, R.shape[0], output_chunk):
            error = xq @ qweight[row:row + output_chunk].T - x @ R[row:row + output_chunk].T
            total += error.square().sum()
    return float(total / (len(X) * R.shape[0])), qweight, scales


@torch.no_grad()
def joint_output_permutation(
    residual, X, *, trials=64, search_tokens=256, search_outputs=256, seed=0,
):
    """Search shared activation/weight groups, then validate on all train rows.

    Inputs are already smoothed and in the initial grouping's column order.
    The residual is continuous W-L, not a previously quantized matrix. Each
    proposal swaps channels across two blocks of 16. Both activation and
    weight codes/scales are recomputed. Complete output residuals include all
    cross-block terms. A bounded deterministic training subset proposes swaps;
    the entire search is reverted unless full calibration MSE improves.
    Heldout activations are never read. Weight outer scale is permutation
    invariant and fixed throughout; activation outer is the native unit scale.
    """
    residual, X = residual.float(), X.float()
    if (residual.ndim != 2 or X.ndim != 2 or residual.shape[1] != X.shape[1]
            or X.shape[1] % 16 or min(*residual.shape, len(X)) < 1):
        raise ValueError("Expected residual[out,in%16==0] and nonempty X[tokens,in]")
    if trials < 0 or min(search_tokens, search_outputs) < 1:
        raise ValueError("trials must be nonnegative and subset budgets positive")
    if not torch.isfinite(residual).all() or not torch.isfinite(X).all():
        raise ValueError("Inputs must be finite")
    channels = residual.shape[1]
    identity = torch.arange(channels, device=residual.device)
    order = identity.clone()
    global_scale = ((residual.abs().max() * (1. / 6)) / 448).clamp_min(1e-30)
    initial_error, initial_weight, initial_scales = _full_error(X, residual, identity, global_scale)
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randperm(len(X), generator=generator)[:search_tokens].sort().values.to(X.device)
    rows = torch.randperm(residual.shape[0], generator=generator)[:search_outputs].sort().values.to(X.device)
    x, r = X[tokens], residual[rows]
    xq = _activation(x)
    qw = initial_weight[rows].clone()
    error = xq @ qw.T - x @ r.T
    proxy_initial = float(error.square().mean())
    history = []
    groups = channels // 16
    for trial in range(trials if groups > 1 else 0):
        first = int(torch.randint(groups, (), generator=generator))
        if trial % 2 == 0:
            second = (first + 1) % groups
            i = first * 16 + int(torch.randint(12, 16, (), generator=generator))
            j = second * 16 + int(torch.randint(4, (), generator=generator))
        else:
            second = (first + 1 + int(torch.randint(groups - 1, (), generator=generator))) % groups
            i = first * 16 + int(torch.randint(16, (), generator=generator))
            j = second * 16 + int(torch.randint(16, (), generator=generator))
        positions = torch.cat((identity[first * 16:(first + 1) * 16],
                               identity[second * 16:(second + 1) * 16]))
        proposed = order[positions].clone()
        a, b = i % 16, 16 + j % 16
        proposed[a], proposed[b] = proposed[b].clone(), proposed[a].clone()
        new_xq = _activation(x[:, proposed])
        new_qw, _ = _weight(r[:, proposed], global_scale)
        delta = new_xq @ new_qw.T - xq[:, positions] @ qw[:, positions].T
        candidate = error + delta
        before, after = error.square().sum(), candidate.square().sum()
        accepted = bool(torch.isfinite(after) and after < before)
        if accepted:
            order[positions] = proposed
            xq[:, positions], qw[:, positions] = new_xq, new_qw
            error = candidate
        history.append({"trial": trial, "positions": [i, j], "accepted": accepted,
                        "proxy_mse": float(error.square().mean())})
    accepted_count = sum(item["accepted"] for item in history)
    final_error, qweight, scales = _full_error(X, residual, order, global_scale) if accepted_count else (
        initial_error, initial_weight, initial_scales)
    proposed_error = final_error
    reverted = accepted_count > 0 and not final_error < initial_error
    if reverted:
        order, qweight, scales = identity, initial_weight, initial_scales
        final_error = initial_error
    return PermutationSearchResult(order, qweight, scales, global_scale, {
        "objective": "joint_activation_and_weight_residual_output_mse",
        "lowrank_branch": "frozen; down columns follow shared permutation",
        "activation_outer": "unit", "activation_round_scale_first": False,
        "weight_scale_rule": "max/6 with E4M3 scale rounding before E2M1 encoding",
        "trials": len(history), "accepted_proxy_swaps": accepted_count,
        "search_tokens": len(tokens), "search_outputs": len(rows), "seed": seed,
        "proxy_initial_mse": proxy_initial, "proxy_final_mse": float(error.square().mean()),
        "full_initial_mse": initial_error, "full_proposed_mse": proposed_error,
        "full_final_mse": final_error, "reverted_by_full_calibration": reverted,
        "heldout_used_for_selection": False, "history": history,
    })
