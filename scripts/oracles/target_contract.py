#!/usr/bin/env python3
"""CPU-only synthetic oracles for a future paired-input NVFP4 comparison.

This does not change or invoke the frozen calibration/inference/evaluation path.
The direct enumerator is intentionally slow and bounded to small matrices.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from blackwell_quant.artifacts import compact_state, expand_state
from blackwell_quant.discrete_residual import optimize_residual_codes
from blackwell_quant.quantizer import round_e2m1

LEVELS = np.array([-6, -4, -3, -2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2, 3, 4, 6.])


def objective(q, b, target, reference, lam, row_weights=None):
    """Sum over outputs, weighted mean over calibration rows; ridge unscaled."""
    weights = np.ones(len(b)) if row_weights is None else np.asarray(row_weights)
    return float(np.sum(weights[:, None] * (b @ q.T - target)**2) / weights.sum()
                 + lam * np.sum((q - reference)**2))


def direct_sweep(initial, b, target, reference, effective, lam, row_weights=None):
    """Independent full-objective enumeration; current value wins exact ties."""
    q = initial.copy()
    for out in range(len(q)):
        for col in range(q.shape[1]):
            best = objective(q, b, target, reference, lam, row_weights)
            value = q[out, col]
            for code in LEVELS:
                candidate = q.copy()
                candidate[out, col] = code * effective[out, col]
                score = objective(candidate, b, target, reference, lam, row_weights)
                if score < best:
                    best, value = score, candidate[out, col]
            q[out, col] = value
    return q


def gram_sweep(initial, b, target, reference, effective, lam, row_weights=None):
    """Generic explicit-target coordinate update, retaining cross-column terms."""
    weights = np.ones(len(b)) if row_weights is None else np.asarray(row_weights)
    h = b.T @ (weights[:, None] * b) / weights.sum()
    g = b.T @ (weights[:, None] * target) / weights.sum()
    q = initial.copy()
    for out in range(len(q)):
        for col in range(q.shape[1]):
            candidates = LEVELS * effective[out, col]
            delta = candidates - q[out, col]
            gradient = h[col] @ q[out] - g[col, out] + lam * (q[out, col] - reference[out, col])
            changes = 2 * gradient * delta + (h[col, col] + lam) * delta**2
            pick = int(np.argmin(changes))
            if changes[pick] < 0:
                q[out, col] = candidates[pick]
    return q


def run():
    torch.set_num_threads(1)
    rng = np.random.default_rng(20261206)
    n, d, o, rank = 37, 32, 3, 2
    a = rng.normal(size=(n, d))
    z = a + .3 * rng.normal(size=a.shape)
    b = np.round(z * 4) / 4  # synthetic paired inputs, not native activation emulation
    w = rng.normal(size=(o, d)) * .4
    down = rng.normal(size=(rank, d)) * .3
    up = rng.normal(size=(o, rank)) * .3
    lowrank = up @ down
    ref = w - lowrank
    target = a @ w.T - z @ lowrank.T
    collapsed = a @ ref.T
    teacher = a @ w.T
    candidate = rng.normal(size=(o, d))
    full_error = b @ candidate.T + z @ lowrank.T - teacher
    correct_error = b @ candidate.T - target
    np.testing.assert_allclose(full_error, correct_error, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a @ w.T - a @ lowrank.T, collapsed, rtol=1e-12, atol=1e-12)
    target_gap = float(np.max(np.abs(target - collapsed)))
    assert target_gap > .01

    # A captured low-rank output is the general contract, including BF16
    # intermediate rounding. Replacing it with Z @ (up @ down).T is optional,
    # and requires numerical validation of the actual deployment arithmetic.
    zt, dt, ut = [torch.tensor(x, dtype=torch.bfloat16) for x in (z, down, up)]
    actual_lowrank = ((zt @ dt.T) @ ut.T).float().numpy().astype(np.float64)
    actual_target = teacher - actual_lowrank
    np.testing.assert_allclose(b @ candidate.T + actual_lowrank - teacher,
                               b @ candidate.T - actual_target, rtol=1e-12, atol=1e-12)
    collapsed_bf16_factors = zt.double().numpy() @ (ut.double().numpy() @ dt.double().numpy()).T
    factor_gap = float(np.max(np.abs(actual_lowrank - collapsed_bf16_factors)))
    assert factor_gap > 0

    scales = np.array([[.125, .25], [.5, .125], [.25, 0.]])
    outer = .5
    effective = np.repeat(scales * outer, 16, axis=1)
    rt = torch.tensor(ref, dtype=torch.float32)
    et = torch.tensor(effective, dtype=torch.float32)
    initial_t = round_e2m1(rt / et.clamp_min(1e-30)) * et
    initial = initial_t.double().numpy()
    lam = .07
    direct = direct_sweep(initial, b, target, ref, effective, lam)
    gram = gram_sweep(initial, b, target, ref, effective, lam)
    np.testing.assert_array_equal(gram, direct)
    assert objective(gram, b, target, ref, lam) <= objective(initial, b, target, ref, lam)
    assert np.all(gram[2, 16:] == 0)

    # Repeated calibration rows must be matched as a multiset, or equivalently
    # as explicit integer weights, rather than silently deduplicated.
    weights = rng.integers(1, 4, size=n)
    indices = np.repeat(np.arange(n), weights)
    weighted = gram_sweep(initial, b, target, ref, effective, lam, weights)
    repeated = gram_sweep(initial, b[indices], target[indices], ref, effective, lam)
    np.testing.assert_array_equal(weighted, repeated)
    np.testing.assert_allclose(objective(weighted, b, target, ref, lam, weights),
                               objective(weighted, b[indices], target[indices], ref, lam), rtol=1e-12)

    # A channel visit permutation must carry its original physical scales.
    perm = rng.permutation(d)
    inverse = np.argsort(perm)
    permuted = gram_sweep(initial[:, perm], b[:, perm], target, ref[:, perm], effective[:, perm], lam)
    restored = permuted[:, inverse]
    for j in range(d):
        assert np.all(np.any(restored[:, j, None] == effective[:, j, None] * LEVELS, axis=1))
    np.testing.assert_allclose(objective(permuted, b[:, perm], target, ref[:, perm], lam),
                               objective(restored, b, target, ref, lam), rtol=1e-12)

    # Under the old local-input assumption, the frozen I2 optimizer agrees
    # with direct full-objective enumeration. It has NOT been changed to use
    # the general target above, and no model tensors are read here.
    at = torch.tensor(a, dtype=torch.float32)
    bt = torch.tensor(b, dtype=torch.float32)
    st = torch.tensor(scales, dtype=torch.float32)
    gt = torch.tensor(outer, dtype=torch.float32)
    ridge = .1
    with torch.inference_mode():
        old = optimize_residual_codes(rt, initial_t, at, bt, st, gt, ridge=ridge, output_chunk=2)
    local_target = at.double().numpy() @ rt.double().numpy().T
    absolute_lam = old.diagnostics['ridge_absolute']
    direct_local = direct_sweep(initial, bt.double().numpy(), local_target,
                               rt.double().numpy(), effective, absolute_lam)
    np.testing.assert_array_equal(old.weight.double().numpy(), direct_local)

    # The packed artifact adapter can represent the frozen nonuniform grid,
    # including a zero-scale block; this is NOT a native CUDA GEMM check.
    packed = compact_state({'residual': torch.tensor(gram, dtype=torch.float32),
                            'scales': st, 'global_scale': gt})
    unpacked = expand_state(packed)
    assert torch.equal(unpacked['residual'], torch.tensor(gram, dtype=torch.float32))
    assert torch.equal(unpacked['scales'], st)

    # A completely unobserved, unregularized channel has a constant objective;
    # both reference solvers must retain the initial legal code on ties.
    zero_b = np.zeros((2, 1))
    tied_initial = np.array([[.5]])
    tied_ref = np.array([[.4]])
    tied_target = np.array([[1.], [2.]])
    tied_scale = np.ones((1, 1))
    for solver in (direct_sweep, gram_sweep):
        np.testing.assert_array_equal(solver(tied_initial, zero_b, tied_target, tied_ref,
                                             tied_scale, 0.), tied_initial)
    assert not torch.cuda.is_initialized()
    paths = ['scripts/oracles/target_contract.py', 'src/blackwell_quant/discrete_residual.py',
             'src/blackwell_quant/artifacts.py', 'src/blackwell_quant/quantizer.py']
    return {
        'scope': 'synthetic CPU float64/float32 numerical contracts only',
        'not_model_quality_or_native_kernel_evidence': True,
        'seed': 20261206, 'shape': {'tokens': n, 'inputs': d, 'outputs': o, 'rank': rank},
        'target': 'teacher_output - actual_student_lowrank_output (and any fixed student bias)',
        'matrix_case': 'A @ W.T - Z @ L.T, assuming exact linear arithmetic and matched bias',
        'naive_target_max_abs_gap': target_gap,
        'bf16_factor_output_max_abs_gap_from_same_factors_in_float64': factor_gap,
        'checks': {
            'complete_layer_and_correct_residual_error_equal': True,
            'A_equals_Z_reduces_to_old_target': True,
            'different_upstream_inputs_break_old_target': True,
            'captured_bf16_lowrank_output_preserves_error_identity': True,
            'explicit_target_gram_matches_direct_enumeration': True,
            'single_coordinate_sweep_nonincreasing': True,
            'duplicated_rows_equal_integer_weights': True,
            'permutation_preserves_physical_grid_and_objective': True,
            'local_input_case_matches_unchanged_I2': True,
            'zero_scale_block_stays_zero': True,
            'artifact_pack_unpack_exact_float32': True,
            'constant_objective_retains_initial_code': True,
            'cuda_uninitialized': True,
        },
        'general_target_objective': {
            'initial': objective(initial, b, target, ref, lam),
            'after_one_sweep': objective(gram, b, target, ref, lam),
        },
        'source_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/oracles/target_contract.json')
    args = parser.parse_args()
    report = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
