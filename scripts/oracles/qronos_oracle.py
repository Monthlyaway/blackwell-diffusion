#!/usr/bin/env python3
"""Independent, tiny CPU Qronos oracle; no model or repository code is imported.

Paper equations (3)--(16) use no ridge. ``first_ridge=0, tail_ridge>0``
models the pinned source's distinct first-coordinate/tail objectives in clean
float64. Equal positive ridges are an explicitly labelled mathematical extension.
The BF16 experiment isolates weight writeback, not bitwise Brevitas execution.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import platform
import sys

import numpy as np

LEVELS = np.array([-6., -4., -3., -2., -1.5, -1., -.5, 0.,
                   .5, 1., 1.5, 2., 3., 4., 6.], dtype=np.float64)
EVEN_CODE = np.array([False, True, False, True, False, True, False, True,
                      False, True, False, True, False, True, False])
ROOT = Path(__file__).resolve().parents[2]
SEED = 20261206


def project(value, scales):
    """Coordinate-specific E2M1 values, magnitude-code-even exact ties.

    These scales are supplied and fixed; this is neither block16 metadata nor
    native packed NVFP4. Powers-of-two scales keep test grid values exact.
    """
    value, scales = np.broadcast_arrays(value, scales)
    grid = scales[..., None] * LEVELS
    distances = np.abs(grid - value[..., None])
    tied = distances == distances.min(axis=-1, keepdims=True)
    even = tied & EVEN_CODE
    chosen = np.where(even.any(axis=-1, keepdims=True), even, tied)
    return np.take_along_axis(grid, chosen.argmax(axis=-1)[..., None], -1)[..., 0]


def bf16_write(value):
    """Finite float32->BF16 RNE->float64; independently checked with CPU Torch."""
    f32 = np.asarray(value, dtype=np.float32)
    if not np.isfinite(f32).all():
        raise ValueError("BF16 ablation only accepts finite bounded values")
    bits = f32.view(np.uint32)
    bits = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return bits.view(np.float32).astype(np.float64)


def objective(B, target, state, reference, ridge):
    data = float(np.square(B @ state - target).sum())
    penalty = float(ridge * np.square(state - reference).sum())
    return {"data_sse": data, "reference_ridge": penalty, "total": data + penalty}


def record(trace, B, target, state, reference, ridge, coordinate, stage):
    trace.append({"coordinate": coordinate, "stage": stage,
                  "state": state.tolist(),
                  **objective(B, target, state, reference, ridge)})


def conditional_lstsq(B, target, reference, prefix, first, ridge):
    """Independent augmented least squares, never inverse/normal equations."""
    design = B[:, first:]
    rhs = target - B[:, :first] @ prefix
    if not design.shape[1]:
        return np.empty((0, reference.shape[1]))
    if ridge:
        design = np.vstack((design, np.sqrt(ridge) * np.eye(design.shape[1])))
        rhs = np.vstack((rhs, np.sqrt(ridge) * reference[first:]))
    return np.linalg.lstsq(design, rhs, rcond=None)[0]


def direct_greedy(B, target, reference, scales, first_ridge=0., tail_ridge=0.):
    """Enumerate each scalar code, then solve the full continuous tail afresh."""
    state = reference.copy()
    trace = []
    record(trace, B, target, state, reference, tail_ridge, -1, "initial")
    for t in range(len(state)):
        ridge = first_ridge if t == 0 else tail_ridge
        for out in range(state.shape[1]):
            scores = []
            for level in LEVELS:
                candidate = state[:, out:out+1].copy()
                candidate[t, 0] = scales[t, out] * level
                scores.append(objective(B, target[:, out:out+1], candidate,
                                        reference[:, out:out+1], ridge)["total"])
            scores = np.asarray(scores)
            # Generic tests avoid projection boundaries; an exact tie follows
            # the same magnitude-code-even convention as the fast projection.
            tied = scores == scores.min()
            choice = tied & EVEN_CODE if np.any(tied & EVEN_CODE) else tied
            state[t, out] = scales[t, out] * LEVELS[np.flatnonzero(choice)[0]]
        record(trace, B, target, state, reference, tail_ridge, t, "after_round")
        if t + 1 < len(state):
            state[t+1:] = conditional_lstsq(B, target, reference, state[:t+1],
                                           t + 1, tail_ridge)
        record(trace, B, target, state, reference, tail_ridge, t, "after_tail")
    return state, trace


def qronos_fast(B, target, reference, scales, first_ridge=0., tail_ridge=0.,
                writeback=False):
    """Special first code, Schur tail solve, then upper-Cholesky diffusion.

    ``writeback`` rounds first argument and solved/updated tails to BF16. It
    intentionally retains exact grid codes for completed coordinates and uses
    float64 moments; therefore it is a controlled writeback ablation, NOT a
    bitwise simulation of the source's float32/BF16/blockwise arithmetic.
    """
    d, outputs = reference.shape
    H, cross = B.T @ B, B.T @ target
    K = H + tail_ridge * np.eye(d)
    if not tail_ridge and np.linalg.matrix_rank(B) < d:
        raise np.linalg.LinAlgError("Undamped inverse requires full column rank")
    inv = np.linalg.solve(K, np.eye(d))
    inv = (inv + inv.T) / 2
    tail_inv = inv[1:, 1:] - np.outer(inv[1:, 0], inv[0, 1:]) / inv[0, 0]
    exact_tail_inv = np.linalg.solve(K[1:, 1:], np.eye(d-1))
    schur_error = float(np.max(np.abs(tail_inv - exact_tail_inv), initial=0.))
    state = reference.copy()
    trace, step_checks = [], []
    record(trace, B, target, state, reference, tail_ridge, -1, "initial")
    denominator = H[0, 0] + first_ridge
    if denominator == 0:
        raise ValueError("Special first coordinate is dead and unregularized")
    first_arg = (cross[0] - H[0, 1:] @ state[1:] +
                 first_ridge * reference[0]) / denominator
    used_arg = bf16_write(first_arg) if writeback else first_arg
    state[0] = project(used_arg, scales[0])
    record(trace, B, target, state, reference, tail_ridge, 0, "after_round")
    if d > 1:
        rhs = cross[1:] + tail_ridge * reference[1:] - H[1:, :1] @ state[:1]
        state[1:] = tail_inv @ rhs
        if writeback:
            state[1:] = bf16_write(state[1:])
    record(trace, B, target, state, reference, tail_ridge, 0, "after_tail")
    step_checks.append({"coordinate": 0, "tail_vs_augmented_lstsq_max_abs":
                        float(np.max(np.abs(state[1:] - conditional_lstsq(
                            B, target, reference, state[:1], 1, tail_ridge)), initial=0.))})
    U = np.linalg.cholesky((tail_inv + tail_inv.T) / 2).T if d > 1 else np.empty((0, 0))
    for t in range(1, d):
        old = state[t].copy()
        state[t] = project(old, scales[t])
        record(trace, B, target, state, reference, tail_ridge, t, "after_round")
        k = t - 1
        delta = -U[k, k+1:, None] * ((old - state[t]) / U[k, k])[None, :]
        design = B[:, t+1:]
        rhs = B[:, t:t+1] @ (old - state[t])[None, :]
        if tail_ridge:
            design = np.vstack((design, np.sqrt(tail_ridge) * np.eye(d-t-1)))
            rhs = np.vstack((rhs, np.zeros((d-t-1, outputs))))
        oracle_delta = (np.linalg.lstsq(design, rhs, rcond=None)[0]
                        if d-t-1 else np.empty((0, outputs)))
        state[t+1:] += delta
        if writeback:
            state[t+1:] = bf16_write(state[t+1:])
        fresh = conditional_lstsq(B, target, reference, state[:t+1], t+1, tail_ridge)
        step_checks.append({"coordinate": t,
                            "one_step_delta_vs_lstsq_max_abs": float(np.max(
                                np.abs(delta - oracle_delta), initial=0.)),
                            "tail_vs_augmented_lstsq_max_abs": float(np.max(
                                np.abs(state[t+1:] - fresh), initial=0.))})
        record(trace, B, target, state, reference, tail_ridge, t, "after_tail")
    return state, trace, {"first_arg": first_arg.tolist(), "used_first_arg": used_arg.tolist(),
                          "schur_tail_inverse_max_abs_error": schur_error,
                          "steps": step_checks}


def gptq_reference(B, reference, scales, ridge):
    """Independent GPTQ start: nearest first coordinate, no asymmetric solve."""
    H = B.T @ B + ridge * np.eye(B.shape[1])
    inverse = np.linalg.solve(H, np.eye(len(H)))
    U = np.linalg.cholesky((inverse + inverse.T) / 2).T
    state = reference.copy()
    for t in range(len(state)):
        old = state[t].copy()
        state[t] = project(old, scales[t])
        state[t+1:] -= U[t, t+1:, None] * ((old-state[t]) / U[t, t])[None, :]
    return state


def exact_grid_minimum(B, target, reference, scales, ridge):
    assert reference.shape[1] == 1 and len(reference) <= 3
    candidates = np.asarray(list(itertools.product(LEVELS, repeat=len(reference)))).T
    candidates *= scales[:, :1]
    scores = np.square(B @ candidates - target).sum(axis=0)
    scores += ridge * np.square(candidates - reference).sum(axis=0)
    index = int(scores.argmin())
    return candidates[:, index:index+1], float(scores[index]), candidates.shape[1]


def run_case(name, B, target, reference, scales, first_ridge, tail_ridge,
             require_agreement=True):
    direct, direct_trace = direct_greedy(B, target, reference, scales,
                                         first_ridge, tail_ridge)
    fast, fast_trace, diagnostics = qronos_fast(B, target, reference, scales,
                                               first_ridge, tail_ridge)
    max_state_error = max(float(np.max(np.abs(np.array(a["state"])-np.array(b["state"]))))
                          for a, b in zip(direct_trace, fast_trace))
    agreement = bool(np.allclose([x["state"] for x in direct_trace],
                                [x["state"] for x in fast_trace], rtol=2e-8, atol=2e-9))
    legal = bool(np.array_equal(project(fast, scales), fast))
    if require_agreement:
        assert agreement, (name, max_state_error)
        assert diagnostics["schur_tail_inverse_max_abs_error"] < 2e-8, (name, diagnostics)
        for step in diagnostics["steps"]:
            assert step["tail_vs_augmented_lstsq_max_abs"] < 2e-8, (name, step)
            if "one_step_delta_vs_lstsq_max_abs" in step:
                assert step["one_step_delta_vs_lstsq_max_abs"] < 2e-8, (name, step)
        assert diagnostics["schur_tail_inverse_max_abs_error"] < 2e-8, name
        for step in diagnostics["steps"]:
            assert step["tail_vs_augmented_lstsq_max_abs"] < 2e-8, (name, step)
            assert step.get("one_step_delta_vs_lstsq_max_abs", 0.) < 2e-8, (name, step)
    assert legal
    tail_increases = []
    round_increases = []
    for t in range(len(reference)):
        before, rounded, after = fast_trace[2*t:2*t+3]
        if after["total"] > rounded["total"] + 1e-8 * max(1., rounded["total"]):
            tail_increases.append(t)
        if rounded["total"] > before["total"] + 1e-10:
            round_increases.append(t)
    if require_agreement:
        assert not tail_increases, (name, tail_increases)
    return {"name": name, "A_is_implicit_through_target": True,
            "B": B.tolist(), "target": target.tolist(), "reference": reference.tolist(),
            "scales": scales.tolist(), "first_ridge": first_ridge, "tail_ridge": tail_ridge,
            "condition_B": float(np.linalg.cond(B)),
            "condition_regularized_gram": float(np.linalg.cond(B.T @ B + tail_ridge*np.eye(B.shape[1]))),
            "agreement_required": require_agreement, "trajectory_agreement": agreement,
            "trajectory_max_abs_error": max_state_error, "legal_codes": legal,
            "tail_objective_increases": tail_increases,
            "quantization_objective_increases": round_increases,
            "fast_final": fast.tolist(), "direct_final": direct.tolist(),
            "fast_trace": fast_trace, "direct_trace": direct_trace, "diagnostics": diagnostics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"results/oracles/qronos_cpu.json")
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    n, d, outputs = 24, 5, 2
    A = rng.normal(size=(n, d))
    B = A + .3*rng.normal(size=(n, d))
    W = rng.normal(size=(d, outputs))
    scales = np.power(2., rng.integers(-3, 1, size=(d, outputs)))
    cases = []
    cases.append(run_case("paper_unregularized", B, A@W, W, scales, 0., 0.))
    ridge = .03 * np.linalg.eigvalsh(B.T@B)[-1]
    cases.append(run_case("source_semantics_float64", B, A@W, W, scales, 0., ridge))
    cases.append(run_case("uniform_ridge_extension", B, A@W, W, scales, ridge, ridge))
    correlated = B.copy()
    correlated[:, 1] = .98*correlated[:, 0] + .1*rng.normal(size=n)
    cases.append(run_case("correlated_unregularized", correlated, A@W, W, scales, 0., 0.))
    ill = B.copy()
    ill[:, 1] = ill[:, 0] + 1e-5*rng.normal(size=n)
    cases.append(run_case("ill_conditioned_undamped_diagnostic", ill, A@W, W,
                          scales, 0., 0., require_agreement=False))
    cases.append(run_case("ill_conditioned_spectral_damping", ill, A@W, W, scales,
                          0., .01*np.linalg.eigvalsh(ill.T@ill)[-1]))
    singular = B.copy()
    singular[:, 1] = singular[:, 0]
    rejected = None
    try:
        qronos_fast(singular, A@W, W, scales)
    except np.linalg.LinAlgError as exc:
        rejected = str(exc)
    assert rejected is not None
    rank_direct, rank_trace = direct_greedy(singular, A@W, W, scales)
    cases.append(run_case("rank_deficient_with_damping", singular, A@W, W, scales,
                          0., .01*np.linalg.eigvalsh(singular.T@singular)[-1]))
    arbitrary_target = rng.normal(size=(n, outputs))
    cases.append(run_case("general_target", B, arbitrary_target, W, scales, ridge, ridge))
    permutation = np.argsort(-np.diag(B.T@B))
    cases.append(run_case("fixed_grid_act_order", B[:, permutation], A@W,
                          W[permutation], scales[permutation], 0., ridge))

    gptq_tests = []
    for damping in (0., ridge):
        q, trace, _ = qronos_fast(B, B@W, W, scales, 0., damping)
        g = gptq_reference(B, W, scales, damping)
        assert np.array_equal(q, g)
        gptq_tests.append({"ridge": damping, "same_codes": True,
                           "max_abs_error": float(np.max(np.abs(q-g))), "q": q.tolist()})

    # Explicit first-ridge distinction: first source step is NOT uniform ridge.
    one_B, one_T, one_W, one_s = [np.array([[x]]) for x in (1., 1.1, .2, .25)]
    source_q, _, _ = qronos_fast(one_B, one_T, one_W, one_s, 0., 10.)
    uniform_q, _, _ = qronos_fast(one_B, one_T, one_W, one_s, 10., 10.)
    assert not np.array_equal(source_q, uniform_q)

    brute_trials, gap_witness = [], None
    for trial in range(12):
        b = rng.normal(size=(8, 3))
        a = b + .5*rng.normal(size=(8, 3))
        w = rng.normal(size=(3, 1))
        s = np.array([[.25], [.5], [.25]])
        t = a@w
        q, _, _ = qronos_fast(b, t, w, s)
        opt, optimum, count = exact_grid_minimum(b, t, w, s, 0.)
        value = objective(b, t, q, w, 0.)["total"]
        gap = value-optimum
        assert gap >= -1e-9
        brute_trials.append({"trial": trial, "enumerated_candidates": count,
                             "qronos_sse": value, "optimum_sse": optimum, "gap": gap})
        if gap > 1e-8 and gap_witness is None:
            gap_witness = {**brute_trials[-1], "B": b.tolist(), "target": t.tolist(),
                           "reference": w.tolist(), "scales": s.tolist(),
                           "qronos": q.tolist(), "global_optimum": opt.tolist()}
    assert gap_witness is not None, "Expected a bounded-search nonoptimality witness"

    # A separate, deliberately bounded writeback sensitivity diagnostic.
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    samples = np.concatenate((rng.normal(size=64), [.7499, .7501, -.7499, -.7501]))
    torch_bf = torch.from_numpy(samples.astype(np.float32)).to(torch.bfloat16).float().numpy()
    assert np.array_equal(bf16_write(samples), torch_bf.astype(np.float64))
    rounded_W = bf16_write(W)
    full_q, full_trace, full_diag = qronos_fast(B, A@rounded_W, rounded_W, scales, 0., ridge)
    bf_q, bf_trace, bf_diag = qronos_fast(B, A@rounded_W, rounded_W, scales, 0., ridge,
                                        writeback=True)
    boundary_B, boundary_T = np.array([[1.]]), np.array([[.7499]])
    boundary_W, boundary_s = np.array([[.5]]), np.array([[1.]])
    exact_q, _, exact_diag = qronos_fast(boundary_B, boundary_T, boundary_W, boundary_s)
    cast_q, _, cast_diag = qronos_fast(boundary_B, boundary_T, boundary_W, boundary_s,
                                     writeback=True)
    assert not np.array_equal(exact_q, cast_q)

    # Generic residual target includes the deployed low-rank branch's actual input.
    Z = A + .2*rng.normal(size=A.shape)
    L = rng.normal(size=(d, 1)) @ rng.normal(size=(1, outputs))
    R = W - L
    Q = project(R, scales)
    residual_target = A@W-Z@L
    whole_error = B@Q+Z@L-A@W
    residual_error = B@Q-residual_target
    correct_error = float(np.max(np.abs(whole_error-residual_error)))
    wrong_target_gap = float(np.linalg.norm(residual_target-A@R))
    matched_input_gap = float(np.max(np.abs((A@W-A@L)-A@R)))
    assert correct_error < 1e-12 and matched_input_gap < 1e-12 and wrong_target_gap > 1e-5
    cases.append(run_case("upstream_lowrank_general_target", B, residual_target, R,
                          scales, ridge, ridge))

    # Damping definitions must be compared as absolute coefficients, not names.
    H = B.T@B
    spectral, mean_diagonal = float(np.linalg.eigvalsh(H)[-1]), float(np.diag(H).mean())
    power_vector = np.random.default_rng(SEED+1).random(d)
    for _ in range(30):
        power_vector = H@power_vector
        power_vector /= np.linalg.norm(power_vector)+1e-12
    estimate = float(power_vector@H@power_vector)

    def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
    paper = ROOT/"papers/followup_20261206/asymmetric/qronos.pdf"
    source = ROOT/"papers/followup_20261206/asymmetric/qronos_repository/src/brevitas/graph/qronos.py"
    result = {
        "schema_version": 1, "seed": SEED, "dtype": "float64",
        "status": "all_declared_acceptance_checks_passed",
        "environment": {"python": sys.version, "numpy": np.__version__, "torch": torch.__version__,
                        "platform": platform.platform(), "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                        "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
                        "thread_env": {k:os.environ[k] for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")}},
        "provenance": {"script_sha256": sha(Path(__file__)), "paper_sha256": sha(paper),
                       "source_sha256": sha(source), "source_commit": "fa88103f1f2b7d04aac3eedc66a274dcfda1c1fa",
                       "visually_read_pdf_pages": [4, 5, 14], "paper_equations": [3,4,5,6,7,8,9,10,13,14,15,16]},
        "scope": {"models_loaded": False, "real_activations_loaded": False, "gpu_used": False,
                  "third_party_project_executed": False, "native_encoding_validated": False,
                  "grid": "15 distinct signed E2M1 numbers times fixed coordinate scales; exact ties prefer even magnitude-code index",
                  "normalization": "unnormalized SSE; both H and target cross use token sums",
                  "source_semantics": "first ridge=0; tail ridge>0; original-reference-centered tail; clean float64 adaptation",
                  "initial_continuous_state_equals_reference": True,
                  "writeback_ablation": "float64 moments + BF16 first argument/tail assignments; exact projected past codes retained; not bitwise source clone"},
        "cases": cases, "A_equals_B_gptq": gptq_tests,
        "rank_deficient_undamped": {"fast_rejected": rejected, "direct_lstsq_exists": True,
                                    "direct_final": rank_direct.tolist(), "direct_trace": rank_trace},
        "first_ridge_counterexample": {"B": [[1.]], "target": [[1.1]], "reference": [[.2]],
                                       "scale": [[.25]], "tail_ridge": 10.,
                                       "source_first_zero": source_q.tolist(), "uniform_first_ten": uniform_q.tolist()},
        "global_optimum_diagnostic": {"trials": brute_trials, "first_positive_gap_witness": gap_witness},
        "bf16": {"emulator_matches_cpu_torch": True, "sample_count": len(samples),
                 "generic_changed_final_codes": int(np.count_nonzero(full_q!=bf_q)),
                 "float64_final": full_q.tolist(), "writeback_final": bf_q.tolist(),
                 "float64_trace": full_trace, "writeback_trace": bf_trace,
                 "float64_diagnostics": full_diag, "writeback_diagnostics": bf_diag,
                 "boundary": {"target": .7499, "scale": 1., "reference": .5,
                              "float64_q": exact_q.tolist(), "bf16_q": cast_q.tolist(),
                              "float64_first_arg": exact_diag["first_arg"], "bf16_used_arg": cast_diag["used_first_arg"],
                              "float64_sse": objective(boundary_B,boundary_T,exact_q,boundary_W,0.)["total"],
                              "bf16_sse": objective(boundary_B,boundary_T,cast_q,boundary_W,0.)["total"]}},
        "lowrank_target": {"correct_identity_max_abs_error": correct_error,
                           "wrong_AR_target_frobenius_gap": wrong_target_gap,
                           "Z_equals_A_cancellation_max_abs_error": matched_input_gap},
        "damping": {"exact_spectral_value": spectral, "mean_diagonal": mean_diagonal,
                    "power_iteration_seed": SEED+1, "power_iteration_steps": 30,
                    "power_iteration_estimate": estimate,
                    "spectral_to_mean_ratio": spectral/mean_diagonal,
                    "note": "Each case records absolute ridge; spectral estimate is not assumed exact."},
        "limitations": ["small synthetic cases only", "no generated-image quality evidence",
                        "no native packing/kernel equivalence", "no global monotonicity claim",
                        "ill-conditioned undamped case is diagnostic, not an asserted numerical equivalence",
                        "MagR/preprocessed mutable weights differing from weight_orig are not tested",
                        "source block scheduling and float32 factor arithmetic are not reproduced"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"output": str(args.output), "cases": len(cases),
                      "required_trajectory_checks_passed": sum(c["agreement_required"] and c["trajectory_agreement"] for c in cases),
                      "ill_conditioned_diagnostic_error": cases[4]["trajectory_max_abs_error"],
                      "nonoptimality_gap": gap_witness["gap"],
                      "bf16_boundary_changes_code": True, "status": result["status"]}, indent=2))


if __name__ == "__main__":
    main()
