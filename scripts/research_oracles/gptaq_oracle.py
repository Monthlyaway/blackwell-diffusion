#!/usr/bin/env python3
"""CPU float64 mathematical probes for fixed-grid GPTAQ update semantics.

This is deliberately independent of the project runtime and calibration code.
It executes no third-party GPTAQ source and imports no GPU framework. Synthetic
paired inputs and predetermined seeds are numerical probes, not model selection.
"""
from __future__ import annotations

import os

# Set before importing NumPy; pin this process to one allowed logical CPU too.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
_affinity_before = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
if _affinity_before is not None:
    os.sched_setaffinity(0, {_affinity_before[0]})

import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys
import time

import numpy as np

LEVELS = np.array([-6, -4, -3, -2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float64)
SEEDS = tuple(range(8))
ALPHAS = (.25, 1.)
BLOCKSIZES = (1, 2, 3, 4, 8, 16, 32)
SOURCE_COMMIT = "d6bd2e41e9abc8f22a76d6ea789c450b6c143ced"


def fixture(seed: int, *, tokens: int = 64, inputs: int = 32, outputs: int = 3) -> dict:
    """Original physical groups have 16 columns and exactly represented scales."""
    assert inputs % 16 == 0
    rng = np.random.default_rng(seed)
    mixing = np.eye(inputs) + .35 * rng.standard_normal((inputs, inputs)) / np.sqrt(inputs)
    amplitudes = np.linspace(.35, 1.8, inputs)
    xref = (rng.standard_normal((tokens, inputs)) @ mixing) * amplitudes
    drift = np.eye(inputs) + .18 * rng.standard_normal((inputs, inputs)) / np.sqrt(inputs)
    xstudent = np.round((xref @ drift) / .4) * .4
    weight = rng.standard_normal((outputs, inputs)) * .8
    block_scales = np.array([[.125, .75], [.25, 1.5], [.375, 1.]], dtype=np.float64)
    assert block_scales.shape == (outputs, inputs // 16)
    outer = .75
    scales = np.repeat(block_scales * outer, 16, axis=1)
    return dict(seed=seed, xref=xref, xstudent=xstudent, weight=weight,
                block_scales=block_scales, outer=outer, scales=scales)


def prepare(f: dict, *, normalization: float = 1., percdamp: float = .03,
            dead_fill: str = "official_unit", actorder: bool = False) -> dict:
    """Explicit dead handling, then damping; normalization multiplies H and C."""
    x, ref = f["xstudent"], f["xref"]
    hraw = normalization * (x.T @ x) / len(x)
    c = normalization * ((ref - x).T @ x) / len(x)
    dead = np.diag(hraw) == 0
    h = hraw.copy()
    if dead_fill not in ("official_unit", "normalization_scaled"):
        raise ValueError(dead_fill)
    fill = 1. if dead_fill == "official_unit" else normalization
    h[dead, dead] = fill
    c[:, dead] = 0.
    weight = f["weight"].copy()
    weight[:, dead] = 0.
    order = np.argsort(-np.diag(h), kind="stable") if actorder else np.arange(h.shape[0])
    damp = float(percdamp * np.diag(h).mean())
    h += damp * np.eye(h.shape[0])
    return dict(h=h, c=c, weight=weight, scales=f["scales"].copy(), order=order,
                inverse_order=np.argsort(order), dead=dead, damp=damp,
                normalization=normalization, percdamp=percdamp, dead_fill=dead_fill,
                raw_h=hraw)


def factors(p: dict, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    order = p["order"]
    h = p["h"][np.ix_(order, order)]
    c = p["c"][np.ix_(order, order)]
    u = np.linalg.cholesky(np.linalg.inv(h)).T
    correction = alpha * (np.triu(c @ u.T, 1) @ u)
    assert np.count_nonzero(np.tril(correction)) == 0
    return u, correction


def project(values: np.ndarray, scales: np.ndarray) -> np.ndarray:
    candidates = scales[:, None] * LEVELS[None, :]
    # Deterministic lowest-code-index tie rule, shared only by fast paths.
    index = np.argmin(np.abs(candidates - values[:, None]), axis=1)
    return candidates[np.arange(len(values)), index]


def sequential_cholesky(p: dict, alpha: float) -> dict:
    u, correction = factors(p, alpha)
    order = p["order"]
    work = p["weight"][:, order].copy()
    scales = p["scales"][:, order]
    q = np.zeros_like(work)
    trace = []
    for j in range(work.shape[1]):
        before = work[:, j].copy()
        trace.append(before)
        q[:, j] = project(before, scales[:, j])
        error = (before - q[:, j]) / u[j, j]
        work[:, j:] += -np.outer(error, u[j, j:]) + np.outer(before, correction[j, j:])
    return dict(q=q[:, p["inverse_order"]], trace=np.array(trace), u=u, p=correction)


def lazy_cholesky(p: dict, alpha: float, blocksize: int, *, cache: str) -> dict:
    """Two explicitly distinct lazy algorithms, both with fixed original grids.

    official_updated_w1: tail correction uses the updated block W1.
    pre_update_cache: tail correction uses each column's saved pre-update value.
    """
    if cache not in ("official_updated_w1", "pre_update_cache"):
        raise ValueError(cache)
    u, correction = factors(p, alpha)
    order = p["order"]
    work = p["weight"][:, order].copy()
    scales = p["scales"][:, order]
    q = np.zeros_like(work)
    trace = []
    w1_vs_q = 0.
    for first in range(0, work.shape[1], blocksize):
        last = min(first + blocksize, work.shape[1])
        w1 = work[:, first:last].copy()
        errors = np.zeros_like(w1)
        before_cache = np.zeros_like(w1)
        for local, j in enumerate(range(first, last)):
            before = w1[:, local].copy()
            before_cache[:, local] = before
            trace.append(before)
            q[:, j] = project(before, scales[:, j])
            errors[:, local] = (before - q[:, j]) / u[j, j]
            w1[:, local:] += (-np.outer(errors[:, local], u[j, j:last])
                             + np.outer(before, correction[j, j:last]))
        w1_vs_q = max(w1_vs_q, float(np.max(np.abs(w1 - q[:, first:last]))))
        selected_cache = w1 if cache == "official_updated_w1" else before_cache
        work[:, last:] += (-errors @ u[first:last, last:]
                          + selected_cache @ correction[first:last, last:])
    return dict(q=q[:, p["inverse_order"]], trace=np.array(trace),
                w1_vs_q_max_abs=w1_vs_q)


def slow_direct_solve(p: dict, alpha: float) -> dict:
    """Independent reference: original indices, scalar grid search, suffix solves.

    No inverse-Cholesky or P construction. For original column j with future
    original indices S, update W_S by
      (w_j-q_j) H[j,S] inv(H[S,S]) + alpha*w_j*C[j,S] inv(H[S,S]).
    This is the sequential recurrence, not a global asymmetric optimizer.
    """
    work = p["weight"].copy()
    q = np.zeros_like(work)
    trace = []
    for step, j in enumerate(p["order"]):
        before = work[:, j].copy()
        trace.append(before)
        for output in range(work.shape[0]):
            scale = float(p["scales"][output, j])
            candidates = [scale * float(code) for code in LEVELS]
            q[output, j] = min(enumerate(candidates),
                               key=lambda kv: (abs(kv[1] - float(before[output])), kv[0]))[1]
        remaining = p["order"][step + 1:]
        if len(remaining):
            hremaining = p["h"][np.ix_(remaining, remaining)]
            rounding_coeff = np.linalg.solve(hremaining, p["h"][remaining, j])
            asym_coeff = np.linalg.solve(hremaining, p["c"][j, remaining])
            for output in range(work.shape[0]):
                for k, col in enumerate(remaining):
                    work[output, col] += ((before[output] - q[output, j]) * rounding_coeff[k]
                                          + alpha * before[output] * asym_coeff[k])
        work[:, j] = q[:, j]
    return dict(q=q, trace=np.array(trace))


def slow_lazy_direct_solve(p: dict, alpha: float, blocksize: int, *, cache: str) -> dict:
    """Independent scalar lazy reference with direct suffix linear solves.

    The official cache is represented by final q, algebraically equal to updated
    W1. Float64 W1-q roundoff is measured separately by the fast implementation.
    """
    assert cache in ("official_updated_w1", "pre_update_cache")
    order = p["order"]
    work = p["weight"].copy()
    q = np.zeros_like(work)
    trace = []
    for first in range(0, len(order), blocksize):
        last = min(first + blocksize, len(order))
        saved = []
        for step in range(first, last):
            j = order[step]
            before = work[:, j].copy()
            trace.append(before)
            for o in range(work.shape[0]):
                candidates = [float(p["scales"][o, j]) * float(code) for code in LEVELS]
                q[o, j] = min(enumerate(candidates), key=lambda kv: (abs(kv[1] - float(before[o])), kv[0]))[1]
            remaining = order[step + 1:]
            rc, ac = np.zeros(len(order)), np.zeros(len(order))
            if len(remaining):
                hs = p["h"][np.ix_(remaining, remaining)]
                rc[remaining] = np.linalg.solve(hs, p["h"][remaining, j])
                ac[remaining] = alpha * np.linalg.solve(hs, p["c"][j, remaining])
            for o in range(work.shape[0]):
                for col in order[step + 1:last]:
                    work[o, col] += (before[o] - q[o, j]) * rc[col] + before[o] * ac[col]
            work[:, j] = q[:, j]
            saved.append((j, before, rc, ac))
        for j, before, rc, ac in saved:
            selected = q[:, j] if cache == "official_updated_w1" else before
            for o in range(work.shape[0]):
                for col in order[last:]:
                    work[o, col] += (before[o] - q[o, j]) * rc[col] + selected[o] * ac[col]
    return dict(q=q, trace=np.array(trace))


def same(reference: dict, candidate: dict) -> dict:
    return dict(changed_codes=int(np.count_nonzero(reference["q"] != candidate["q"])),
                q_max_abs=float(np.max(np.abs(reference["q"] - candidate["q"]))),
                predecision_max_abs=float(np.max(np.abs(reference["trace"] - candidate["trace"]))))


def require_same(reference: dict, candidate: dict) -> dict:
    result = same(reference, candidate)
    assert result["changed_codes"] == 0, result
    assert result["predecision_max_abs"] < 2e-11, result
    return result


def metrics(f: dict, q: np.ndarray) -> dict:
    residual = f["xstudent"] @ q.T - f["xref"] @ f["weight"].T
    return dict(asymmetric_output_mse=float(np.mean(residual ** 2)),
                weight_mse=float(np.mean((q - f["weight"]) ** 2)))


def grid_violation_count(q: np.ndarray, scales: np.ndarray) -> int:
    candidates = scales[:, :, None] * LEVELS[None, None, :]
    return int(np.count_nonzero(np.min(np.abs(q[:, :, None] - candidates), axis=2) > 1e-12))


def as_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): as_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_json(v) for v in value]
    return value


def run() -> dict:
    comparisons, counterexamples, reference_checks, normalizations = [], [], [], []
    max_reference_error = 0.
    # Fixed diagnostic suite: no adaptive seed/model/data selection.
    for seed in SEEDS:
        f = fixture(seed)
        for actorder in (False, True):
            prepared = prepare(f, actorder=actorder)
            for alpha in ALPHAS:
                sequential = sequential_cholesky(prepared, alpha)
                slow = slow_direct_solve(prepared, alpha)
                check = require_same(sequential, slow)
                max_reference_error = max(max_reference_error, check["predecision_max_abs"])
                reference_checks.append(dict(seed=seed, actorder=actorder, alpha=alpha, **check))
                for blocksize in BLOCKSIZES:
                    pre = lazy_cholesky(prepared, alpha, blocksize, cache="pre_update_cache")
                    pre_check = require_same(sequential, pre)
                    official = lazy_cholesky(prepared, alpha, blocksize, cache="official_updated_w1")
                    official_slow_check = require_same(official, slow_lazy_direct_solve(
                        prepared, alpha, blocksize, cache="official_updated_w1"))
                    pre_slow_check = require_same(pre, slow_lazy_direct_solve(
                        prepared, alpha, blocksize, cache="pre_update_cache"))
                    comparison = same(sequential, official)
                    assert grid_violation_count(official["q"], f["scales"]) == 0
                    if blocksize == f["weight"].shape[1]:
                        require_same(sequential, official)
                    row = dict(seed=seed, actorder=actorder, alpha=alpha, blocksize=blocksize,
                               sequential=metrics(f, sequential["q"]),
                               official_updated_w1=metrics(f, official["q"]),
                               official_vs_sequential=comparison,
                               pre_update_cache_vs_sequential=pre_check,
                               official_vs_independent_lazy=official_slow_check,
                               precache_vs_independent_lazy=pre_slow_check,
                               w1_vs_q_max_abs=official["w1_vs_q_max_abs"])
                    comparisons.append(row)
                    # Retain the first actual mismatch per alpha, with full tensors.
                    if comparison["changed_codes"] and not any(c["alpha"] == alpha for c in counterexamples):
                        counterexamples.append(dict(alpha=alpha, actorder=actorder, blocksize=blocksize,
                            fixture=f, prepared=prepared, sequential_q=sequential["q"],
                            sequential_predecision=sequential["trace"], official_q=official["q"],
                            official_predecision=official["trace"], pre_update_cache_q=pre["q"],
                            slow_reference_q=slow["q"], summary=row))

    # C=0 must reduce every implementation to the separately solved GPTQ path.
    zero_error = []
    for seed in (0, 3):
        f = fixture(seed)
        f["xref"] = f["xstudent"].copy()
        for actorder in (False, True):
            prepared = prepare(f, actorder=actorder)
            assert np.count_nonzero(prepared["c"]) == 0
            gptq = slow_direct_solve(prepared, 0.)
            for alpha in ALPHAS:
                sequential = sequential_cholesky(prepared, alpha)
                require_same(gptq, sequential)
                assert np.count_nonzero(sequential["p"]) == 0
                for blocksize in BLOCKSIZES:
                    for cache in ("official_updated_w1", "pre_update_cache"):
                        check = require_same(gptq, lazy_cholesky(prepared, alpha, blocksize, cache=cache))
                        zero_error.append(dict(seed=seed, actorder=actorder, alpha=alpha,
                                               blocksize=blocksize, cache=cache, **check))

    # Without dead entries, H/C and damping scale together; alpha remains free.
    for seed in (0, 3):
        f = fixture(seed)
        for alpha in ALPHAS:
            base_p = prepare(f, actorder=True)
            base = sequential_cholesky(base_p, alpha)
            for scale in (.03125, 17.):
                scaled_p = prepare(f, normalization=scale, actorder=True)
                scaled = sequential_cholesky(scaled_p, alpha)
                check = require_same(base, scaled)
                assert np.allclose(base["p"], scaled["p"], atol=2e-12, rtol=2e-12)
                assert np.allclose(base["u"], scaled["u"] * np.sqrt(scale), atol=2e-12, rtol=2e-12)
                assert abs(scaled_p["damp"] / base_p["damp"] - scale) < 1e-12
                normalizations.append(dict(seed=seed, alpha=alpha, scale=scale, **check,
                    p_max_abs=float(np.max(np.abs(base["p"] - scaled["p"]))),
                    lazy_checks=[dict(blocksize=b, cache=c, **require_same(
                        lazy_cholesky(base_p, alpha, b, cache=c),
                        lazy_cholesky(scaled_p, alpha, b, cache=c)))
                        for b in BLOCKSIZES for c in ("official_updated_w1", "pre_update_cache")]))

    # Act-order is a traversal change, not permission to reassign original grids.
    f = fixture(0)
    prepared = prepare(f, actorder=True)
    correct = sequential_cholesky(prepared, 1.)
    require_same(correct, slow_direct_solve(prepared, 1.))
    wrong = dict(prepared)
    # Fast path permutes scales again; this cancels that mapping intentionally.
    wrong["scales"] = prepared["scales"][:, prepared["inverse_order"]]
    wrong_result = sequential_cholesky(wrong, 1.)
    violations = grid_violation_count(wrong_result["q"], f["scales"])
    assert violations > 0
    grid_check = dict(seed=0, order=prepared["order"], original_scales=f["scales"],
        correct_q=correct["q"], intentionally_wrong_mapping_q=wrong_result["q"],
        correct_original_grid_violations=grid_violation_count(correct["q"], f["scales"]),
        intentionally_wrong_original_grid_violations=violations)

    # Dead-column policy is explicit, and the official unit fill is not homogeneous.
    dead_fixture = fixture(0)
    dead_fixture["xstudent"][:, 5] = 0.
    dead_records = []
    for actorder in (False, True):
        for alpha in ALPHAS:
            base_p = prepare(dead_fixture, actorder=actorder, percdamp=.15)
            base = sequential_cholesky(base_p, alpha)
            require_same(base, slow_direct_solve(base_p, alpha))
            assert base_p["dead"].tolist() == [i == 5 for i in range(32)]
            assert np.count_nonzero(base["q"][:, 5]) == 0
            dead_lazy_checks = []
            for blocksize in BLOCKSIZES:
                for cache in ("official_updated_w1", "pre_update_cache"):
                    fast = lazy_cholesky(base_p, alpha, blocksize, cache=cache)
                    check = require_same(fast, slow_lazy_direct_solve(base_p, alpha, blocksize, cache=cache))
                    assert np.count_nonzero(fast["q"][:, 5]) == 0
                    assert grid_violation_count(fast["q"], dead_fixture["scales"]) == 0
                    dead_lazy_checks.append(dict(blocksize=blocksize, cache=cache, **check))
            for scale in (.01, 100.):
                homogeneous_p = prepare(dead_fixture, normalization=scale, percdamp=.15,
                                        dead_fill="normalization_scaled", actorder=actorder)
                homogeneous = sequential_cholesky(homogeneous_p, alpha)
                require_same(base, homogeneous)
                official_p = prepare(dead_fixture, normalization=scale, percdamp=.15, actorder=actorder)
                official = sequential_cholesky(official_p, alpha)
                same_order = bool(np.array_equal(base_p["order"], official_p["order"]))
                official_comparison = same(base, official)
                if not same_order:
                    official_comparison["predecision_max_abs"] = None
                # A unit dead fill can also change act-order as normalization varies.
                dead_records.append(dict(alpha=alpha, scale=scale, actorder=actorder,
                    base_order=base_p["order"], official_order=official_p["order"],
                    homogeneous_order=homogeneous_p["order"], same_order=same_order,
                    predecision_comparison_valid=same_order, independent_lazy_checks=dead_lazy_checks,
                    homogeneous_vs_base=same(base, homogeneous), official_vs_base=official_comparison,
                    base_q=base["q"], official_q=official["q"], homogeneous_q=homogeneous["q"],
                    base_damp=base_p["damp"], official_damp=official_p["damp"],
                    homogeneous_damp=homogeneous_p["damp"]))
    assert any(r["official_vs_base"]["changed_codes"] for r in dead_records)

    all_zero = fixture(1)
    all_zero["xstudent"][:] = 0.
    all_zero["xref"][:] = 0.
    pzero = prepare(all_zero)
    qzero = sequential_cholesky(pzero, 1.)
    assert pzero["dead"].all() and np.count_nonzero(qzero["q"]) == 0
    require_same(qzero, slow_direct_solve(pzero, 1.))
    zero_grid = fixture(1)
    zero_grid["scales"][:, :16] = 0.
    zero_grid["block_scales"][:, 0] = 0.
    pgrid = prepare(zero_grid, actorder=True)
    qgrid = sequential_cholesky(pgrid, 1.)
    require_same(qgrid, slow_direct_solve(pgrid, 1.))
    assert np.count_nonzero(qgrid["q"][:, :16]) == 0
    assert grid_violation_count(qgrid["q"], zero_grid["scales"]) == 0

    summary = []
    for alpha in ALPHAS:
        rows = [r for r in comparisons if r["alpha"] == alpha]
        deltas = [r["official_updated_w1"]["asymmetric_output_mse"] - r["sequential"]["asymmetric_output_mse"] for r in rows]
        summary.append(dict(alpha=alpha, comparisons=len(rows),
            cases_with_different_codes=sum(r["official_vs_sequential"]["changed_codes"] > 0 for r in rows),
            max_changed_codes=max(r["official_vs_sequential"]["changed_codes"] for r in rows),
            official_mse_lower=sum(d < -1e-12 for d in deltas),
            official_mse_higher=sum(d > 1e-12 for d in deltas),
            official_mse_equal=sum(abs(d) <= 1e-12 for d in deltas),
            mse_delta_min=min(deltas), mse_delta_max=max(deltas)))
    assert len(counterexamples) == len(ALPHAS)
    return dict(schema_version=1, source_commit=SOURCE_COMMIT,
        scope="Deterministic synthetic NumPy float64 mathematical oracle; no GPU/native/model-quality equivalence",
        fixture_protocol=dict(seeds=SEEDS, shape=[64, 32], outputs=3, alphas=ALPHAS,
            blocksizes=BLOCKSIZES, actorder=[False, True], physical_scale_group=16,
            grid="15 distinct E2M1 numerical levels times fixed per-output original-block scale and outer .75",
            inputs="Synthetic correlated floating reference plus drift and uniform rounded student values; not native NVFP4 activations",
            tie_break="lowest code index; stable original index for equal act-order diagonal",
            dtype="float64", selection="all predetermined cases retained; first mismatch per alpha additionally stores full tensors"),
        independent_reference="Original-index scalar candidate enumeration and fresh solves of each remaining H principal block; no Cholesky or P reuse",
        check_counts=dict(sequential_vs_independent=len(reference_checks),
            each_lazy_variant_vs_independent=len(comparisons),
            precache_vs_sequential=len(comparisons), no_activation_error=len(zero_error),
            homogeneous_normalization_sequential=len(normalizations),
            homogeneous_normalization_lazy=sum(len(r["lazy_checks"]) for r in normalizations),
            dead_normalization=len(dead_records)),
        summary=summary, max_independent_predecision_error=max_reference_error,
        reference_checks=reference_checks, comparisons=comparisons,
        retained_counterexamples=counterexamples, no_activation_error_gptq_checks=zero_error,
        homogeneous_normalization_checks=normalizations, actorder_grid_check=grid_check,
        dead_channel_checks=dict(fixture=dead_fixture, normalized_fill_comparisons=dead_records,
            all_zero_inputs_q=qzero["q"], all_zero_inputs_finite=bool(np.isfinite(qzero["q"]).all()),
            zero_grid_first_block_q=qgrid["q"][:, :16],
            interpretation="Unit dead-diagonal replacement breaks homogeneous statistics scaling; scaled fill restores it, including order. Both are explicit policies, not evidence of model quality."),
        boundaries=["Official means update/cache semantics transcribed from pinned source, not execution of official PyTorch code.",
                    "No native NVFP4 bit packing, E4M3 conversion, float32/float16 rounding, or GPU kernel tested.",
                    "Sequential GPTAQ here is its efficient recurrence, not the exact global asymmetric discrete optimum.",
                    "Damping is not interpreted as I2 fixed-center ridge.",
                    "Synthetic MSE signs are counterexamples to equivalence, not rankings for real models.",
                    "Shared-H sibling alias behavior from source review is outside this per-layer oracle."])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/research_oracles/gptaq_oracle.json"))
    args = parser.parse_args()
    started = time.perf_counter()
    result = run()
    result["numerical_payload_sha256"] = hashlib.sha256(
        json.dumps(as_json(result), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    result["execution"] = dict(python=sys.version, numpy=np.__version__, platform=platform.platform(),
        cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
        thread_environment={k: os.environ[k] for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")},
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seconds=time.perf_counter() - started)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(as_json(result), indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(output=str(args.output), summary=result["summary"],
                         reference_error=result["max_independent_predecision_error"],
                         seconds=result["execution"]["seconds"]), indent=2))


if __name__ == "__main__":
    main()
