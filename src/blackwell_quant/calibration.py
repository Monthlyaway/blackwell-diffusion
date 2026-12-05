"""Calibration experiments with torch Linear weights in [out_features, in_features].

All optimization uses float32. These are calibration routines, not inference kernels.
The supplied weight quantizer must return dequantized weights with the same shape.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


Tensor = torch.Tensor
Quantizer = Callable[[Tensor], Tensor]


def _inputs(W: Tensor, X: Tensor | None, Xq: Tensor | None) -> tuple[Tensor, Tensor | None, Tensor | None]:
    if W.ndim != 2 or not W.is_floating_point():
        raise ValueError("W must be a floating [out, in] matrix")
    if X is not None and (X.ndim != 2 or X.shape[1] != W.shape[1] or X.shape[0] == 0):
        raise ValueError("X must be a nonempty [tokens, in] matrix")
    if Xq is not None and (X is None or Xq.shape != X.shape):
        raise ValueError("Xq must have exactly the shape of X")
    tensors = [v for v in (W, X, Xq) if v is not None]
    if any(v.device != W.device for v in tensors):
        raise ValueError("Weights and calibration inputs must share a device")
    if any(not torch.isfinite(v).all().item() for v in tensors):
        raise ValueError("Calibration inputs must be finite")
    return W.float(), None if X is None else X.float(), None if Xq is None else Xq.float()


def _covariance(Z: Tensor, token_chunk: int = 1024) -> Tensor:
    H = torch.zeros((Z.shape[1], Z.shape[1]), dtype=torch.float32, device=Z.device)
    for z in Z.split(token_chunk):
        H.addmm_(z.T, z, beta=1.0, alpha=1.0 / Z.shape[0])
    return H


def _positive_cholesky(H: Tensor, ridge: float) -> tuple[Tensor, float]:
    """Use relative diagonal-mean ridge, adding numerical jitter only if required."""
    if ridge < 0:
        raise ValueError("ridge must be nonnegative")
    scale = max(float(H.diagonal().mean()), torch.finfo(torch.float32).tiny)
    eps = max(ridge * scale, torch.finfo(torch.float32).eps * scale)
    eye = torch.eye(H.shape[0], device=H.device, dtype=H.dtype)
    for _ in range(8):
        factor, info = torch.linalg.cholesky_ex(H + eps * eye)
        if int(info.max()) == 0:
            return factor, eps
        eps *= 10
    raise RuntimeError("Covariance could not be made positive definite with finite ridge")


def _moment(
    X: Tensor,
    Xq: Tensor | None,
    mode: str,
    alpha: float,
    diagonal: bool = False,
    normalizers: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    def second(z: Tensor) -> Tensor:
        return z.square().mean(0) if diagonal else _covariance(z)

    if mode == "activation":
        return second(X)
    if Xq is None:
        raise ValueError(f"mode={mode!r} requires Xq")
    Hq = second(Xq - X)
    if mode == "error":
        return Hq
    if mode != "combined":
        raise ValueError("mode must be weight, activation, error, or combined")
    Ha = second(X)
    # Normalize both second moments so alpha is not dominated by their units.
    ma = Ha.mean() if diagonal else Ha.diagonal().mean()
    mq = Hq.mean() if diagonal else Hq.diagonal().mean()
    if normalizers is not None:
        ma, mq = normalizers
    floor = torch.finfo(torch.float32).tiny
    return (1 - alpha) * Ha / ma.clamp_min(floor) + alpha * Hq / mq.clamp_min(floor)


@torch.no_grad()
def weighted_lowrank(
    W: Tensor,
    X: Tensor | None,
    Xq: Tensor | None,
    rank: int,
    mode: str = "weight",
    ridge: float = 1e-4,
    *,
    combined_alpha: float = 0.5,
    covariance_mode: str = "auto",
    max_full_dim: int = 2048,
    block_size: int = 256,
    oversample: int = 8,
    niter: int = 4,
    seed: int = 0,
) -> tuple[Tensor, Tensor]:
    """Return float32 ``down[rank,in], up[out,rank]`` with L = up @ down.

    W uses torch Linear layout. X/Xq are paired [tokens,in] original/quantized
    activations. Minimize tr((W-L) H (W-L)^T), where H is I (weight), X^T X/N
    (activation), (Xq-X)^T(Xq-X)/N (error), or their trace-normalized convex
    combination (combined_alpha weights error). Relative ridge regularizes H.

    For full H=C C^T, randomized SVD of W C gives L=(W C)_r C^-1;
    triangular solves avoid an explicit inverse. ``full`` uses O(in^2) memory
    and is refused above max_full_dim. ``block`` retains within-block
    covariance; ``diagonal`` drops all cross-channel correlations. ``auto``
    explicitly selects full up to max_full_dim and block above it. Thus large
    auto/block results optimize a block-diagonal *approximation* to H.
    Weight mode never constructs a covariance. Randomized SVD approximates the
    optimum when rank+oversample < min(W.shape); no large float64 SVD is used.
    """
    W, X, Xq = _inputs(W, X, Xq)
    if mode not in {"weight", "activation", "error", "combined"}:
        raise ValueError("Unknown low-rank mode")
    if not 0 <= rank <= min(W.shape):
        raise ValueError("rank must lie in [0,min(out,in)]")
    if not 0 <= combined_alpha <= 1 or ridge < 0 or block_size < 1:
        raise ValueError("Invalid alpha, ridge, or block_size")
    if covariance_mode not in {"auto", "full", "block", "diagonal"}:
        raise ValueError("Unknown covariance_mode")
    if oversample < 0 or niter < 0:
        raise ValueError("oversample and niter must be nonnegative")
    if rank == 0:
        return W.new_empty((0, W.shape[1])), W.new_empty((W.shape[0], 0))

    factors: list[tuple[slice, Tensor]] = []
    diag_scale = None
    transformed = W
    if mode != "weight":
        if X is None:
            raise ValueError("Weighted modes require X")
        normalizers = None
        if mode == "combined":
            if Xq is None:
                raise ValueError("Combined mode requires Xq")
            # Keep relative activation/error weighting global even in block mode.
            normalizers = (X.square().mean(), (Xq - X).square().mean())
        selected_mode = covariance_mode
        if selected_mode == "auto":
            selected_mode = "full" if W.shape[1] <= max_full_dim else "block"
        if selected_mode == "full" and W.shape[1] > max_full_dim:
            raise ValueError("Full covariance exceeds max_full_dim; choose block explicitly or raise the limit")
        if selected_mode == "diagonal":
            diagonal = _moment(X, Xq, mode, combined_alpha, diagonal=True, normalizers=normalizers)
            ridge_abs = max(float(diagonal.mean()) * ridge, torch.finfo(torch.float32).eps)
            diag_scale = (diagonal + ridge_abs).sqrt()
            transformed = W * diag_scale
        else:
            transformed = torch.empty_like(W)
            width = W.shape[1] if selected_mode == "full" else block_size
            for start in range(0, W.shape[1], width):
                section = slice(start, min(start + width, W.shape[1]))
                H = _moment(
                    X[:, section], None if Xq is None else Xq[:, section], mode,
                    combined_alpha, normalizers=normalizers,
                )
                C, _ = _positive_cholesky(H, ridge)
                transformed[:, section] = W[:, section] @ C
                factors.append((section, C))

    devices = [W.device.index if W.device.index is not None else torch.cuda.current_device()] if W.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        U, S, V = torch.svd_lowrank(transformed, q=min(rank + oversample, min(W.shape)), niter=niter)
    root = S[:rank].clamp_min(0).sqrt()
    up = U[:, :rank] * root
    down = root[:, None] * V[:, :rank].T
    if diag_scale is not None:
        down = down / diag_scale
    elif factors:
        down = down.clone()
        for section, C in factors:
            down[:, section] = torch.linalg.solve_triangular(C.T, down[:, section].T, upper=True).T
    return down.contiguous(), up.contiguous()


@torch.no_grad()
def ridge_residual_compensation(
    R: Tensor,
    X: Tensor,
    Xq: Tensor,
    ridge: float = 1e-3,
    blend: float = 1.0,
    *,
    mode: str = "auto",
    max_full_dim: int = 2048,
    block_size: int = 256,
    sweeps: int = 1,
    output_chunk: int = 256,
) -> Tensor:
    """Fit residual weights against activation error; return float32 [out,in].

    Solve ||Xq Wstar^T - X R^T||_F^2/N + lambda ||Wstar-R||_F^2,
    where lambda=ridge*mean(diag(Xq^T Xq/N)), plus numerical jitter.
    Return R + blend*(Wstar-R), with blend in [0,1]. Quantization of this
    continuous solution must happen *afterwards*, and can erase its gain.

    ``full`` solves the input covariance with Cholesky, output columns in
    chunks, and refuses in>max_full_dim. ``block`` is block coordinate descent
    on the SAME ridge objective: it updates the full output residual after
    each input block and retains cross-block effects. Finite sweeps approximate
    the full optimum, not a renamed diagonal proxy. ``auto`` chooses full for
    moderate input dimensions and block otherwise. Memory is O(in^2) for full,
    or O(in*block_size + tokens*output_chunk) for block; no full target matrix
    is retained. Larger sweeps increase calibration cost only.
    """
    R, X, Xq = _inputs(R, X, Xq)
    assert X is not None and Xq is not None
    if not 0 <= blend <= 1 or ridge < 0:
        raise ValueError("blend must be in [0,1] and ridge nonnegative")
    if block_size < 1 or sweeps < 1 or output_chunk < 1:
        raise ValueError("Chunk sizes and sweeps must be positive")
    if mode == "auto":
        mode = "full" if R.shape[1] <= max_full_dim else "block"
    if mode not in {"full", "block"}:
        raise ValueError("mode must be auto, full, or block")
    if mode == "full" and R.shape[1] > max_full_dim:
        raise ValueError("Full covariance exceeds max_full_dim")
    if blend == 0:
        return R.clone()
    N = X.shape[0]
    mean_diag = max(float(Xq.square().mean()), torch.finfo(torch.float32).tiny)
    ridge_abs = max(ridge * mean_diag, torch.finfo(torch.float32).eps * mean_diag)
    factors: list[tuple[slice, Tensor]] = []
    moments: list[tuple[slice, Tensor]] = []
    width = R.shape[1] if mode == "full" else block_size
    for start in range(0, R.shape[1], width):
        section = slice(start, min(start + width, R.shape[1]))
        moments.append((section, _covariance(Xq[:, section])))
    for _ in range(8):
        factors = []
        for section, H in moments:
            eye = torch.eye(H.shape[0], device=H.device, dtype=H.dtype)
            # One shared lambda even with differently scaled blocks; increasing
            # it only handles numerical failure in rank-deficient covariances.
            C, info = torch.linalg.cholesky_ex(H + ridge_abs * eye)
            if int(info.max()) != 0:
                break
            factors.append((section, C))
        if len(factors) == len(moments):
            break
        ridge_abs *= 10
    else:
        raise RuntimeError("Ridge covariance did not become positive definite")
    del moments
    result = R.clone()
    for out_start in range(0, R.shape[0], output_chunk):
        out_slice = slice(out_start, min(out_start + output_chunk, R.shape[0]))
        # Desired correction, paired on the original high-precision residual.
        error = (X - Xq) @ R[out_slice].T
        delta = torch.zeros_like(R[out_slice])
        for _ in range(1 if mode == "full" else sweeps):
            for section, C in factors:
                Xb = Xq[:, section]
                rhs = Xb.T @ error / N - ridge_abs * delta[:, section].T
                update = torch.cholesky_solve(rhs, C)
                delta[:, section].add_(update.T)
                error.sub_(Xb @ update)
        result[out_slice].add_(delta, alpha=blend)
    return result


def _fp8_scales(values: Tensor) -> Tensor:
    """Represent nonnegative scale values exactly in finite E4M3 (including zero)."""
    return values.clamp(0, 448).to(torch.float8_e4m3fn).float()


def _scaled_fp4(blocks: Tensor, scales: Tensor, global_scale: Tensor) -> Tensor:
    """Reference E2M1 round-to-nearest-even; blocks [...,16], scales [...]."""
    levels = blocks.new_tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    boundaries = blocks.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    effective = scales * global_scale
    normalized = blocks / effective.clamp_min(torch.finfo(torch.float32).tiny)[..., None]
    mag = normalized.abs().contiguous()
    indices = torch.bucketize(mag, boundaries)
    # At a midpoint choose the representable value whose encoding has even LSB.
    at_tie = (indices < 7) & (mag == boundaries[indices.clamp_max(6)])
    indices = indices + (at_tie & (indices.remainder(2) == 1)).long()
    return normalized.sign() * levels[indices] * effective[..., None]


@dataclass
class ScaleSearchResult:
    """Scale codes are dequantized E4M3 values; global_scale is FP32, not folded in."""

    weight: Tensor
    scales: Tensor
    global_scale: Tensor
    errors: list[float]
    method: str

    @property
    def dequantized(self) -> Tensor:
        return self.weight


@torch.no_grad()
def search_block_scales(
    W: Tensor,
    X: Tensor | None = None,
    Xq: Tensor | None = None,
    *,
    method: str = "output_mse",
    global_scale: Tensor | float | None = None,
    target_weight: Tensor | None = None,
    scale_multipliers: tuple[float, ...] = (2 / 3, 0.8, 1.0, 1.25, 1.5),
    passes: int = 1,
    output_chunk: int = 2048,
    quantize_blocks: Callable[[Tensor, Tensor, Tensor], Tensor] | None = None,
) -> ScaleSearchResult:
    """Search real E4M3 block scales for W[out,in], using groups of 16 on in.

    Candidate scales are rounded to E4M3 *before* E2M1 quantization. The default
    tensor global scale is max(abs(W))/(6*448), held fixed across candidates;
    scale overflow saturates at 448 and underflow rounds to zero, as in NVFP4.
    ``max`` uses max/6; ``four_over_six`` selects each block's better weight-MSE
    candidate from max/6 and max/4 (the latter may saturate at this global scale).
    ``weight_mse`` selects among scale_multipliers of max/6 using weight MSE.

    ``output_mse`` minimizes ||Xq Wq^T - X W^T||_F^2 by coordinate descent,
    starting at max scaling. X and Xq are paired [tokens,in]; Xq defaults to X.
    For each group, E is the CURRENT complete output residual, and candidate
    delta contributes 2< E, Xq_group delta^T > + ||Xq_group delta^T||^2.
    Therefore cross-group correlations are retained exactly; only the search
    grid and finite number of passes approximate the optimum. An optional
    target_weight separates the original reconstruction target from the fitted
    weights being encoded (I2+I3); it does not change representation candidates.
    Output channels
    are independent for this layer loss and processed in chunks. This is a
    layer-output objective, not a full-network or final-image loss.

    Optional quantize_blocks(blocks[rows,16], scale_values[rows], global_scalar)
    replaces the default reference encoder. It must return dequantized values
    with the same shape and honor the provided representable scales. Results
    include scales[out,in//16] for deployment/export. Encoding/packing/fused
    kernel performance is intentionally not implemented by this CPU/GPU
    calibration function. Inputs must have in divisible by 16.
    """
    W, X, Xq = _inputs(W, X, Xq)
    target = W
    if target_weight is not None:
        if target_weight.shape != W.shape or target_weight.device != W.device or not torch.isfinite(target_weight).all():
            raise ValueError("target_weight must be finite, same shape/device as W")
        target = target_weight.float()
        if method != "output_mse":
            raise ValueError("An explicit target_weight is supported only for output_mse")
    if W.shape[1] % 16:
        raise ValueError("Input features must be a multiple of 16")
    if method not in {"max", "four_over_six", "weight_mse", "output_mse"}:
        raise ValueError("Unknown scale search method")
    if passes < 1 or output_chunk < 1:
        raise ValueError("passes and output_chunk must be positive")
    if not scale_multipliers or any(m <= 0 for m in scale_multipliers):
        raise ValueError("Scale multipliers must be positive")
    if method == "output_mse" and X is None:
        raise ValueError("Output-error search requires calibration activations")
    if X is not None and Xq is None:
        Xq = X
    if global_scale is None:
        global_t = (W.abs().amax() / (6 * 448)).clamp_min(torch.finfo(torch.float32).tiny)
    else:
        global_t = torch.as_tensor(global_scale, device=W.device, dtype=torch.float32)
        if global_t.numel() != 1 or not torch.isfinite(global_t).all() or global_t <= 0:
            raise ValueError("global_scale must be a finite positive scalar")
        global_t = global_t.reshape(())
    encode = _scaled_fp4 if quantize_blocks is None else quantize_blocks
    blocks = W.reshape(W.shape[0], -1, 16)
    ideal_scales = blocks.abs().amax(-1) / (6 * global_t)
    scales = _fp8_scales(ideal_scales)
    qweight = encode(blocks.reshape(-1, 16), scales.flatten(), global_t).reshape_as(W)
    if method == "four_over_six":
        multipliers = (1.0, 1.5)
    else:
        multipliers = tuple(dict.fromkeys((1.0, *scale_multipliers)))

    def total_error() -> float:
        if X is None:
            return float((qweight - W).square().mean())
        assert Xq is not None
        total = W.new_zeros(())
        for begin in range(0, W.shape[0], output_chunk):
            end = begin + output_chunk
            E = Xq @ qweight[begin:end].T - X @ target[begin:end].T
            total += E.square().sum()
        return float(total / (X.shape[0] * W.shape[0]))

    history = [total_error()]
    if method == "max":
        return ScaleSearchResult(qweight, scales, global_t, history, method)

    if method != "output_mse":
        # Weight-MSE blocks are independent. Vectorize across input groups as
        # well as output rows, retaining the same strict tie-breaking order.
        flat_reference = blocks.reshape(-1, 16)
        flat_weight = qweight.reshape(-1, 16)
        flat_scale, flat_ideal = scales.flatten(), ideal_scales.flatten()
        for first in range(0, len(flat_reference), 32768):
            section = slice(first, first + 32768)
            reference = flat_reference[section]
            best = flat_weight[section]
            best_scale = flat_scale[section]
            best_score = (best - reference).square().sum(-1)
            for multiplier in multipliers:
                candidate_scale = _fp8_scales(flat_ideal[section] * multiplier)
                candidate = encode(reference, candidate_scale, global_t)
                score = (candidate - reference).square().sum(-1)
                improve = score < best_score
                best_score = torch.where(improve, score, best_score)
                best = torch.where(improve[:, None], candidate, best)
                best_scale = torch.where(improve, candidate_scale, best_scale)
            flat_weight[section] = best
            flat_scale[section] = best_scale
        history.append(total_error())
        return ScaleSearchResult(qweight, scales, global_t, history, method)

    # Outputs and scale candidates are independent at a fixed coordinate.
    # Keep input groups sequential so E still contains the full cross-group
    # residual; this is the same objective and coordinate update as before.
    multiplier_tensor = W.new_tensor(multipliers)[:, None]
    for _ in range(passes):
        for out_start in range(0, W.shape[0], output_chunk):
            out_slice = slice(out_start, min(out_start + output_chunk, W.shape[0]))
            qchunk = qweight[out_slice]
            E = Xq @ qchunk.T - X @ target[out_slice].T
            for group in range(blocks.shape[1]):
                in_slice = slice(16 * group, 16 * (group + 1))
                reference = W[out_slice, in_slice]
                old = qchunk[:, in_slice].clone()
                xb = Xq[:, in_slice]
                cross, Hbb = (xb.T @ E).T, xb.T @ xb
                candidate_scales = _fp8_scales(ideal_scales[out_slice, group][None] * multiplier_tensor)
                expanded = reference[None].expand(len(multipliers), -1, -1)
                candidates = encode(expanded.reshape(-1, 16), candidate_scales.flatten(), global_t).reshape_as(expanded)
                delta = candidates - old[None]
                quadratic = (delta.reshape(-1, 16) @ Hbb).reshape_as(delta)
                scores = 2 * (delta * cross[None]).sum(-1) + (quadratic * delta).sum(-1)
                best_score, chosen = scores.min(0)
                rows = torch.arange(old.shape[0], device=W.device)
                improve = best_score < 0
                best = torch.where(improve[:, None], candidates[chosen, rows], old)
                best_scales = torch.where(improve, candidate_scales[chosen, rows], scales[out_slice, group])
                qchunk[:, in_slice], scales[out_slice, group] = best, best_scales
                E.add_(xb @ (best - old).T)
        history.append(total_error())
    return ScaleSearchResult(qweight, scales, global_t, history, method)


@dataclass
class LowRankCalibrationResult:
    down: Tensor
    up: Tensor
    residual: Tensor
    quantized_residual: Tensor
    errors: list[float]
    best_iteration: int
    stopped_early: bool

    @property
    def lowrank_weight(self) -> Tensor:
        return self.up @ self.down


@dataclass
class GPTQCalibrationResult:
    weight: Tensor
    scales: Tensor
    global_scale: Tensor
    order: Tensor
    diagnostics: dict


@torch.no_grad()
def gptq_nvfp4(
    W: Tensor,
    X: Tensor,
    *,
    scales: Tensor | None = None,
    global_scale: Tensor | float | None = None,
    damp: float = 0.01,
    block_size: int = 128,
    act_order: bool = True,
    output_chunk: int = 256,
    max_full_dim: int = 16384,
    inverse_tries: int = 20,
) -> GPTQCalibrationResult:
    """Full-Hessian GPTQ with fixed actual NVFP4 scales, in Linear [out,in] layout.

    H=2 X^T X/N is computed in float32 from X[tokens,in]. Dead input columns
    receive zero weights and a unit Hessian diagonal. Act-order sorts descending
    H diagonal, but each column keeps the E4M3 scale of its ORIGINAL block of
    16; act-order does not regroup the deployed weight. Damp defaults to .01
    times the mean Hessian diagonal, as in DeepCompressor's GPTQ implementation.

    Cholesky(H^-1), upper triangular, gives the standard sequential error
    feedback. Columns are updated inside block_size=128 groups, then the block
    error is propagated to EVERY later column. Output row chunks share the same
    full Hessian and are mathematically independent. No diagonal-Hessian or
    block-diagonal-Hessian approximation is made. Complexity is O(in^3) for
    factorization, with O(in^2 + output_chunk*in) working storage. Dimensions
    above max_full_dim raise; no silent weaker fallback is provided.

    Optional scales[out,in//16] must already be representable nonnegative E4M3,
    and global_scale is a positive FP32 scalar. If both are omitted, ordinary
    NVFP4 max/6 scales are selected ONCE from W. They are never recomputed from
    the quantized result. Returned float32 weights use legal E2M1 codes times
    these exact scales, so the selected format can be packed for native GEMM.
    GPTQ minimizes reconstruction under X; selecting Xq instead is a separately
    configurable activation-aware variant, not the standard baseline.
    """
    W, X, _ = _inputs(W, X, None)
    assert X is not None
    if W.shape[1] % 16:
        raise ValueError("GPTQ input features must be divisible by 16")
    if W.shape[1] > max_full_dim:
        raise ValueError("Full GPTQ Hessian exceeds max_full_dim; increase the explicit limit or use another labeled method")
    if damp < 0 or block_size < 1 or output_chunk < 1 or inverse_tries < 1:
        raise ValueError("Invalid GPTQ damping or block/try limit")
    if (scales is None) != (global_scale is None):
        raise ValueError("Supply both scales and global_scale, or neither")
    if scales is None:
        initial = search_block_scales(W, method="max")
        scales, global_t = initial.scales, initial.global_scale
    else:
        scales = scales.to(device=W.device, dtype=torch.float32).reshape(W.shape[0], -1)
        global_t = torch.as_tensor(global_scale, device=W.device, dtype=torch.float32).reshape(-1)
        if scales.shape != (W.shape[0], W.shape[1] // 16):
            raise ValueError("One scale is required per output channel and input group of 16")
        if (not torch.isfinite(scales).all() or (scales < 0).any() or (scales > 448).any()
                or not torch.equal(scales, scales.to(torch.float8_e4m3fn).float())):
            raise ValueError("GPTQ scales must be exactly representable nonnegative E4M3")
        if global_t.numel() != 1 or not torch.isfinite(global_t).all() or global_t[0] <= 0:
            raise ValueError("global_scale must be a finite positive scalar")
        global_t = global_t.reshape(())
    H = 2 * _covariance(X)
    dead = H.diagonal() == 0
    H[dead, dead] = 1
    order = (H.diagonal().argsort(descending=True, stable=True) if act_order else
             torch.arange(W.shape[1], device=W.device))
    H = H[order][:, order]
    diagonal_mean = max(float(H.diagonal().mean()), torch.finfo(torch.float32).tiny)
    damping = max(damp * diagonal_mean, torch.finfo(torch.float32).eps * diagonal_mean)
    increment = max(damp * 0.1 * diagonal_mean, torch.finfo(torch.float32).eps * diagonal_mean)
    eye = torch.eye(W.shape[1], device=W.device, dtype=torch.float32)
    upper = None
    for trial in range(inverse_tries):
        factor, info = torch.linalg.cholesky_ex(H + damping * eye)
        if int(info.max()) == 0:
            inverse = torch.cholesky_inverse(factor)
            candidate, inverse_info = torch.linalg.cholesky_ex(inverse, upper=True)
            if int(inverse_info.max()) == 0 and torch.isfinite(candidate).all():
                upper = candidate
                break
        damping += increment
    if upper is None:
        raise RuntimeError("Full GPTQ inverse Hessian failed Cholesky stabilization")
    del H, eye, factor, inverse
    quantized = torch.empty_like(W)
    for out_start in range(0, W.shape[0], output_chunk):
        out_slice = slice(out_start, min(out_start + output_chunk, W.shape[0]))
        working = W[out_slice].clone()
        working[:, dead] = 0
        working = working[:, order]
        qordered = torch.empty_like(working)
        for begin in range(0, W.shape[1], block_size):
            end = min(begin + block_size, W.shape[1])
            block = working[:, begin:end].clone()
            errors = torch.empty_like(block)
            Hblock = upper[begin:end, begin:end]
            for local in range(end - begin):
                column = block[:, local]
                original_group = order[begin + local] // 16
                selected_scale = scales[out_slice, original_group]
                qcolumn = _scaled_fp4(column[:, None], selected_scale, global_t).squeeze(-1)
                qordered[:, begin + local] = qcolumn
                error = (column - qcolumn) / Hblock[local, local]
                errors[:, local] = error
                block[:, local:] -= error[:, None] * Hblock[local, local:][None, :]
            working[:, end:] -= errors @ upper[begin:end, end:]
        quantized[out_slice, order] = qordered
    return GPTQCalibrationResult(quantized, scales, global_t, order, {
        "hessian": "full", "hessian_dimension": W.shape[1], "samples": X.shape[0],
        "damp_fraction": damp, "actual_diagonal_damping": damping,
        "inverse_attempts": trial + 1, "act_order": act_order, "block_size": block_size,
        "output_chunk": output_chunk, "dead_columns": int(dead.sum()),
        "static_scale_groups_follow_original_columns": True, "scales_reestimated_after_gptq": False,
    })


@torch.no_grad()
def iterative_svdquant(
    W: Tensor,
    X: Tensor,
    Xq: Tensor,
    rank: int,
    quantize: Quantizer,
    *,
    maxiter: int = 100,
    early_stop: bool = True,
    compensate: bool = False,
    mode: str = "weight",
    improvement_tolerance: float = 0.0,
    token_chunk: int = 1024,
    lowrank_kwargs: dict | None = None,
) -> LowRankCalibrationResult:
    """Iterative vendor-style SVDQuant with explicit paired output-error scoring.

    W[out,in], X/Xq[tokens,in]. Initialize Qprevious=0, or quantize(W) when
    compensate=True, matching DeepCompressor QuantLowRankCalibrator._reset.
    At each iteration decompose W-Qprevious into rank-r L, then update
    Qprevious=quantize(W-L). Score Xq Qprevious^T + X L^T against X W^T.
    Thus the low-rank branch consumes ORIGINAL X, not Xq. Retain the best
    complete (L, residual, quantized residual) triple; optionally stop on the
    first output-error increase, as vendor _tell does. maxiter defaults to 100.

    mode='weight' is the iterative SVD baseline. Other modes use weighted
    decomposition at each iteration and are explicitly experimental variants.
    The input quantizer is not run here: Xq must already reflect the intended
    deployment path. This routine does not include smoothing/rotation or
    multi-module shared low-rank calibration, and makes no runtime claim.
    """
    W, X, Xq = _inputs(W, X, Xq)
    assert X is not None and Xq is not None
    if maxiter < 1 or token_chunk < 1 or improvement_tolerance < 0:
        raise ValueError("maxiter/token_chunk must be positive and tolerance nonnegative")
    options = dict(lowrank_kwargs or {})
    previous = quantize(W).float() if compensate else torch.zeros_like(W)
    errors: list[float] = []
    best: LowRankCalibrationResult | None = None
    best_error = float("inf")
    stopped = False
    for iteration in range(maxiter):
        down, up = weighted_lowrank(W - previous, X, Xq, rank, mode=mode, **options)
        residual = W - up @ down
        current = quantize(residual).float()
        if current.shape != W.shape or not torch.isfinite(current).all():
            raise ValueError("quantize must return a finite dequantized matrix shaped like W")
        squared_error = W.new_zeros(())
        for start in range(0, X.shape[0], token_chunk):
            x = X[start : start + token_chunk]
            xq = Xq[start : start + token_chunk]
            difference = xq @ current.T + (x @ down.T) @ up.T - x @ W.T
            squared_error += difference.square().sum()
        error = float(squared_error / (X.shape[0] * W.shape[0]))
        errors.append(error)
        if error <= best_error:
            best_error = error
            best = LowRankCalibrationResult(down, up, residual, current, [], iteration, False)
        elif early_stop and error > best_error * (1 + improvement_tolerance):
            stopped = True
            break
        previous = current
    assert best is not None
    best.errors = errors
    best.stopped_early = stopped
    return best
