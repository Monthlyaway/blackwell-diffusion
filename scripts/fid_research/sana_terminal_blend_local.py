"""Local velocity diagnostics for blending the 19th and 20th SANA predictions."""

import numpy as np
import torch


RUNS = ("native", "native_repeat")
BOUNDS = (-0.5, 1.0)


def _gram(*vectors):
    matrix = torch.stack([v.reshape(-1) for v in vectors])
    return ((matrix @ matrix.T) / matrix.shape[1]).numpy()


def row_stats(data, guided, guidance=4.5):
    """Form prompt-weighted moments. Each native realization uses its own step 19.

    guided is the production helper terminal.guided. Its FP32 outputs are
    promoted before the moment calculation. No modified trajectory is advanced.
    """
    previous, current = {}, {}
    for key in (*RUNS, "teacher"):
        raw = data[key]
        if raw.shape[:2] != (20, 2) or raw.dtype != torch.bfloat16 or raw.device.type != "cpu":
            raise ValueError("Expected twenty same-state BF16 CFG predictions on the CPU")
        previous[key] = guided(raw[-2], guidance).detach().double()
        current[key] = guided(raw[-1], guidance).detach().double()
    shape = current["teacher"].shape
    if not all(v.shape == shape and v.numel() and torch.isfinite(v).all()
               for v in (*previous.values(), *current.values())):
        raise ValueError("Guided velocities must be finite and conformable")
    teacher_trend = previous["teacher"] - current["teacher"]
    moments = {}
    for key in RUNS:
        # Basis coordinates: terminal quantization error, native previous minus
        # terminal velocity, teacher previous minus terminal velocity.
        moments[key] = _gram(current[key] - current["teacher"],
                             previous[key] - current[key], teacher_trend).tolist()
    current_gap = current["native"] - current["native_repeat"]
    previous_gap = previous["native"] - previous["native_repeat"]
    moments["repeat"] = (_gram(current_gap, previous_gap - current_gap) * 0.5).tolist()
    return moments


def _pool(records):
    if not records:
        raise ValueError("Expected at least one prompt")
    return {key: np.mean([row[key] for row in records], axis=0) for key in (*RUNS, "repeat")}


def _minimum(gram, bounded):
    # L(w) = gram[0,0] + 2*w*gram[0,1] + w*w*gram[1,1].
    if gram[1, 1] == 0:
        return 0.0
    vertex = -gram[0, 1] / gram[1, 1]
    return float(np.clip(vertex, *BOUNDS) if bounded else vertex)


def fit(train_stats, *, bounded=True):
    """Fit w for v20 + w*(v19-v20). Set bounded=False for the unbounded vertices.

    Both fits use exactly eight prompts. For an exactly flat quadratic, use
    the stock value zero as a representative minimizer.
    """
    if len(train_stats) != 8:
        raise ValueError("The terminal calibration fits exactly eight training prompts")
    pooled = _pool(train_stats)
    teacher = (pooled["native"] + pooled["native_repeat"]) * 0.5
    return {"mse": _minimum(teacher, bounded), "repeat": _minimum(pooled["repeat"], bounded)}


def _quadratic(gram, w):
    return float(gram[0, 0] + 2 * w * gram[0, 1] + w**2 * gram[1, 1])


def evaluate(records, coefficients):
    """Score frozen weights on the supplied split with equal prompt and draw weights."""
    pooled = _pool(records)
    e, d, t = (pooled["native"] + pooled["native_repeat"]) * 0.5
    # e20 = v20 - T20, d = v19 - v20, t = T19 - T20. Same-state
    # previous error is e20 + d - t. In (e,d,t) all averages include both draws.
    r = pooled["repeat"]
    mechanisms = {
        "terminal_same_state_teacher_mse": float(e[0]),
        "previous_same_state_teacher_mse": float(e[0] + d[1] + t[2] + 2*(e[1] - e[2] - d[2])),
        "previous_native_to_terminal_teacher_mse": float(e[0] + d[1] + 2*e[1]),
        "teacher_trend_mse": float(t[2]),
        "native_trend_mse": float(d[1]),
        "native_trend_teacher_trend_dot": float(d[2]),
        "native_minus_teacher_trend_mse": float(d[1] + t[2] - 2*d[2]),
        "terminal_error_teacher_trend_dot": float(e[2]),
        "terminal_error_native_trend_dot": float(e[1]),
        "terminal_repeat_half_mse": float(r[0, 0]),
        "previous_repeat_half_mse": _quadratic(r, 1.0),
        "terminal_previous_repeat_half_dot": float(r[0, 0] + r[0, 1]),
        "native_trend_repeat_half_mse": float(r[1, 1]),
    }
    scores = {}
    for label, value in coefficients.items():
        w = float(value)
        if not np.isfinite(w) or not BOUNDS[0] <= w <= BOUNDS[1]:
            raise ValueError("Unexpected terminal blend weight")
        draws = {key: _quadratic(pooled[key], w) for key in RUNS}
        mse = (draws["native"] + draws["native_repeat"]) * 0.5
        repeat = _quadratic(r, w)
        scores[label] = {
            "weight": w, "teacher_mse_by_draw": draws, "teacher_mse": mse,
            "repeat_half_mse": repeat,
            # Exact two-realization identity, no independence assumption.
            "two_draw_mean_teacher_mse": mse - repeat / 2,
            "two_draw_spread_mse": repeat / 2,
            "mse_change_from_stock": 2*w*float(e[1]) + w*w*float(d[1]),
            "linear_teacher_trend_contribution": 2*w*float(e[2]),
            "linear_quantization_error_trend_contribution": 2*w*float(e[1] - e[2]),
            "quadratic_native_trend_contribution": w*w*float(d[1]),
        }
    return {"prompt_count": len(records), "mechanism": mechanisms, "scores": scores}
