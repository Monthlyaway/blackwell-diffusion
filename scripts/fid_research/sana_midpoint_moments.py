"""Population moments for a DPM first-order increment plus a damped midpoint correction."""
import numpy as np

from sana_public_velocity_fd import gaussian_fd


def sufficient(first, history, teacher):
    """Compute per-token averages for one prompt, step and native realization.

    Input fields are token-by-channel arrays of normalized update increments.
    Arithmetic averaging of these blocks over equal-size prompts, before score(),
    gives the moments of the pooled token population at the chosen step.
    """
    fields = [np.asarray(x) for x in (first, history, teacher)]
    if (fields[0].ndim != 2 or min(fields[0].shape) == 0
            or any(x.shape != fields[0].shape or x.dtype.kind not in "iuf" for x in fields)
            or not all(np.isfinite(x).all() for x in fields)):
        raise ValueError("Expected three aligned, finite, real token-by-channel matrices")
    first, history, teacher = (x.astype(np.float64, copy=False) for x in fields)
    count = len(first)
    first_history = first.T @ history / count
    error = first - teacher
    return {
        "first_mean": first.mean(0), "history_mean": history.mean(0), "teacher_mean": teacher.mean(0),
        "first_second": first.T @ first / count, "history_second": history.T @ history / count,
        "first_history_sum": first_history + first_history.T, "teacher_second": teacher.T @ teacher / count,
        "error_energy": np.mean(error * error), "error_history": np.mean(error * history),
        "history_energy": np.mean(history * history),
    }


def score(stats, k):
    """Score the affine update at one damping coefficient for one realization."""
    if not np.isscalar(k) or not np.isfinite(k) or not 0 <= k <= 1:
        raise ValueError("Expected finite damping in [0,1]")
    mean = stats["first_mean"] + k * stats["history_mean"]
    second = stats["first_second"] + k * stats["first_history_sum"] + (k * k) * stats["history_second"]
    covariance = second - np.outer(mean, mean)
    target_mean = stats["teacher_mean"]
    target_covariance = stats["teacher_second"] - np.outer(target_mean, target_mean)
    distances = gaussian_fd(mean, covariance, target_mean, target_covariance)
    history_energy = float(stats["history_energy"])
    mse = float(stats["error_energy"] + 2 * k * stats["error_history"] + k * k * history_energy)
    # Exact matching residuals can cancel to rounding error in the quadratic expansion.
    tolerance = 1e-12 * max(1., float(stats["error_energy"]), history_energy)
    if not np.isfinite(mse) or mse < -tolerance or not np.isfinite(history_energy) or history_energy < 0:
        raise ValueError("Invalid squared error or history energy")
    rms = float(np.sqrt(history_energy))
    return {**distances, "mse": max(0., mse), "history_rms": rms, "amplitude_rms": (1 - k) * rms}


def fit_step(pair_of_stats, grid):
    """Minimize each objective's mean across the two complete native realizations."""
    if len(pair_of_stats) != 2:
        raise ValueError("Two separately measured native realizations required")
    grid = np.asarray(grid, dtype=np.float64)
    if (grid.ndim != 1 or len(grid) < 2 or grid[0] != 1 or grid[-1] != 0
            or not np.isfinite(grid).all() or not np.all(np.diff(grid) < 0)):
        raise ValueError("Use a strictly descending grid from stock 1 to first-order 0")
    traces = {"fd": [], "mse": []}
    for k in grid:
        one, two = (score(stats, float(k)) for stats in pair_of_stats)
        for objective, trace in traces.items():
            trace.append(.5 * (one[objective] + two[objective]))
    # First minimum in descending order is the coefficient closest to stock.
    choice = {objective: float(grid[np.argmin(trace)]) for objective, trace in traces.items()}
    return choice, traces
