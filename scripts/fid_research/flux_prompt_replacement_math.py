"""Fit a text-only native-gain policy from exact single-image replacements in FID."""

from hashlib import sha256

import numpy as np
from scipy.linalg import solve

from sana_budget_fid_math import FixedReference


def replacement_costs(bank, unit_rows, challenger_rows):
    """Signed challenger minus unit cost, symmetrized at the two static image banks."""
    unit = np.asarray(unit_rows, dtype=int)
    challenger = np.asarray(challenger_rows, dtype=int)
    if unit.ndim != 1 or unit.shape != challenger.shape or len(unit) < 2:
        raise ValueError("Expected two paired index arrays with at least two prompts")
    unit_fid, challenger_fid = bank.fid(unit), bank.fid(challenger)
    forward = np.empty(len(unit))
    reverse = np.empty_like(forward)
    at_unit, at_challenger = unit.copy(), challenger.copy()
    for i in range(len(unit)):
        at_unit[i], at_challenger[i] = challenger[i], unit[i]
        forward[i] = bank.fid(at_unit) - unit_fid
        reverse[i] = challenger_fid - bank.fid(at_challenger)
        at_unit[i], at_challenger[i] = unit[i], challenger[i]
    # Each image has mass 1/n. Use comparable regression units across folds.
    return len(unit) * (forward + reverse) * 0.5, forward, reverse


def fit_linear(text, costs):
    """Fit ridge with an unpenalized intercept and mean squared row norm of one."""
    x, y = np.asarray(text, dtype=np.float64), np.asarray(costs, dtype=np.float64)
    if x.ndim != 2 or y.shape != (len(x),) or len(y) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected finite paired pooled text vectors and image-FID costs")
    mean = x.mean(axis=0)
    x = x - mean
    scale = float(np.sqrt(np.square(x).sum() / len(y)))
    if scale == 0:
        weights = np.zeros_like(mean)
    else:
        x /= scale
        dual = solve(x @ x.T + np.eye(len(y)), y - y.mean(), assume_a="pos")
        weights = x.T @ dual / scale
    return {"weights": weights.tolist(), "intercept": float(y.mean() - mean @ weights)}


def predict(text, model):
    x = np.asarray(text, dtype=np.float64)
    w = np.asarray(model["weights"], dtype=np.float64)
    if x.ndim != 2 or x.shape[1:] != w.shape or not np.isfinite(x).all():
        raise ValueError("Expected a finite text vector of the fitted width for every prompt")
    return x @ w + model["intercept"]


def folds(ids):
    if len(ids) < 8 or len(set(ids)) != len(ids):
        raise ValueError("Need at least eight distinct prompt IDs for four-fold fitting")
    order = sorted(range(len(ids)), key=lambda i: sha256(("dev-replacement-oof-v1/" + ids[i]).encode()).digest())
    labels = np.empty(len(ids), dtype=int)
    labels[order] = np.arange(len(ids)) % 4
    return labels


def fit(embeddings, unit_features, challenger_features, real_features, ids):
    """Cross-fit row costs and a deployment policy. Select on exact out-of-fold image FID."""
    x = np.asarray(embeddings, dtype=np.float64)
    unit, challenger = np.asarray(unit_features), np.asarray(challenger_features)
    n = len(ids)
    if unit.ndim != 2 or unit.shape != challenger.shape or len(unit) != n or x.ndim != 2 or len(x) != n:
        raise ValueError("Prompt IDs, text, unit images and challenger images must be paired")
    labels = folds(ids)
    rows = np.arange(n)
    bank = FixedReference(real_features).bind(np.concatenate((unit, challenger)))
    oof = np.empty(n)
    for fold in range(4):
        train, valid = rows[labels != fold], rows[labels == fold]
        costs, _, _ = replacement_costs(bank, train, train + n)
        oof[valid] = predict(x[valid], fit_linear(x[train], costs))
    choices = {"unit": rows, "challenger": rows + n, "linear": np.where(oof < 0, rows + n, rows)}
    scores = {name: bank.fid(indices) for name, indices in choices.items()}
    selected = min(scores, key=scores.get)
    all_costs, forward, reverse = replacement_costs(bank, rows, rows + n)
    model = fit_linear(x, all_costs)
    # OOF labels are refitted from their own training rows without using the validation rows' images.
    return dict(selected=selected, model=model, scores=scores, folds=labels.tolist(),
                oof_predicted_cost=oof.tolist(), oof_challenger_count=int((oof < 0).sum()),
                symmetrized_cost=all_costs.tolist(), forward_delta=forward.tolist(), reverse_delta=reverse.tolist())


def mask(text, fit_result, role=None):
    """Predict routes from pooled text alone. Ties go to the original checkpoint."""
    role = fit_result["selected"] if role is None else role
    if role in ("unit", "challenger"):
        return np.full(len(text), role == "challenger", dtype=bool)
    if role != "linear":
        raise ValueError("Unknown native gain policy")
    return predict(text, fit_result["model"]) < 0
