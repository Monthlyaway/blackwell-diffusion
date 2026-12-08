"""Measure actual image FID when frozen gain decisions change places within MJHQ categories."""
from hashlib import sha256

import numpy as np

from flux_dev_prompt_routing_null import summary as shuffle_summary
from sana_budget_fid_math import FixedReference
from verify_deployment_table import gaussian_fid


def summarize(observed, draws):
    values = np.asarray(draws, dtype=np.float64)
    report = shuffle_summary(float(observed), values)
    report['rank'] = report.pop('lower_tail_rank_including_ties')
    report['draws'] = report.pop('null_fid')
    report['mc_se_mean'] = float(values.std(ddof=1) / np.sqrt(len(values)))
    return report


def evaluate_placement(unit, high, real, masks, categories, draws, seed, pairs=()):
    unit, high, real = (np.asarray(x) for x in (unit, high, real))
    categories = np.asarray(categories)
    masks = {name: np.asarray(mask) for name, mask in masks.items()}
    n = len(unit)
    if (unit.ndim != 2 or n < 2 or high.shape != unit.shape or real.shape != unit.shape
            or not masks or categories.shape != (n,) or draws < 2
            or any(mask.dtype != bool or mask.shape != (n,) for mask in masks.values())):
        raise ValueError("Expected paired native endpoint rows, one matched real and Boolean routes per prompt")
    index = np.arange(n)
    features = np.concatenate((unit, high))
    bank = FixedReference(real).bind(features)
    groups = {str(key): np.flatnonzero(categories == key) for key in np.unique(categories)}
    counts = {k: {name: int(mask[g].sum()) for name, mask in masks.items()} for k, g in groups.items()}
    rng = np.random.Generator(np.random.PCG64(seed))
    checksum = sha256()
    scores = {name: [] for name in masks}
    for draw in range(draws + 1):
        assignment = index.copy()
        if draw:
            for group in groups.values():
                assignment[group] = rng.permutation(group)
            checksum.update(assignment.astype('<i4').tobytes())
        for name, mask in masks.items():
            chosen = index + n * mask[assignment]
            score = bank.fid(chosen)
            if draw <= 1 and abs(score - gaussian_fid(features[chosen], real)) > 1e-7:
                raise ArithmeticError("Shuffled image FID disagrees with independent covariance-factor SVD")
            scores[name].append(score)
    roles = {name: summarize(series[0], series[1:]) for name, series in scores.items()}
    contrasts = {}
    for a, b in pairs:
        diffs = np.subtract(scores[a], scores[b])
        contrasts[a + '_minus_' + b] = summarize(diffs[0], diffs[1:])
    return dict(roles=roles, contrasts=contrasts, permutation_sha256=checksum.hexdigest(), category_counts=counts)
