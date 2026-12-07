"""Optimize the same Bernoulli text policy against two ordinary native rendering runs."""

import numpy as np
from scipy.special import expit

from flux_policy_rb_math import coordinate_gradient, feature_design, routed
from flux_prompt_response import response


class TwoRunFID:
    """Uniformly sample a rendering run for the entire bank, then evaluate its ordinary FID."""

    def __init__(self, first, second):
        self.first = first
        self.second = second

    def fid(self, indices):
        return 0.5 * (self.first.fid(indices) + self.second.fid(indices))


def fit_two_runs(bank, low, high, text, seed, *, steps, contexts, coordinates, dims, penalty, rate):
    # Hold the text basis and proximal center identical to the original one-run fit.
    # Only the image FID supplying the Adam update changes.
    design, mapping, center, initial = feature_design(text, low, high, bank.first, dims)
    weights = initial.copy()
    moment = np.zeros_like(weights)
    variance = np.zeros_like(weights)
    rng = np.random.default_rng(seed)
    trace = []
    for step in range(1, steps + 1):
        probability = expit(design @ weights)
        gradient = np.zeros_like(weights)
        for _ in range(contexts):
            mask = rng.random(len(low)) < probability
            chosen = rng.choice(len(low), size=min(coordinates, len(low)), replace=False)
            gradient += coordinate_gradient(bank, low, high, design, weights, mask, chosen)
        gradient = gradient / contexts + penalty * (weights - initial)
        moment = .9 * moment + .1 * gradient
        variance = .999 * variance + .001 * gradient**2
        weights -= rate * (moment / (1 - .9**step)) / (np.sqrt(variance / (1 - .999**step)) + 1e-8)
        if step in (1, 10, 20, 30, steps):
            mask = design @ weights > 0
            trace.append(dict(step=step, first_fid=routed(bank.first, low, high, mask),
                              second_fid=routed(bank.second, low, high, mask)))
    slopes = mapping @ weights[1:]
    head = dict(weights=slopes.tolist(), intercept=float(weights[0] - center @ slopes))
    logits = design @ weights
    if not np.allclose(response(text, head), logits, rtol=1e-9, atol=1e-8):
        raise ValueError("Changed policy during folding")
    return head, dict(initial=initial.tolist(), final=weights.tolist(), trace=trace,
                      initial_probability=expit(design @ initial).tolist(),
                      final_probability=expit(logits).tolist())
