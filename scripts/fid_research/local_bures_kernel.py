"""Full mean and projected local Bures covariance supervision for paired native queries.

Fit the coordinate system to a real anchor only. The projected scatter is
the second moment about the real mean. Its difference from centered
covariance is quadratic in the mean shift, so either gives the same
quadratic expansion of Gaussian FID about the reference. Only covariance
directions in the retained real PCA subspace contribute to this score.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh


def _matrix(x, width=None):
    x = np.asarray(x)
    if (x.ndim != 2 or min(x.shape) < 1 or x.dtype.kind not in 'ifu'
            or (width is not None and x.shape[1] != width) or not np.isfinite(x).all()):
        raise ValueError('Expected a nonempty finite real matrix of the specified width')
    return x.astype(np.float64, copy=False)


class LocalBuresKernel:
    """Exact finite-dimensional feature map of the projected Bures tangent kernel."""

    def __init__(self, real_anchor, rank=64):
        r = _matrix(real_anchor)
        n, d = r.shape
        if not isinstance(rank, (int, np.integer)) or not 1 <= rank <= min(n-1, d):
            raise ValueError('Rank must fit the width and the centered real sample count')
        self.mean = r.mean(axis=0)
        centered = r - self.mean
        scatter = centered.T @ centered / (n-1)
        self.eigenvalues, self.basis = eigh(scatter, subset_by_index=(d-rank, d-1), check_finite=False)
        self.eigenvalues = self.eigenvalues[::-1].copy()
        self.basis = np.ascontiguousarray(self.basis[:, ::-1])
        if self.eigenvalues[-1] <= np.finfo(float).eps * max(r.shape) * self.eigenvalues[0]:
            raise ValueError('Real covariance is singular on a requested PCA direction')
        self.rank = int(rank)
        self.explained_variance_fraction = float(self.eigenvalues.sum() / np.trace(scatter))
        self._i, self._j = np.triu_indices(rank)
        # The off-diagonal entries occur twice in 1/2 sum_ij, diagonals once.
        multiplicity = np.where(self._i == self._j, .5, 1.)
        self._weight = np.sqrt(multiplicity / (self.eigenvalues[self._i] + self.eigenvalues[self._j]))

    def features(self, x):
        """Embed rows. The first d entries measure mean shifts in the full space."""
        delta = _matrix(x, len(self.mean)) - self.mean
        z = delta @ self.basis
        phi = np.empty((len(z), len(self.mean)+len(self._i)), dtype=np.float64)
        phi[:, :len(self.mean)] = delta
        # Write by PCA row to avoid an intermediate n × rank² array.
        start = 0
        for i in range(self.rank):
            stop = start+self.rank-i
            phi[:, len(self.mean)+start:len(self.mean)+stop] = (
                z[:, i, None] * z[:, i:] * self._weight[start:stop])
            start = stop
        return phi

    def gram(self, x, y):
        """Gram matrix for two raw sample matrices, using the exact feature map."""
        return self.features(x) @ self.features(y).T

    def paired(self, candidate, baseline, anchor_baseline, anchor_real):
        return PairedLocalBures(self, candidate, baseline, anchor_baseline, anchor_real)


class PairedLocalBures:
    """Anchored difference in local moment losses. Call on a subset of paired queries.

    w = E_anchor[phi(B)] - E_anchor[phi(R)] and d_i = phi(C_i) - phi(B_i).
    Return 2 <w, mean d> + sum_{i!=j}<d_i,d_j> / (n(n-1)).
    For iid paired queries independent of the fixed anchors, the diagonal-free
    term is unbiased for ||E d||². The linear term uses the measured anchor
    witness. Its accuracy depends on anchor size and how the basis is fitted.
    """

    def __init__(self, metric, candidate, baseline, anchor_baseline, anchor_real):
        c = metric.features(candidate)
        b = metric.features(baseline)
        if c.shape != b.shape or len(c) < 2:
            raise ValueError('Need at least two aligned candidate and baseline query rows')
        difference = c - b
        witness = metric.features(anchor_baseline).mean(0) - metric.features(anchor_real).mean(0)
        self.linear = 2 * (difference @ witness)
        self.squared = difference @ difference.T
        np.fill_diagonal(self.squared, 0.)

    def __call__(self, indices):
        ix = np.asarray(indices)
        if (ix.ndim != 1 or ix.dtype.kind not in 'iu' or len(ix) < 2
                or ix.min() < 0 or ix.max() >= len(self.linear) or len(np.unique(ix)) != len(ix)):
            raise ValueError('Need two or more distinct valid query indices')
        return float(self.linear[ix].mean() + self.squared[np.ix_(ix, ix)].sum() / (len(ix)*(len(ix)-1)))
