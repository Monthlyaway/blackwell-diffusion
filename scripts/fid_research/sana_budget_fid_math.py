"""Exact image-feature FID for repeated subsampling against a fixed real bank."""

import numpy as np
from scipy.linalg import eigvalsh, svdvals


def _features(value, name):
    matrix = np.asarray(value)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] == 0:
        raise ValueError(f"{name} needs at least two rows and one feature")
    if matrix.dtype.kind not in "fiu":
        raise ValueError(f"{name} needs real numeric features")
    matrix = np.asarray(matrix, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains nonfinite features")
    return matrix


class FixedReference:
    """An FP64 mean and row factor of the unbiased reference covariance."""

    def __init__(self, real):
        real = _features(real, "Real bank")
        self.mean = real.mean(axis=0)
        self.factor = (real - self.mean) / np.sqrt(len(real) - 1)
        self.trace = float(np.vdot(self.factor, self.factor))

    def bind(self, stacked_generated):
        generated = _features(stacked_generated, "Generated bank")
        if generated.shape[1] != len(self.mean):
            raise ValueError("Real and generated feature widths must agree")
        return _GeneratedBank(self, generated)


class _GeneratedBank:
    def __init__(self, reference, generated):
        self.reference_trace = reference.trace
        self.offsets = generated - reference.mean
        self.gram = self.offsets @ self.offsets.T
        # A global translation cancels in every subset covariance. Subtract it
        # before building the cross Gram, especially for shifted generators.
        self.projected = (generated - generated.mean(axis=0)) @ reference.factor.T
        self.cross_gram = self.projected @ self.projected.T
        self.max_cross_rank = min(generated.shape[1], len(reference.factor) - 1)

    def fid(self, indices):
        indices = np.asarray(indices)
        if indices.ndim != 1 or indices.size < 2 or indices.dtype.kind not in "iu":
            raise ValueError("Use a one-dimensional integer index with at least two rows")
        if indices.min() < 0 or indices.max() >= len(self.gram):
            raise ValueError("Generated feature index out of bounds")

        n = len(indices)
        block = np.ix_(indices, indices)
        gram = self.gram[block]
        mean_distance = float(gram.mean())
        trace_sum = float(gram.trace())
        trace = (trace_sum - n * mean_distance) / (n - 1)
        eps = np.finfo(np.float64).eps
        if min(mean_distance, trace) <= 64 * eps * trace_sum:
            # Large translations or exact repeats can cancel one of these
            # differences. Recompute the small term in feature space.
            offsets = self.offsets[indices]
            delta = offsets.mean(axis=0)
            centered = offsets - delta
            mean_distance = float(np.vdot(delta, delta))
            trace = float(np.vdot(centered, centered)) / (n - 1)

        cross = self.cross_gram[block]
        row_mean = cross.mean(axis=1)
        centered = (cross - row_mean[:, None] - row_mean[None, :] + row_mean.mean()) / (n - 1)
        values = eigvalsh(centered, check_finite=False)
        # Remove the exact nullspace from centering, repeated draws and the
        # feature dimensions. Taking square roots magnifies roundoff near zero.
        rank = min(self.max_cross_rank, len(np.unique(indices)) - 1)
        tolerance = 64 * eps * n * np.max(np.abs(cross)) / (n - 1)
        if rank == 0:
            cross_trace = 0.0
        elif values[0] < -tolerance or values[-rank] <= tolerance:
            # With further rank loss (e.g. duplicate feature rows at distinct
            # indices), use the unsquared row factor to resolve tiny singular values.
            projected = self.projected[indices]
            centered = (projected - projected.mean(axis=0)) / np.sqrt(n - 1)
            cross_trace = float(svdvals(centered, check_finite=False).sum())
        else:
            cross_trace = float(np.sqrt(values[-rank:]).sum())
        fid = mean_distance + trace + self.reference_trace - 2 * cross_trace
        return float(fid)
