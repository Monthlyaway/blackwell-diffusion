"""Fit and realize four positive Euler widths from paired same-state velocity errors."""
from itertools import product

import numpy as np
from scipy.linalg import helmert


STOCK = np.full(4, 0.25)
LOWER = 0.1875
UPPER = 0.3125


def velocity_gram(native, teacher):
    """A 4×4 Gram over the packed latent coordinates on one prompt."""
    a, b = np.asarray(native), np.asarray(teacher)
    if a.shape != b.shape or a.ndim < 2 or a.shape[0] != 4 or a.size == 0:
        raise ValueError('Expected paired nonempty four-step velocities')
    residual = a.reshape(4, -1).astype(np.float64) - b.reshape(4, -1)
    if not np.isfinite(residual).all():
        raise ValueError('Nonfinite velocity residual')
    return residual @ residual.T / residual.shape[1]


def fit_widths(gram):
    """Minimize integrated squared residual on all faces of the bounded simplex."""
    g = np.asarray(gram, dtype=np.float64)
    if g.shape != (4, 4) or not np.isfinite(g).all():
        raise ValueError('Expected a finite four-step Gram matrix')
    scale = np.abs(g).max()
    if scale == 0:
        return STOCK.copy()
    g = g / scale
    if not np.allclose(g, g.T, rtol=0, atol=1e-12) or np.linalg.eigvalsh(g).min() < -1e-12:
        raise ValueError('Expected a symmetric positive semidefinite residual Gram')
    candidates = []
    for face in product((LOWER, None, UPPER), repeat=4):
        free = np.array([value is None for value in face])
        h = np.array([0. if value is None else value for value in face])
        n = int(free.sum())
        if n:
            # Orthogonal projection of the original uniform grid onto this face.
            h[free] = (1 - h.sum()) / n
            if n > 1:
                tangent = np.zeros((4, n - 1))
                tangent[free] = helmert(n).T
                curvature = tangent.T @ g @ tangent
                # Use an absolute eigenvalue cutoff in the normalized Gram units.
                # A constant residual has zero curvature on every sum-preserving face.
                eig, vec = np.linalg.eigh((curvature + curvature.T) / 2)
                positive = eig > 32 * np.finfo(float).eps
                basis = vec[:, positive]
                rhs = tangent.T @ (g @ h)
                h -= tangent @ (basis @ ((basis.T @ rhs) / eig[positive]))
        if abs(h.sum() - 1) < 1e-12 and (h >= LOWER - 1e-12).all() and (h <= UPPER + 1e-12).all():
            candidates.append((float(h @ g @ h), float(np.sum((h - STOCK) ** 2)), h))
    least = min(row[0] for row in candidates)
    near = [row for row in candidates if row[0] <= least + 32 * np.finfo(float).eps]
    return min(near, key=lambda row: row[1])[2].copy()


def physical_sigmas(widths):
    h = np.asarray(widths, dtype=np.float64)
    if (h.shape != (4,) or not np.isfinite(h).all() or abs(h.sum() - 1) > 1e-12
            or (h < LOWER - 1e-12).any() or (h > UPPER + 1e-12).any()):
        raise ValueError('Expected four bounded widths summing to one')
    return np.r_[1., 1. - np.cumsum(h[:-1]), 0.].astype(np.float32)
