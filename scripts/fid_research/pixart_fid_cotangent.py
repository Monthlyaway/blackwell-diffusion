"""Empirical Gaussian FID and its sample-space cotangent for generated features."""
from __future__ import annotations

import numpy as np


def fid_cotangent(generated: np.ndarray, reference: np.ndarray) -> tuple[float, np.ndarray]:
    """Return FID and d(FID)/d(generated), with unbiased sample covariances.

    With centered samples A and B scaled by 1/sqrt(n-1) and 1/sqrt(m-1),
    covariance FID is ||A||² + ||B||² - 2 ||ABᵀ||_* . For ABᵀ = U S Vᵀ,
    the nuclear-norm derivative on its support is U_r V_rᵀ. At an additional
    rank loss the nuclear norm can be nonsmooth. We choose zero on its null
    spaces, the minimum Frobenius norm nuclear-norm subgradient. Apply the
    centering projection and covariance scaling to map back to feature rows.
    """
    x, y = np.asarray(generated), np.asarray(reference)
    if (x.ndim != 2 or y.ndim != 2 or x.shape[1] == 0 or x.shape[1] != y.shape[1]
            or min(len(x), len(y)) < 2 or x.dtype.kind not in 'fiu' or y.dtype.kind not in 'fiu'):
        raise ValueError('Expected two real sample matrices with the same nonzero feature width and >=2 rows each')
    x, y = x.astype(np.float64, copy=False), y.astype(np.float64, copy=False)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('FID features must be finite')
    # Center relative to the first row to retain exact zero for constant banks,
    # including when a repeated floating-point value has an inexact sample mean.
    dx, dy = x - x[0], y - y[0]
    mx, my = dx.mean(0), dy.mean(0)
    delta = (x[0] - y[0]) + (mx - my)
    scale = np.sqrt(len(x) - 1)
    a, b = (dx - mx) / scale, (dy - my) / np.sqrt(len(y) - 1)
    u, s, vh = np.linalg.svd(a @ b.T, full_matrices=False)
    ta, tb = float(np.vdot(a, a)), float(np.vdot(b, b))
    covariance = max(0.0, (ta + tb) - 2 * s.sum())
    fid = float(np.vdot(delta, delta) + covariance)
    # The centered Gram matrix has rank <= min(n-1,m-1,d). Use a tolerance
    # accounting for formation of ABᵀ even if A and B are nearly orthogonal.
    cutoff = np.finfo(np.float64).eps * max(len(x), len(y), x.shape[1]) * np.sqrt(ta) * np.sqrt(tb)
    rank = int(np.count_nonzero(s > cutoff))
    polar = u[:, :rank] @ vh[:rank]
    centered = (2 / scale) * (a - polar @ b)
    gradient = centered - centered.mean(0) + (2 / len(x)) * delta
    return fid, gradient
