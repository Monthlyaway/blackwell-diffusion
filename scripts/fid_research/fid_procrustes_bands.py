"""Attribute empirical FID to feature subspaces under one full Gaussian coupling."""
import numpy as np
from scipy.linalg import eigh, svd

from block_gaussian_fid import _samples


def fit_real_basis(real):
    """Return sample-covariance PCA directions as columns in descending order."""
    real = _samples(real)
    centered = real - real.mean(axis=0)
    _, vectors = eigh(centered.T @ centered / (len(real) - 1),
                      driver='evd', check_finite=False)
    basis = vectors[:, ::-1].copy()
    peaks = np.abs(basis).argmax(axis=0)
    basis *= np.sign(basis[peaks, np.arange(basis.shape[1])])
    return basis


def _factor(samples):
    mean = samples.mean(axis=0)
    factor = (samples - mean) / np.sqrt(len(samples) - 1)
    if len(factor) > factor.shape[1]:
        # R alone has exactly the sample covariance as its Gram matrix.
        factor = np.linalg.qr(factor, mode='r')
    return mean, factor


def band_terms(x, y, basis, edges):
    """Partition mean and covariance FID in the column basis, with exclusive ends.

    One polar factor aligns the centered row factors A and B over all features.
    Its optimal covariance cost is ||A||² + ||B||² - 2 ||A Bᵀ||_*.
    The squared aligned residuals are then measured in each feature band.
    At a numerically null singular value the optimal coupling can be nonunique.
    Use zero cross-correlation on that subspace, retaining both marginal costs.
    """
    x, y = _samples(x), _samples(y)
    if x.shape != y.shape:
        raise ValueError('Generated and reference feature matrices must have equal shapes')
    d = x.shape[1]
    basis, edges = np.asarray(basis), np.asarray(edges)
    if (basis.shape != (d, d) or basis.dtype.kind not in 'fiu'
            or not np.isfinite(basis).all()):
        raise ValueError('Expected a finite, full, real feature basis')
    basis = basis.astype(np.float64, copy=False)
    if not np.allclose(basis.T @ basis, np.eye(d), rtol=0, atol=1e-7):
        raise ValueError('Feature basis must be orthonormal')
    if (edges.ndim != 1 or edges.dtype.kind not in 'iu' or len(edges) < 2
            or edges[0] != 0 or edges[-1] != d or np.any(edges[1:] <= edges[:-1])):
        raise ValueError('Band edges must partition all feature dimensions exactly once')

    mx, a = _factor(x)
    my, b = _factor(y)
    u, singular, vh = svd(a @ b.T, full_matrices=False, check_finite=False)
    # Bound roundoff in the product itself, including orthogonal supports
    # whose exact product vanishes before the SVD is even computed.
    tolerance = d * np.finfo(np.float64).eps * np.linalg.norm(a) * np.linalg.norm(b)
    rank = np.count_nonzero(singular > tolerance)
    left, right = u.T @ a, vh @ b
    residual = (left[:rank] - right[:rank]) @ basis
    covariance = np.einsum('ij,ij->j', residual, residual)
    if rank < len(singular):
        for tail in (left[rank:], right[rank:]):
            projected = tail @ basis
            covariance += np.einsum('ij,ij->j', projected, projected)
    mean = ((mx - my) @ basis) ** 2
    bands = []
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        m = float(mean[start:stop].sum())
        c = float(covariance[start:stop].sum())
        bands.append(dict(start=int(start), stop=int(stop), mean_squared_distance=m,
                          covariance_distance=c, fid=m+c))
    return bands
