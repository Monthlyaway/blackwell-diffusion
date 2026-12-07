"""Full unscaled cubic-polynomial KID with an analytic gradient for generated features."""
import numpy as np


def sample_matrix(x):
    x = np.asarray(x)
    if x.ndim != 2 or len(x) < 2 or not x.shape[1] or x.dtype.kind not in 'fiu' or not np.isfinite(x).all():
        raise ValueError('Expected a finite real matrix with at least two feature vectors')
    return x.astype(np.float64, copy=False)


class CubicKID:
    """Cache the fixed real-real term; every within-domain diagonal is excluded."""
    def __init__(self, real):
        self.real = sample_matrix(real)
        m, d = self.real.shape
        base = 1 + self.real @ self.real.T/d
        np.fill_diagonal(base, 0.)
        self.real_term = float(np.power(base,3).sum()/(m*(m-1)))

    def _bases(self, generated):
        x = sample_matrix(generated)
        if x.shape[1] != self.real.shape[1]:
            raise ValueError('Generated and real features have different widths')
        within = 1 + x @ x.T/x.shape[1]
        np.fill_diagonal(within, 0.)
        return x, within, 1 + x @ self.real.T/x.shape[1]

    def _score(self, within, cross):
        n = len(within)
        return float(np.power(within,3).sum()/(n*(n-1)) + self.real_term - 2*np.power(cross,3).mean())

    def score(self, generated):
        _, within, cross = self._bases(generated)
        return self._score(within,cross)

    def score_gradient(self, generated):
        """For k=(1+x·y/d)^3, dk/dx=(3/d)(1+x·y/d)^2 y.

        Each generated-generated distinct pair enters in both orders. The
        generated-real denominator is n*m and includes every cross pair.
        """
        x, within, cross = self._bases(generated)
        n,d = x.shape
        gradient = 6/(n*d)*(np.square(within) @ x/(n-1) - np.square(cross) @ self.real/len(self.real))
        return self._score(within,cross), gradient
