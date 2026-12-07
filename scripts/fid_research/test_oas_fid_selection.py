"""Check the sample-span implementation against full feature-space OAS covariances."""
import unittest

import numpy as np
from scipy.linalg import sqrtm

from oas_fid_selection import oas_terms


def dense(x, y):
    def covariance(z):
        n, d = z.shape
        a = z - z.mean(axis=0)
        s = a.T @ a / (n-1)
        scale = np.trace(s)/d
        t2 = np.trace(s @ s)
        denom = (n - 2/d) * (t2 - d * scale**2)
        alpha = min(1., ((1 - 2/d) * t2 + (d*scale)**2)/denom) if denom > 0 and d > 1 else 1.
        return (1-alpha)*s + alpha*scale*np.eye(d)
    a, b = covariance(x), covariance(y)
    root = sqrtm(a)
    cross = sqrtm(root @ b @ root)
    return float(np.square(x.mean(axis=0)-y.mean(axis=0)).sum() + np.trace(a + b - 2*cross).real)


class TestShrinkageFID(unittest.TestCase):
    def test_low_and_full_rank(self):
        rng = np.random.default_rng(2026)
        for d, n, m in ((59,9,12), (12,19,15), (1,5,7)):
            with self.subTest(d=d):
                x = rng.normal(size=(n,d)) * np.linspace(.2,3.,d)
                y = rng.normal(size=(m,d)) + .25
                result = oas_terms(x@x.T, y@y.T, x@y.T, d)
                self.assertAlmostEqual(result["distance"], dense(x,y), places=9)
                self.assertAlmostEqual(result["distance"], oas_terms(y@y.T, x@x.T, y@x.T, d)["distance"], places=9)

    def test_constant_distribution(self):
        x = np.ones((6,11))
        y = np.ones((4,11))*2
        result = oas_terms(x@x.T, y@y.T, x@y.T, 11)
        self.assertEqual(result["joint_rank"], 0)
        self.assertEqual(result["covariance"], 0)
        self.assertEqual(result["distance"], 11)


if __name__ == "__main__":
    unittest.main()
