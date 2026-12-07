"""Numerical checks for the projected Bures moment kernel and paired supervision."""
import hashlib
import json
from itertools import product
from pathlib import Path
import unittest

import numpy as np
from scipy.linalg import eigvalsh

from local_bures_kernel import LocalBuresKernel


def direct_gram(metric, x, y):
    dx, dy = x-metric.mean, y-metric.mean
    a, b = dx @ metric.basis, dy @ metric.basis
    denominator = metric.eigenvalues[:, None]+metric.eigenvalues[None, :]
    left = np.einsum('ni,nj->nij', a, a)
    right = np.einsum('ni,nj->nij', b, b)
    return dx @ dy.T + .5*(left/denominator).reshape(len(a), -1) @ right.reshape(len(b), -1).T


class LocalBuresTest(unittest.TestCase):
    def test_gram_and_orthogonal_mean(self):
        rng = np.random.default_rng(11)
        r, x, y = (rng.normal(size=(n, 8)) for n in [17, 9, 7])
        m = LocalBuresKernel(r, rank=3)
        self.assertEqual(m.features(x).shape, (9, 8+6))
        np.testing.assert_allclose(m.gram(x, y), direct_gram(m, x, y), atol=1e-13)
        d = rng.normal(size=8)
        d -= m.basis @ (m.basis.T @ d)
        delta = m.features(x+d).mean(0)-m.features(x).mean(0)
        self.assertAlmostEqual(float(delta @ delta), float(d @ d), places=12)
        for bad_rank in (0, 9, .5):
            with self.assertRaises(ValueError):
                LocalBuresKernel(r, bad_rank)
        with self.assertRaises(ValueError):
            LocalBuresKernel(np.ones((10, 5)), rank=1)

    def test_local_gaussian_fid(self):
        # Use a finite support with exactly the desired population first and
        # second moments. A separate PCA anchor estimates C with ddof=1.
        rng = np.random.default_rng(19)
        d = 6
        mean = rng.normal(size=d)
        shift = rng.normal(size=d)/4
        variances = np.linspace(.3, 2.5, d)
        cv = np.diag(variances)
        root = np.diag(np.sqrt(variances))
        h = rng.normal(size=(d, d)) / (2*d)
        h = h + h.T

        def support(mu, cov):
            l = np.linalg.cholesky(cov)
            points = np.sqrt(d)*l.T
            return mu + np.concatenate((points, -points))

        ref = support(mean, cv)
        basis = LocalBuresKernel(support(mean, cv*(2*d-1)/(2*d)), rank=d)
        tangent = shift @ shift + .5*np.sum(h*h/(variances[:, None]+variances[None, :]))
        second_difference = 0.
        for sign in (-1, 1):
            t = sign*.001
            perturbed = cv + t*h
            x = support(mean+t*shift, perturbed)
            gap = basis.features(x).mean(0) - basis.features(ref).mean(0)
            exact_fid = (t*t*(shift @ shift) + np.trace(cv+perturbed)
                         - 2*np.sqrt(eigvalsh(root @ perturbed @ root)).sum())
            self.assertLess(abs(gap @ gap - exact_fid) / t**2, 2e-3)
            second_difference += .5*exact_fid/t**2
        self.assertAlmostEqual(second_difference, tangent, places=6)

    def test_paired_diagonal_free_estimate(self):
        rng = np.random.default_rng(7)
        r, b, h = (rng.normal(size=(n, 5)) for n in (12, 6, 6))
        c = b + h*.35
        basis = LocalBuresKernel(r, rank=4)
        score = basis.paired(np.tile(c, (2, 1)), np.tile(b, (2, 1)), b, r)
        vals = [score([i, len(b)+j]) for i, j in product(range(len(b)), repeat=2)]
        mr, mb, mc = (basis.features(v).mean(0) for v in (r, b, c))
        self.assertAlmostEqual(np.mean(vals), (mc-mr)@(mc-mr)-(mb-mr)@(mb-mr), places=12)
        self.assertEqual(basis.paired(b, b, b, r)([3, 1, 4]), 0.)
        for ix in ([0, 0], [1], [6, 12], [-1, 2]):
            with self.assertRaises(ValueError):
                score(ix)

    def test_registered_training_real_spectrum(self):
        root = Path(__file__).resolve().parents[2]
        receipt = root/'results/fid_protocol/real_fit2500/real_fit2500.json'
        if not receipt.exists():
            self.skipTest('Local real training bank has not been prepared')
        lock = json.loads(receipt.read_text())
        archive = root/lock['cache']
        if not archive.exists():
            self.skipTest('Local 2500 training features have not been materialized')
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), lock['sha256'])
        with np.load(archive, allow_pickle=False) as bank:
            r = bank['features']
        self.assertEqual(r.shape, (2500, 2048))
        basis = LocalBuresKernel(r, rank=64)
        x, y = r[:17], r[17:31]
        self.assertEqual(basis.features(x).shape, (17, 4128))
        np.testing.assert_allclose(basis.gram(x, y), direct_gram(basis, x, y), atol=5e-12, rtol=1e-12)


if __name__ == '__main__':
    unittest.main()
