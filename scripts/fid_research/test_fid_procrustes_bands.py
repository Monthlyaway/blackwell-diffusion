"""Checks against dense Gaussian transport, singular banks and projected marginals."""
import unittest

import numpy as np

from fid_procrustes_bands import band_terms, fit_real_basis
from verify_deployment_table import gaussian_fid


def dense_displacements(x, y, basis):
    """Coordinate energies of (I-T) times a centered Gaussian under its optimal map."""
    def power(covariance, exponent):
        values, vectors = np.linalg.eigh(covariance)
        return (vectors * values**exponent) @ vectors.T

    cx, cy = np.cov(x.T), np.cov(y.T)
    root = power(cx, .5)
    inv = power(cx, -.5)
    transport = inv @ power(root @ cy @ root, .5) @ inv
    difference = np.eye(len(cx)) - transport
    residual = difference @ cx @ difference.T
    return np.diag(basis.T @ residual @ basis)


class ProcrustesBands(unittest.TestCase):
    def test_real_basis_descending(self):
        rng = np.random.default_rng(31)
        rows = rng.normal(size=(55, 8)) @ np.diag(1 + np.arange(8))
        basis = fit_real_basis(rows)
        cov = np.cov(rows.T)
        eigvals = np.linalg.eigvalsh(cov)[::-1]
        np.testing.assert_allclose(basis.T @ cov @ basis, np.diag(eigvals), atol=1e-12)
        np.testing.assert_allclose(basis.T @ basis, np.eye(8), atol=1e-12)

    def test_dense_transport_by_band_in_rotated_basis(self):
        rng = np.random.default_rng(18)
        x = rng.normal(size=(84, 10)) @ rng.normal(size=(10, 10))
        y = rng.normal(size=(84, 10)) + np.arange(10)
        basis = fit_real_basis(rng.normal(size=(60, 10)))
        cov = dense_displacements(x, y, basis)
        mean = ((x.mean(0) - y.mean(0)) @ basis)**2
        edges = [0, 2, 6, 10]
        terms = band_terms(x, y, basis, edges)
        for i, band in enumerate(terms):
            left, right = edges[i:i+2]
            self.assertEqual((band['start'], band['stop']), (left, right))
            self.assertAlmostEqual(band['covariance_distance'], sum(cov[left:right]), places=9)
            self.assertAlmostEqual(band['mean_squared_distance'], sum(mean[left:right]), places=9)
        total = gaussian_fid(x, y)
        self.assertAlmostEqual(sum(b['fid'] for b in terms), total, places=10)
        self.assertAlmostEqual(band_terms(x, y, basis, [0, 10])[0]['fid'], total, places=10)

    def test_sample_factor_and_invariance(self):
        rng = np.random.default_rng(40)
        x, y = rng.normal(size=(2, 9, 22))
        training = rng.normal(size=(65, 22)) @ np.diag(np.linspace(1., 4., 22))
        rotation = np.linalg.qr(rng.normal(size=(22, 22)))[0]
        edges = [0, 7, 15, 22]
        original = band_terms(x, y, fit_real_basis(training), edges)
        rotated = band_terms(x @ rotation, y @ rotation, fit_real_basis(training @ rotation), edges)
        for key in ('mean_squared_distance', 'covariance_distance', 'fid'):
            np.testing.assert_allclose([v[key] for v in original], [v[key] for v in rotated], atol=1e-10)
        self.assertAlmostEqual(sum(v['fid'] for v in original), gaussian_fid(x, y), places=10)

    def test_global_coupling_retains_cross_band_correlation(self):
        x = np.array([[1, 1], [-1, -1], [1, 0], [-1, 0], [0, 1], [0, -1]])
        y = x * [1, -1]
        terms = band_terms(x, y, np.eye(2), [0, 1, 2])
        np.testing.assert_array_equal(x.var(0), y.var(0))
        self.assertTrue(all(band['covariance_distance'] > 0.1 for band in terms))
        self.assertAlmostEqual(sum(b['fid'] for b in terms), gaussian_fid(x, y), places=12)

    def test_null_subspaces_and_constant_features(self):
        # Marginals lie on orthogonal supports. Zero cross-correlation on the
        # null part makes attribution invariant to row ordering and rotations.
        rng = np.random.default_rng(19)
        q = np.linalg.qr(rng.normal(size=(12, 12)))[0]
        basis = np.linalg.qr(rng.normal(size=(12, 12)))[0]
        x = rng.normal(size=(9, 1)) @ q[:1]
        y = rng.normal(size=(9, 1)) @ q[1:2]
        edges = [0, 3, 11, 12]
        actual = band_terms(x, y, basis, edges)
        traces = np.var(x @ basis, axis=0, ddof=1) + np.var(y @ basis, axis=0, ddof=1)
        for i, band in enumerate(actual):
            self.assertAlmostEqual(band['covariance_distance'], sum(traces[edges[i]:edges[i+1]]), places=12)
        shuffled = band_terms(y[[3, 5, 4, 2, 6, 8, 0, 1, 7]], x, basis, edges)
        np.testing.assert_allclose([b['fid'] for b in shuffled], [b['fid'] for b in actual], atol=1e-12)
        x = np.tile(np.arange(12.), (9, 1))
        y = x + 0.5
        parts = band_terms(x, y, basis, edges)
        self.assertEqual(sum(b['covariance_distance'] for b in parts), 0.)
        self.assertAlmostEqual(sum(b['fid'] for b in parts), 3.)

    def test_invalid_partitions_and_matrices(self):
        x = np.eye(4)
        for edges in ([0, 2, 2, 4], [1, 4], [0, 5], [0., 4.], [0, 3, 2, 4], []):
            with self.assertRaises(ValueError):
                band_terms(x, x, x, edges)
        with self.assertRaises(ValueError):
            band_terms(x, x[:-1], x, [0, 4])
        with self.assertRaises(ValueError):
            band_terms(x, x, np.ones_like(x), [0, 4])
        with self.assertRaises(ValueError):
            fit_real_basis(x * np.nan)


if __name__ == '__main__':
    unittest.main()
