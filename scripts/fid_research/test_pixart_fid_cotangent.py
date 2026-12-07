"""CPU regression checks for the terminal FID cotangent."""
import unittest

import numpy as np

from pixart_fid_cotangent import fid_cotangent
from search_fid_features import fid_terms


class CotangentTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2002)

    def check_difference(self, x, y):
        direction = self.rng.normal(size=x.shape)
        eps = 1e-5
        value, grad = fid_cotangent(x, y)
        self.assertAlmostEqual(value, fid_terms(x, y)['fid'], places=10)
        plus = fid_terms(x + eps * direction, y)['fid']
        minus = fid_terms(x - eps * direction, y)['fid']
        # Central slopes at extra rank losses choose a symmetric directional
        # slope. One-sided slopes can differ at this nonsmooth point.
        np.testing.assert_allclose((plus - minus) / (2 * eps), np.vdot(grad, direction), atol=2e-6, rtol=2e-5)
        np.testing.assert_allclose(grad.sum(0), 2 * (x.mean(0) - y.mean(0)), atol=4e-15)

    def test_full_rank_and_centered_low_sample_count(self):
        for n, m, d in ((7, 11, 3), (7, 11, 21), (11, 7, 21)):
            self.check_difference(self.rng.normal(size=(n, d)), self.rng.normal(size=(m, d)))

    def test_constant_and_rank_one_generated_bank(self):
        y = self.rng.normal(size=(12, 9))
        self.check_difference(np.full((18, 9), 0.3), y)
        self.check_difference(self.rng.normal(size=(8, 1)) @ self.rng.normal(size=(1, 9)), y)

    def test_translated_reference_and_shared_shift(self):
        x, shift = self.rng.normal(size=(13, 17)), self.rng.normal(size=17)
        y = x + shift
        self.check_difference(x, y)
        value, grad = fid_cotangent(x, y)
        np.testing.assert_allclose(value, np.vdot(shift, shift), atol=1e-12)
        np.testing.assert_allclose(grad, np.broadcast_to(-2 * shift / len(x), x.shape), atol=1e-13)
        shifted_value, shifted_grad = fid_cotangent(x + 20, y + 20)
        np.testing.assert_allclose(shifted_grad, grad, atol=1e-13)
        self.assertAlmostEqual(shifted_value, value, places=10)

    def test_invalid_inputs(self):
        x = np.ones((8, 9))
        for bad in [x[:1], x[:, :8], x[0], x + np.nan, x.astype(complex)]:
            with self.assertRaises(ValueError):
                fid_cotangent(x, bad)


if __name__ == '__main__':
    unittest.main()
