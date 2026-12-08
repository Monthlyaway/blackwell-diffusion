import unittest
import numpy as np

from sana_repeated_stock400 import cross_statistics


class RepeatedStock(unittest.TestCase):
    def test_disjoint_alignment_excludes_shared_stock_half_distance(self):
        s = np.array([[[1., 3.]], [[2., 5.]], [[2., 2.]]])
        x = np.array([[2., 4.]])
        b = np.array([[1., 2.]])
        r = cross_statistics(s,x,b)
        shared = ((x-s)*(b-s)).sum(axis=2).mean(axis=0)
        np.testing.assert_allclose(shared-r['independent_alignment'],r['stock_variance'])
        self.assertAlmostEqual(r['stock_variance'][0],8./3)
        reversed_result = cross_statistics(s[::-1],x,b)
        for key in r:
            np.testing.assert_allclose(r[key],reversed_result[key])

    def test_zero_run_noise_reduces_to_squared_intervention(self):
        rng=np.random.default_rng(18)
        stock=rng.normal(size=(7,3))
        candidate=rng.normal(size=stock.shape)
        teacher=rng.normal(size=stock.shape)
        r=cross_statistics(np.stack([stock]*3),candidate,teacher)
        np.testing.assert_array_equal(r['stock_variance'],np.zeros(len(stock)))
        np.testing.assert_allclose(r['excess_displacement_energy'],np.square(candidate-stock).sum(1))
        np.testing.assert_allclose(r['squared_distance_to_bf16_change'],
                                   r['excess_displacement_energy']-2*r['independent_alignment'])


if __name__=='__main__':
    unittest.main()
