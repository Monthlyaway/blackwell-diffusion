"""Small dense Gaussian FID oracles and invariants for the repeated-generation estimator."""
import unittest

import numpy as np

from sana_repeated_fid_math import score_passes


def dense_covariance(x):
    centered = x - x.mean(axis=0)
    return centered.T @ centered / (len(x) - 1)


def psd_sqrt(covariance):
    eig, vec = np.linalg.eigh((covariance + covariance.T) * 0.5)
    return (vec * np.sqrt(np.maximum(eig, 0))) @ vec.T


def dense_fid(mean, covariance, y):
    target = dense_covariance(y)
    root = psd_sqrt(target)
    return float(np.square(mean - y.mean(axis=0)).sum() + np.trace(covariance) + np.trace(target)
                 - 2 * np.trace(psd_sqrt(root @ covariance @ root)))


class RepeatedMomentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(173)
        self.x = rng.normal(size=(8, 3))
        self.xx = rng.normal(size=(8, 3)) * [0.4, 3.5, 1] + [1.5, -2, 0.6]
        self.y = rng.normal(size=(8, 3))

    def test_dense_moments_and_decomposition(self):
        a, b, y = self.x, self.xx, self.y
        got = score_passes(a, b, y)
        self.assertEqual(set(got), {'pass_fids','mean_fid','moment_fid','jensen_gap','mean_gap','covariance_gap'})
        for x, fid in zip((a, b), got['pass_fids']):
            self.assertAlmostEqual(fid, dense_fid(x.mean(0), dense_covariance(x), y), places=10)
        b_score = dense_fid((a.mean(0) + b.mean(0))/2, (dense_covariance(a) + dense_covariance(b))/2, y)
        self.assertAlmostEqual(got['moment_fid'], b_score, places=10)
        self.assertAlmostEqual(got['mean_fid'], np.mean(got['pass_fids']))
        self.assertAlmostEqual(got['mean_gap'], np.square(a.mean(0)-b.mean(0)).sum()/4)
        self.assertGreater(got['covariance_gap'], 0)
        self.assertAlmostEqual(got['jensen_gap'], got['mean_gap'] + got['covariance_gap'])
        both = np.vstack((a,b))
        self.assertGreater(abs(b_score-dense_fid(both.mean(0), dense_covariance(both), y)), 1e-4)
        midpoint = (a+b)/2
        self.assertGreater(abs(b_score-dense_fid(midpoint.mean(0), dense_covariance(midpoint), y)), 1e-4)

    def test_repeated_singular_and_constant(self):
        # More columns than samples and one nonzero covariance direction.
        u = np.outer(self.x[:4,0], [2,3,-1,0,4,5])
        v = np.outer(self.y[:4,0], [2,3,-1,0,4,5])
        one = score_passes(u,u.copy(),v)
        self.assertEqual(one['pass_fids'], [one['moment_fid']]*2)
        self.assertEqual(one['jensen_gap'], 0)
        z = score_passes(u,-u,v)
        self.assertAlmostEqual(z['covariance_gap'],0)
        self.assertAlmostEqual(z['mean_gap'], np.square(u.mean(0)).sum())
        const = score_passes(np.zeros((2,1)),np.full((2,1),4.),np.full((2,1),1.))
        self.assertEqual(const,dict(pass_fids=[1.,9.],mean_fid=5.,moment_fid=1.,jensen_gap=4.,mean_gap=4.,covariance_gap=0.))

    def test_order_and_translation(self):
        shift = np.array([100,-150,40])
        original = score_passes(self.x,self.xx,self.y)
        variant = score_passes(self.xx[::-1]+shift,np.roll(self.x,2,axis=0)+shift,self.y[::-1]+shift)
        np.testing.assert_allclose(variant['pass_fids'][::-1], original['pass_fids'], rtol=1e-10, atol=1e-12)
        for name in set(original)-{'pass_fids'}:
            self.assertAlmostEqual(variant[name],original[name],places=10)
        offset = score_passes(self.x,self.x+shift,self.y)
        self.assertAlmostEqual(offset['mean_gap'],np.square(shift).sum()/4)
        self.assertAlmostEqual(offset['covariance_gap'],0)

    def test_invalid_inputs(self):
        for bad in (self.x[:-1],self.x[:,1:],self.x.ravel(),self.x+np.inf,self.x+np.nan,self.x.astype(complex)):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                score_passes(self.x,bad,self.y)
        for shape in ((1,4),(5,0),(0,4)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                score_passes(*[np.zeros(shape)]*3)
        with self.assertRaises(ValueError):
            score_passes(self.x,self.xx,self.y[:-1])


if __name__=='__main__':
    unittest.main()
