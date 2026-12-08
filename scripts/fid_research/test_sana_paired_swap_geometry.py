import unittest

import numpy as np

import sana_paired_swap_geometry as experiment


class SwapGeometryTests(unittest.TestCase):
    def test_orientation_and_numeric_derivative(self):
        rng=np.random.default_rng(30)
        x,y,r=(rng.normal(size=(8,12)) for _ in range(3))
        d=experiment.measured(x,y,r)
        rev=experiment.measured(y,x,r)
        np.testing.assert_allclose(list(rev.values()),list(experiment.complement(d).values()),atol=1e-9)
        np.testing.assert_allclose(experiment.numerical(x,y,r),[d['f'],d['b']],atol=1e-6)
        self.assertEqual(d['reverse'],-d['b'])

    def test_translation_and_identity(self):
        rng=np.random.default_rng(12)
        x,r=(rng.normal(size=(6,10)) for _ in range(2))
        t=np.linspace(-.15,.2,10)
        d=experiment.measured(x,x+t,r)
        np.testing.assert_allclose([d['q'],d['curvature'],d['reversible']],[t@t,t@t,d['delta']],atol=1e-9)
        z=experiment.measured(x,x,r)
        self.assertEqual(z['f'],0.)
        self.assertEqual(z['reverse'],0.)
        self.assertEqual(z['q'],0.)

    def test_root_term_can_make_total_curvature_negative(self):
        x=np.array([[-1.],[1.]])
        d=experiment.measured(x,-x,3*x)
        self.assertLess(d['curvature'],0.)
        self.assertGreater(d['q'],0.)
        self.assertGreater(d['f'],0.)
        self.assertAlmostEqual(d['reversible'],d['delta'])
        np.testing.assert_allclose([d['q'],d['curvature']],[8.,-16.],atol=1e-8)

    def test_common_reproducible_masks_and_row_permutation(self):
        rng=np.random.default_rng(3)
        x,y,r=(rng.normal(size=(12,20)) for _ in range(3))
        masks=experiment.masks('train',len(x))
        np.testing.assert_array_equal(masks,experiment.masks('train',len(x)))
        self.assertEqual(len(masks),128)
        self.assertFalse(np.array_equal(masks,experiment.masks('fresh',len(x))))
        mask=masks[1]
        a,b=experiment.swap(x,y,mask)
        np.testing.assert_array_equal(a[mask],y[mask])
        np.testing.assert_array_equal(b[~mask],y[~mask])
        ix=rng.permutation(len(x))
        xx,yy=experiment.swap(x[ix],y[ix],mask[ix])
        np.testing.assert_allclose(list(experiment.measured(xx,yy,r[::-1]).values()),
                                   list(experiment.measured(a,b,r).values()),atol=1e-8)
        with self.assertRaises(ValueError):
            experiment.swap(x,y,mask.astype(float))


if __name__=='__main__':
    unittest.main()
