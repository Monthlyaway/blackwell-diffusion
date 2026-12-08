"""Small CPU regression checks for antithetic genuine-endpoint selection."""
import unittest

import numpy as np

from sana_coupled_prefix_score import evaluate
from verify_deployment_table import gaussian_fid


class CoupledPrefixScore(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(345)
        real,a,b=rng.normal(size=(3,12,20))
        self.values=dict(ref=real,a_stock=a,b_stock=b,a_candidate=a+.06,b_candidate=b+.06)

    def test_mask_orientation_and_marginals(self):
        out=evaluate(self.values,draws=9,seed=17)
        masks=np.random.Generator(np.random.PCG64(17)).integers(2,size=(9,12),dtype=np.uint8).astype(bool)
        measured=[]
        for mask in masks:
            row=[]
            for role in ('stock','candidate'):
                for pick in (mask,~mask):
                    pixels=np.where(pick[:,None],self.values['a_'+role],self.values['b_'+role])
                    row.append(gaussian_fid(pixels,self.values['ref']))
            measured.append(row)
        np.testing.assert_allclose(measured,out['orientations_fid'],rtol=0,atol=1e-10)
        self.assertLess(out['antithetic_max_absolute_mean_residual'],1e-10)
        for mode in ('matched','complementary'):
            self.assertEqual(out[mode]['independent_draws'],9)
            self.assertEqual(out[mode]['all_orientations']['n_orientations'],18)
        self.assertAlmostEqual(out['matched']['all_orientations']['mean'],
                               out['complementary']['all_orientations']['mean'],places=12)

    def test_no_physical_change(self):
        v=dict(self.values, a_candidate=self.values['a_stock'],b_candidate=self.values['b_stock'])
        out=evaluate(v,draws=7)
        self.assertEqual(out['matched']['all_orientations']['sd'],0)
        self.assertGreater(out['complementary']['all_orientations']['sd'],0)

    def test_identical_prefixes(self):
        v=dict(self.values, b_stock=self.values['a_stock'],b_candidate=self.values['a_candidate'])
        out=evaluate(v,draws=7)
        self.assertEqual(out['matched'],out['complementary'])


if __name__=='__main__':
    unittest.main()
