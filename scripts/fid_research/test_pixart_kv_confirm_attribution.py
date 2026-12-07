"""Check feature-path allocation against direct FID cotangents on CPU."""
import unittest

import numpy as np

from pixart_fid_cotangent import fid_cotangent
from pixart_kv_confirm_attribution import PathFID, TOL, fid_terms, integrate, ranks


class PathTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(929)
        self.a=rng.normal(size=(12,20))
        self.b=self.a+.6*rng.normal(size=self.a.shape)
        self.real=rng.normal(size=self.a.shape)

    def test_row_derivative_matches_full_feature_cotangent(self):
        path=PathFID(self.a,self.b,self.real)
        d=self.b-self.a
        for t in (0.,.277,1.):
            value,grad=fid_cotangent(self.a+t*d,self.real)
            np.testing.assert_allclose(path.derivative(t),np.sum(d*grad,axis=1),atol=3e-10,rtol=3e-10)
            self.assertAlmostEqual(path.value(t),value,places=10)

    def test_nonzero_and_null_paths(self):
        v,audit=integrate(self.a,self.b,self.real)
        actual=fid_terms(self.b,self.real)["fid"]-fid_terms(self.a,self.real)["fid"]
        self.assertLess(abs(v.sum()-actual),TOL)
        reverse,reverse_audit=integrate(self.b,self.a,self.real)
        np.testing.assert_allclose(v,-reverse,atol=TOL,rtol=TOL)
        same,null=integrate(self.a,self.a,self.real)
        self.assertEqual(null["nodes"],0)
        self.assertTrue(np.array_equal(same,np.zeros(len(self.a))))

    def test_stratified_ties(self):
        g=[np.arange(4),np.arange(4,8)]
        x=np.array([2,2,3,4,100,100,101,99])
        np.testing.assert_allclose(ranks(x,g)@ranks(-x,g),-1,atol=1e-12)
        np.testing.assert_allclose(ranks(x,g),ranks(x+np.repeat([100,-100],4),g),atol=1e-12)


if __name__=="__main__":
    unittest.main()
