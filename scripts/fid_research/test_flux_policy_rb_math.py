"""Enumerate true hard-image route objectives and gradients at small dimension."""
from itertools import product
import unittest

import numpy as np
from scipy.special import expit

from flux_policy_rb_math import coordinate_gradient, optimize, routed, switch_costs
from sana_budget_fid_math import FixedReference
from verify_deployment_table import gaussian_fid


class PolicyExpectation(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(351)
        self.n = 5
        self.real = rng.normal(size=(17,7))
        self.images = rng.normal(size=(self.n*2,7))
        self.bank = FixedReference(self.real).bind(self.images)
        self.low = np.arange(self.n)
        self.high = self.low+self.n
        self.x = rng.normal(size=(self.n,3))
        self.beta = np.array([-.45,.12,.25])

    def expectation(self,beta):
        probs = expit(self.x@beta)
        value,grad,rb = 0.,np.zeros(len(beta)),np.zeros(len(beta))
        for mask in product((False,True),repeat=self.n):
            mask = np.array(mask)
            weight = np.prod(np.where(mask,probs,1-probs))
            raw = self.images[np.where(mask,self.high,self.low)]
            score = gaussian_fid(raw,self.real)
            self.assertAlmostEqual(score,routed(self.bank,self.low,self.high,mask),places=7)
            value += weight*score
            grad += weight*score*(self.x.T@(mask-probs))
            rb += weight*coordinate_gradient(self.bank,self.low,self.high,self.x,beta,mask,np.arange(self.n))
        return value,grad,rb

    def test_exact_rb_gradient_matches_all_hard_routes_and_finite_difference(self):
        _,grad,rb = self.expectation(self.beta)
        np.testing.assert_allclose(grad,rb,atol=3e-9,rtol=1e-8)
        for i,unit in enumerate(np.eye(len(self.beta))):
            h = 1.e-5
            fd = (self.expectation(self.beta+h*unit)[0]-self.expectation(self.beta-h*unit)[0])/(2*h)
            self.assertAlmostEqual(grad[i],fd,places=8)

    def test_coordinate_conditioning_and_uniform_subset_rescaling(self):
        m = np.array([1,0,1,1,0],bool)
        whole = coordinate_gradient(self.bank,self.low,self.high,self.x,self.beta,m,self.low)
        partial = []
        for j in self.low:
            _,first = switch_costs(self.bank,self.low,self.high,m,[j])
            replace = m.copy()
            replace[j] = not replace[j]
            _,other = switch_costs(self.bank,self.low,self.high,replace,[j])
            np.testing.assert_allclose(first,other,atol=1e-12)
            partial.append(coordinate_gradient(self.bank,self.low,self.high,self.x,self.beta,m,np.array([j])))
        np.testing.assert_allclose(np.mean(partial,axis=0),whole,atol=1e-12)

    def test_identical_images_have_zero_fid_credit(self):
        const = FixedReference(self.real).bind(np.tile(self.images[:self.n],(2,1)))
        d = coordinate_gradient(const,self.low,self.high,self.x,self.beta,self.low%2>0,self.low)
        np.testing.assert_allclose(d,0.,atol=1e-12)
        head,_ = optimize(const,self.low,self.high,self.x,16,steps=4,contexts=2,coordinates=3,dims=2)
        np.testing.assert_allclose(self.x@head['weights']+head['intercept'],0.,atol=1e-10)

if __name__ == '__main__':
    unittest.main()
