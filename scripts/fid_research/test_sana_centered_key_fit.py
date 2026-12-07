import unittest

import torch

from sana_centered_key_fit import metrics, proposal, within_prompt


class CenteredKeysTest(unittest.TestCase):
    def test_prompt_means_and_singleton_branch_have_no_effect(self):
        x = torch.tensor([[100.,0.],[1.,3.],[5.,9.],[-100.,3.],[7.,8.]])
        counts = [(1,2),(1,1)]
        centered, weights = within_prompt(x,counts)
        expected = torch.tensor([[-2.,-3.],[2.,3.],[0.,0.]],dtype=torch.float64)
        torch.testing.assert_close(centered,expected)
        self.assertEqual(weights.tolist(),[.25,.25,.5])
        x[:3] += torch.tensor([12.,-5.])
        x[3:] += torch.tensor([8.,9.])
        x[0] = x[3] = 1000.
        torch.testing.assert_close(within_prompt(x,counts)[0],expected)

    def test_ridge_matches_explicit_prompt_intercepts(self):
        generator = torch.Generator().manual_seed(13)
        h = torch.randn(9,3,generator=generator,dtype=torch.float64)
        e = torch.randn(9,6,generator=generator,dtype=torch.float64)
        old = torch.randn(6,3,generator=generator).bfloat16()
        counts = [(1,2),(1,5)]
        got, lam = proposal(h,e,counts,old)
        indices = [1,2,4,5,6,7,8]
        intercepts = torch.tensor([[1.,0.]]*2+[[0.,1.]]*5,dtype=torch.float64)
        x = torch.cat([h[indices],intercepts],dim=1)
        w = torch.tensor([.25]*2+[.1]*5,dtype=torch.float64).sqrt()[:,None]
        ridge = torch.zeros(3,5,dtype=torch.float64)
        ridge[:,:3] = torch.eye(3)*lam**.5
        design = torch.cat([x*w,ridge])
        target = torch.cat([e[indices]*w, torch.zeros(3,6,dtype=torch.float64)])
        delta = torch.linalg.lstsq(design,target).solution[:3]
        torch.testing.assert_close(got,(old.double()+delta.T).bfloat16(),rtol=0,atol=0)
        estimate = metrics(e,counts)
        self.assertAlmostEqual(estimate['centered_positive_mse'],sum(estimate['by_prompt'])/2)
