"""Checks for balanced channel projection, scale epilogue and captured-response analysis."""
from types import SimpleNamespace
import unittest

import torch

import sana_public_channel_scale as study


class ChannelResponseTests(unittest.TestCase):
    def test_channel_projection_orthogonality_and_cfg_balance(self):
        # The two large terms with opposite sign add only orthogonal energy. Three sampled
        # positive rows still receive the same total mass as a single negative row.
        x = torch.tensor([[[[2.,1.,0.],[2.,1.,0.],[2.,1.,0.],[2.,1.,0.]]]])
        e = torch.tensor([[[[4.,1.,5.],[2.,3.,5.],[4.,3.,5.],[6.,3.,5.]]]])
        b = [torch.tensor([0]), torch.tensor([1,2,3])]
        m = study.channel_moments(x,e,b)
        self.assertTrue(torch.equal(m['slope'],torch.tensor([2.,2.,0.],dtype=torch.double)))
        self.assertTrue(torch.allclose(m['parallel']+m['orthogonal'],m['ee']))
        self.assertTrue(torch.allclose(m['orthogonal'],torch.tensor([4./3,1.,25.],dtype=torch.double)))
        self.assertTrue(torch.equal(m['cov_xe'],torch.zeros(3,dtype=torch.double)))
        baseline = torch.tensor([.5,.75,1.])
        self.assertTrue(torch.equal(study.fit_scale(baseline,m),m['slope'].float()))
        clipped = study.fit_scale(baseline,{'slope':-3*baseline})
        self.assertTrue(((baseline+clipped)>0).all())

    def test_scale_changes_only_main_branch_before_rank_and_bias(self):
        p = SimpleNamespace(bias=torch.tensor([5.,-2.],dtype=torch.bfloat16),up=torch.tensor([[3.],[-2.]]))
        main = torch.tensor([[8.,-4.],[0.,0.]])
        rank = torch.tensor([[2.],[3.]])
        shape = (1,1,2,2)
        for scale in [torch.tensor([.25,1.]),torch.tensor([1.,2.])]:
            result = study.output_for_scale(p,(main,rank,shape),scale)
            expect = (main*scale+p.bias)+(rank@p.up.T)
            self.assertTrue(torch.equal(result.flatten(0,2),expect.bfloat16()))
        self.assertFalse(torch.equal(study.output_for_scale(p,(main,rank,shape),torch.tensor([2.,2.])),
                                    2*study.output_for_scale(p,(main,rank,shape),torch.ones(2))))


if __name__ == '__main__':
    unittest.main()
