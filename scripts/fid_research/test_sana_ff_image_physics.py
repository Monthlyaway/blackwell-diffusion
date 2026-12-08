"""CPU receiver and shape regressions for the native FF-UP FID-gradient fit."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

import sana_ff_image_cuda_vjp as exact
import sana_ff_image_physics as ff


class PhysicsTests(unittest.TestCase):
    def test_identity_gemm_excludes_naive_packed_order(self):
        rng = torch.Generator().manual_seed(7)
        target = torch.randn((2048,32),generator=rng).bfloat16()
        lut = ff.analytic_offsets()
        packed = torch.zeros_like(target,dtype=torch.float32).reshape(-1,8192)
        packed[:,lut.long()] = target.float().reshape(-1,8192)
        full = torch.zeros((2048,2240),dtype=torch.bfloat16)
        full[:,:32] = target
        with patch.object(ff.probe,'point_output',return_value=full):
            self.assertTrue(torch.equal(ff.hidden(dict(rank=packed),{},None,lut),target.float()))
            with self.assertRaisesRegex(ValueError,'rank layout'):
                ff.hidden(dict(rank=packed),{},None,torch.arange(8192))
            full[0,32]=1
            with self.assertRaisesRegex(ValueError,'rank layout'):
                ff.hidden(dict(rank=packed),{},None,lut)

    def test_native_rounding_allows_bf16_error_rejects_wrong_sign(self):
        rng = torch.Generator().manual_seed(11)
        base = torch.randn((128,96),generator=rng)
        expected = .08*torch.randn(base.shape,generator=rng)
        alt = (base+expected).bfloat16()
        g = torch.randn(base.shape,generator=rng)
        proof = ff.agreement(base.bfloat16(),alt,expected,g)
        self.assertGreater(proof['cosine'],.999)
        with self.assertRaisesRegex(ValueError,'rounding test'):
            ff.agreement(base.bfloat16(),alt,-expected,g)

    def test_directional_row_derivatives_reject_reversal(self):
        rows = [dict(probes={p:dict(actual_slope=float(i),predicted_slope=float(i)*.98,
                    observed_rms=2.,linear_rms=2.,error_rms=.01,rounding_rms_bound=.03,cosine=.99)
                    for p in ('teacher','rademacher')}) for i in (1,-2,4)]
        self.assertGreater(ff.direction_checks(rows)['teacher']['slope_row_cosine'],.999)
        for r in rows:
            r['probes']['rademacher']['actual_slope']*=-1
        with self.assertRaisesRegex(ValueError,'rademacher'):
            ff.direction_checks(rows)

    def test_original_batch_receiver_checks_pixels_and_routes_only_one_gradient(self):
        class Model(torch.nn.Module):
            def forward(self,x):
                return x.square()+x.mean(0,keepdim=True)
        full = torch.arange(24,dtype=torch.float32).view(8,3)
        receiver = exact.BatchRow(Model(),full,4)
        one = full[4:5].clone().requires_grad_()
        x = receiver(one)
        grad, = torch.autograd.grad(x.sum(),one)
        self.assertTrue(torch.equal(x,Model()(full)[4:5]))
        self.assertTrue(torch.equal(grad,2*one+.125))
        with self.assertRaisesRegex(ValueError,'clean resize'):
            receiver(one+1)
        with self.assertRaisesRegex(ValueError,'fixture'):
            exact.check_feature(x.detach(),np.zeros((1,3),dtype='float32'),'fixture')


if __name__=='__main__':
    unittest.main()
