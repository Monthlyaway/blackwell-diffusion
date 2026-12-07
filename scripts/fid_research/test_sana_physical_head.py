"""CPU fixtures exercise physical head capture layout, adjoint and velocity-metric rank restriction."""
from copy import deepcopy
import unittest

import numpy as np
import torch

import sana_physical_head_math as geom
from sana_physical_head_capture import head_input,round_bf16


class PhysicalHeadTest(unittest.TestCase):
    def test_cfg_adjoint_full_weight(self):
        torch.manual_seed(230)
        h=torch.randn(2,1024,9).bfloat16()
        w=torch.randn(32,9,dtype=torch.float64,requires_grad=True)
        g=torch.randn(1,32,32,32)
        y=h.double()@w.T
        # This is the continuous surrogate of the unchanged physical BF16 forward.
        raw=y.transpose(1,2).reshape(2,32,32,32)
        loss=((raw[0]+4.5*(raw[1]-raw[0]))*g[0]).sum()
        exact,=torch.autograd.grad(loss,w)
        np.testing.assert_allclose(geom.weight_vjp(g,h),exact.detach().numpy(),atol=1e-9)
        bf=y.detach().bfloat16()
        actual=geom.guided_head(bf)
        self.assertEqual(actual.dtype,torch.float32)
        torch.testing.assert_close(actual,(bf[0].float()+4.5*(bf[1].float()-bf[0].float())).T.reshape(1,32,32,32))

    def test_head_input_stride(self):
        h=torch.randn(2,13,17).transpose(1,2)
        restored=head_input({'hidden':h.contiguous()},list(h.stride()))
        self.assertEqual(restored.stride(),h.stride())
        self.assertTrue(torch.equal(restored,h))

    def test_rank_one_optimum_and_reparameterization(self):
        rng=np.random.default_rng(21)
        b=geom.row_basis(rng.normal(size=(4,13)))
        x=rng.normal(size=(123,4))@np.diag([.8,.6,2.,1.2])
        c=x.T@x/len(x)
        g=rng.normal(size=(4,13))
        rad=.19
        delta,s,_=geom.proposal(g,b,c,rad)
        m=delta@b
        self.assertEqual(np.linalg.matrix_rank(delta,tol=1e-9),1)
        np.testing.assert_allclose(m@b.T,delta,atol=1e-10)
        self.assertAlmostEqual(np.sqrt(np.square(x@m.T).mean()),rad)
        self.assertAlmostEqual(np.vdot(g,delta),-np.sqrt(4)*rad*s[0])
        rotation=np.linalg.qr(rng.normal(size=(4,4)))[0]
        reparam,_,_=geom.proposal(g,b@rotation,rotation.T@c@rotation,rad)
        np.testing.assert_allclose(reparam,delta,atol=1e-9)

    def test_hardware_rounding_and_terminal_only_wrapper(self):
        base=torch.nn.Linear(7,4,dtype=torch.bfloat16)
        fitted=deepcopy(base)
        with torch.no_grad():
            fitted.weight.copy_(round_bf16(base.weight.double()+.125))
        h=torch.randn(2,13,7).bfloat16()
        head=geom.TerminalHead(base,fitted)
        for _ in range(19):
            self.assertTrue(torch.equal(base(h),head(h)))
        self.assertTrue(torch.equal(fitted(h),head(h)))
        with self.assertRaises(ValueError):
            head(h)

    def test_null_metric_and_zero_signal(self):
        b=np.eye(3); c=np.diag([2.,1.,0.])
        delta,s,e=geom.proposal(np.zeros((3,3)),b,c,.4)
        self.assertTrue(np.array_equal(delta,np.zeros((3,3))))
        d,_,_=geom.proposal(np.eye(3),b,c,.4)
        self.assertTrue(np.array_equal(d[:,2],np.zeros(3)))


if __name__=='__main__':
    unittest.main()
