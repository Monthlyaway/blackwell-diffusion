"""Independent CPU layout and gauge controls, without synthetic research outcomes."""
import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

import sana_cross_value_gauge as s


class CrossValueGauge(unittest.TestCase):
    def test_integer_depacking_matches_known_signed_and_group_scales(self):
        # Multiple input and output tiles exercise the two distinct interleavings.
        g=torch.Generator().manual_seed(29)
        codes=torch.randint(-8,8,(256,384),generator=g,dtype=torch.int32)
        scales=(torch.rand(256,6,generator=g)*2).bfloat16()
        self.assertTrue(torch.equal(s.int_words(s.PACK.pack_weight(codes.clone())),codes))
        self.assertTrue(torch.equal(s.int_scales(s.PACK.pack_scale(scales,64)),scales))

    def test_single_hot_basis_preserves_the_value_channel_through_attention(self):
        heads,width=2,3
        q=torch.tensor([[[1.,0,0,0,1,0],[0,0,1,1,0,0]]])
        k=torch.eye(6)
        v=(torch.arange(36).reshape(6,6)%9).float()
        d=torch.tensor([.5,2,4,8,16,.25])
        expected=[]
        for h in range(heads):
            cols=slice(h*width,(h+1)*width)
            a=(q[...,cols]@k[:,cols].T/width**.5).softmax(-1)
            expected.append(a@v[:,cols])
        y=torch.cat(expected,-1)
        self.assertTrue(torch.allclose(s.prior.sdpa(q,k,v,heads),y,atol=2e-6))
        self.assertTrue(torch.allclose(s.prior.sdpa(q,k,v*d,heads),y*d,atol=2e-5))

    def test_repack_floor_and_e2m1_ties(self):
        row=torch.tensor([0.,.25,.75,1.25,1.75,2.5,3.5,5.,6.,-6.,0.,0.,0.,0.,0.,0.])
        vals=row.repeat(128,8)
        restored=s.encode_nv(vals)
        self.assertTrue(torch.equal(restored[0,:16],torch.tensor([0.,0.,1.,1.,2.,2.,4.,4.,6.,-6.,0.,0.,0.,0.,0.,0.]).bfloat16()))
        self.assertEqual(s.encode_nv(torch.zeros_like(vals)).count_nonzero(),0)

    def test_gauge_preserves_full_projection_only_with_rank_down_compensation(self):
        g=torch.Generator().manual_seed(9)
        x=torch.randn(12,8,generator=g,dtype=torch.float64)
        main=torch.randn(8,8,generator=g,dtype=torch.float64)
        up=torch.randn(8,2,generator=g,dtype=torch.float64)
        down=torch.randn(2,8,generator=g,dtype=torch.float64)
        smooth=torch.rand(8,generator=g,dtype=torch.float64)+.1
        d=torch.pow(2,torch.arange(8)).double()
        base=F.linear(x/smooth,main)+F.linear(F.linear(x,down),up)
        folded=x*d
        wrong=F.linear(folded/(smooth*d),main)+F.linear(F.linear(folded,down),up)
        corrected=F.linear(folded/(smooth*d),main)+F.linear(F.linear(folded,down/d),up)
        self.assertTrue(torch.equal(corrected,base))
        self.assertGreater((wrong-base).abs().amax(),1.)

    def test_group64_integer_psum_and_bf16_fma_against_scalar_reference(self):
        g=torch.Generator().manual_seed(331)
        p=object.__new__(s.Integer)
        p.smooth=torch.ones(s.W)
        p.outer=torch.ones(s.W)
        p.codes=torch.zeros(s.W,s.W)
        p.scales=torch.zeros(s.W,s.W//64)
        p.bias=torch.zeros(s.W).bfloat16()
        p.down=torch.zeros(32,s.W).bfloat16()
        p.up=torch.zeros(s.W,32)
        x=torch.zeros(1,s.W)
        x[0,:192]=torch.randn(192,generator=g)
        x=x.bfloat16()
        p.codes[0,:192]=torch.randint(-8,8,(192,),generator=g)
        p.scales[0,:3]=torch.tensor([.125,.3,1.75]).bfloat16().float()
        total=0.
        for j in range(3):
            part=x[0,64*j:64*(j+1)].float()
            dynamic=part.abs().max()*(1./7.)
            codes=(part*dynamic.reciprocal()).round().clamp(-8,7).int()
            scale=float((dynamic.bfloat16()*p.scales[0,j].bfloat16()).bfloat16())
            partial=float((codes*p.codes[0,64*j:64*(j+1)].int()).sum().bfloat16())
            total=float(torch.tensor(total+scale*partial,dtype=torch.float64).bfloat16())
        y,_=s.projected(x,p)
        self.assertEqual(y[0,0].item(),total)
        self.assertEqual(y[:,1:].count_nonzero(),0)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
