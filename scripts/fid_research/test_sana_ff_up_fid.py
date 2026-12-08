"""CPU regression checks for native FF suffix arithmetic, deployment and measured FID proposals."""
import unittest
from unittest.mock import patch

import torch
import sana_ff_up_capture as probe
from sana_ff_up_fid import TerminalNative,vertex,weights,physical


class FinalFfTest(unittest.TestCase):
    def test_gate_branch_distinguishes_bf16_fma(self):
        source=torch.Generator().manual_seed(23)
        f,g,r=(torch.randn(1024,generator=source).bfloat16() for _ in range(3))
        for mode in ('fma','separate'):
            h=probe.gated(f,g,r,mode)
            self.assertEqual(probe.gate_mode(f,g,r,h),mode)
        with self.assertRaisesRegex(ValueError,'ambiguous'):
            probe.gate_mode(f,g,r,torch.full_like(f,100.))

    def test_quantized_gemm_uses_physical_buffers_and_logical_output_width(self):
        s={k:object() for k in ('codes','scales','rank')}
        w={k:object() for k in ('qweight','wscales','wcscales')}
        up=torch.empty((2304,32),dtype=torch.bfloat16)
        with patch.object(probe,'svdq_gemm_w4a4_cuda') as witness:
            out=probe.point_output(s,w,up)
        kw=witness.call_args.kwargs
        self.assertEqual(out.shape,(2,1024,2240))
        self.assertIs(kw['act'],s['codes'])
        self.assertIs(kw['ascales'],s['scales'])
        self.assertIs(kw['lora_act_in'],s['rank'])
        self.assertIs(kw['lora_up'],up)
        self.assertIs(kw['wcscales'],w['wcscales'])
        self.assertTrue(kw['fp4'])
        self.assertFalse(kw['act_unsigned'])
        self.assertEqual((kw['alpha'],kw['lora_scales']),(1.,[1.,1.]))
        self.assertNotIn('bias',kw)

    def test_resident_dispatch_keeps_first_nineteen_calls(self):
        class Count(torch.nn.Module):
            def __init__(self,value):
                super().__init__()
                self.value=value
            def forward(self,x,y=None):
                return x+self.value+y
        pipe=TerminalNative(Count(1),Count(3))
        self.assertEqual([pipe(4,y=2) for _ in range(20)],[7]*19+[9])
        with self.assertRaisesRegex(ValueError,'Unexpected native'):
            pipe(0,y=0)
        pipe.calls=0
        self.assertEqual(pipe(4,y=2),7)

    def test_bounded_quadratic_and_real_physical_endpoints(self):
        scores={'negative':5.5625,'stock':4.0625,'positive':4.5625}
        self.assertEqual(vertex(scores)['gain'],.25)
        for lo,mid,hi in [(0.,1.,2.),(0.,2.,1.),(0.,1.,3.2),(3.2,1.,0.)]:
            self.assertIsNone(vertex(dict(negative=lo,stock=mid,positive=hi))['gain'])
        a,b=weights()
        self.assertTrue(torch.equal(physical(a,b,0.),a))
        self.assertTrue(torch.equal(physical(a,b,1.),b))
        self.assertFalse(torch.equal(physical(a,b,-1.),a))
        with self.assertRaisesRegex(ValueError,'Invalid finite'):
            physical(a,b,float('nan'))


if __name__=='__main__':
    unittest.main()
