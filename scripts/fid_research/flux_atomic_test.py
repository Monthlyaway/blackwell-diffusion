import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch

import flux_atomic_feasibility as cpu
import flux_atomic_microprobe as probe


class AtomicProbe(unittest.TestCase):
    def test_family_inventory_counts_two_per_stage_and_fused_bypass(self):
        names=[n for n,_,_ in cpu.flux_group_specs()]
        self.assertEqual(sum(cpu.producer(n)=='fused_gelu_gemm_epilogue' for n in names),76)
        self.assertEqual(sum(cpu.producer(n)=='qkv_calls_standalone_quantize' for n in names),76)
        self.assertEqual(cpu.producer('single_transformer_blocks.10.mlp_fc1'),'standalone_quantize')
        self.assertEqual(len(set(cpu.family(n) for n in names)),12)

    def test_clock_separates_install_from_timed_body_and_covers_all_blocks(self):
        seen=[]
        with patch.object(torch.cuda,'synchronize',side_effect=lambda:seen.append('sync')):
            d=probe.clock_runs(['a','b','c'],lambda k:seen.append('activate '+k),lambda k:seen.append('forward '+k))
        self.assertEqual([len(s) for s in d['samples_seconds'].values()],[10,10,10])
        for i in range(0,len(seen),4):
            self.assertEqual(seen[i+1],seen[i+3])
            self.assertEqual(seen[i][9:],seen[i+2][8:])

    def test_fused_gelu_explicit_output_suppresses_original_atomic_and_retains_qout(self):
        def quant(x):
            return torch.zeros(256,64,dtype=torch.uint8),torch.ones(8,256).to(torch.float8_e4m3fn),torch.zeros(256,32)
        first=SimpleNamespace(in_features=128,out_features=128,quantize=quant,
            qweight=None,wscales=None,proj_up=torch.zeros(128,32),bias=None,wtscale=1.,wcscales=None)
        last=SimpleNamespace(in_features=128,proj_down=torch.zeros(128,32),smooth_factor=None,quantize=quant,
            forward_quant=lambda q,s,h:h)
        modes=[]
        def gemm(**kw):
            ext=kw['out'] is not None
            self.assertIs(kw['lora_down'],None if ext else last.proj_down)
            self.assertEqual(kw['lora_act_out'] is None,ext)
            self.assertTrue(kw['fp4'])
            kw['qout'].zero_()
            kw['oscales'].fill_(1.)
            if ext:
                kw['out'].fill_(1.)
            else:
                kw['lora_act_out'].zero_()
            modes.append(ext)
        x=torch.ones(256,128,dtype=torch.bfloat16)
        with patch('nunchaku.ops.gemm.svdq_gemm_w4a4_cuda',side_effect=gemm), \
                patch.object(probe.fixed,'packed_projection',side_effect=lambda x,w,lut,h:h.zero_()), \
                patch.object(probe,'clock_runs',return_value={}):
            r=probe.gelu(first,last,x,None,None,None)
        self.assertTrue(r['matched_codes_scales_and_repeatable'])
        self.assertEqual(modes.count(True),8)
        self.assertEqual(modes.count(False),8)


if __name__=='__main__':
    unittest.main()
