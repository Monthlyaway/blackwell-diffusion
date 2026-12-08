"""Verify stored-scale quantization, native CUDA routing and independent method restoration on CPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from blackwell_quant.native import NativeQuantLinear
from blackwell_quant.research import stored_scale as api
import build_pixart_stored_scale as build
import pixart_stored_scale_rounding as rounding


def layer():
    layer = NativeQuantLinear.__new__(NativeQuantLinear)
    torch.nn.Module.__init__(layer)
    layer.outer, layer.spatial, layer.rank = 'unit', False, 32
    core = torch.nn.Module()
    core.in_features, core.out_features = 128, 256
    core.precision, core.rank, core.torch_dtype = 'nvfp4', 32, torch.bfloat16
    core.proj_down = torch.empty((128,32),dtype=torch.bfloat16)
    core.proj_up = torch.empty((256,32),dtype=torch.bfloat16)
    core.smooth_factor = torch.ones(128,dtype=torch.bfloat16)
    layer.native=core
    return layer


class StoredScaleTest(unittest.TestCase):
    def test_tie_to_even_and_saturation(self):
        values = np.array([0., .25, .75, 1.25, 1.75, 2.5, 3.5, 5., 6., 1e10])
        self.assertEqual(rounding.magnitudes(values,1.).tolist(),[0,0,2,2,4,4,6,6,7,7])
        self.assertEqual([rounding.decode_scale(b) for b in [0,1,8,56,126]],[0.,2**-9,2**-6,1.,448.])

    def test_exhaustive_bf16_and_e4m3_midpoint_domain(self):
        proof=rounding.measure()
        self.assertEqual(proof['pairs'],32640*126)
        self.assertEqual(proof['exact_e2m1_midpoints'],7*126)
        self.assertGreater(proof['float32_rn_reciprocal_times_input_mismatches'],0)
        self.assertGreater(proof['min_non_tie_neighbor_distance_fp16_ulps'],.5)
        self.assertTrue(all(n==0 for n in proof['corrected_mismatches_by_reciprocal_word_offset'].values()))

    def test_sass_requires_both_decoding_and_rounding(self):
        path=build.OUT/'kernel.sass'
        if not path.exists():
            self.skipTest('Build the SM120a encoder to audit its machine code')
        sass=path.read_text()
        audit=build.audit(sass)
        self.assertEqual(audit[build.PLAIN]['red_add_f32'],audit[build.RECODE]['red_add_f32'])
        for op in ('F2FP.F16.E4M3.UNPACK_B','F2FP.F16.F32.PACK_AB'):
            with self.subTest(op=op),self.assertRaises(ValueError):
                build.audit(sass.replace(op,'MOV',1))

    def test_rejects_changed_patch_site(self):
        raw=(build.upstream.BASE/'source'/build.HEADER).read_text()
        patched=build.patch_header(raw)
        self.assertIn('cvt.rn.f16x2.e4m3x2',patched)
        self.assertIn('rscale[j][i/2] == 0.0f ? 0u',patched)
        with self.assertRaises(ValueError):
            build.patch_header(raw.replace(build.PACK,'',1))

    def test_disjoint_native_quantizers_and_original_method_restoration(self):
        model=torch.nn.ModuleDict({k:layer() for k in ['first','second','untouched']})
        left=api.StoredScaleDeployment(model,['first'])
        right=api.StoredScaleDeployment(model,['second'])
        args=torch.empty((1,128))
        with patch.object(api,'quantize',return_value='called') as q:
            left.set_mode('plain')
            self.assertNotIn('quantize',vars(model['second'].native))
            right.set_mode('recode')
            self.assertEqual(model['first'].native.quantize(args), 'called')
            q.assert_called_with(args,model['first'].native,recode=False,library=api.DEFAULT_LIBRARY)
            self.assertEqual(model['second'].native.quantize(args), 'called')
            q.assert_called_with(args,model['second'].native,recode=True,library=api.DEFAULT_LIBRARY)
            right.restore()
            self.assertNotIn('quantize',vars(model['second'].native))
            self.assertNotIn('quantize',vars(model['untouched'].native))
            left.restore()
            self.assertNotIn('quantize',vars(model['first'].native))

    def test_interference_is_detected_before_other_sites_change(self):
        model=torch.nn.ModuleDict({k:layer() for k in ['first','second']})
        owner=api.StoredScaleDeployment(model,['first','second'])
        owner.set_mode('recode')
        old=model['first'].native.quantize
        model['second'].native.quantize=lambda x:x
        with self.assertRaisesRegex(RuntimeError,'Another caller'):
            owner.restore()
        self.assertIs(old,model['first'].native.quantize)
        with self.assertRaisesRegex(ValueError,'already'):
            api.StoredScaleDeployment(model,['first'])

    def test_rejects_nonnative_inputs(self):
        core=layer().native
        with self.assertRaisesRegex(ValueError,'CUDA'):
            api.quantize(torch.zeros(1,128,dtype=torch.bfloat16),core)
        core.rank=16
        with self.assertRaisesRegex(ValueError,'rank32'):
            api.quantize(torch.zeros(1,128),core)


if __name__=='__main__':
    unittest.main()
