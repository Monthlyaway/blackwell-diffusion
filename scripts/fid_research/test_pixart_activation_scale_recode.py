import unittest

import numpy as np
import torch

from blackwell_quant.quantizer import nvfp4
from pixart_activation_scale_recode import FIELDS, compare, physical_weight, summarize


class StoredScaleTest(unittest.TestCase):
    def test_nearest_e2m1_under_stored_e4m3(self):
        # Enumerate the signed hardware levels instead of reusing the production thresholds.
        levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float64)
        ramp = torch.linspace(-5.67, 5.67, 16)[None, :]
        x = (ramp * torch.tensor([0., .0008, .022, .11, .3, .7, 2., 17.])[:,None]).bfloat16().float()
        old, new = [nvfp4(x, outer='unit', round_scale_first=flag, return_metadata=True) for flag in (False, True)]
        self.assertTrue(torch.equal(old.block_scale.view(torch.uint8), new.block_scale.view(torch.uint8)))
        s = new.block_scale.float().reshape(-1).double()
        nearest = (x.double()[:,:,None] - s[:,None,None]*levels).abs().min(dim=2).values
        torch.testing.assert_close((x.double()-new.values.double()).abs(), nearest, rtol=0, atol=0)
        self.assertGreater(int((old.codes!=new.codes).sum()), 0)
        self.assertTrue(torch.equal(new.values[0], torch.zeros_like(new.values[0])))

    def test_physical_codes_teacher_propagation_and_decomposition(self):
        # Compact words encode [1,-2] repeated, with a positive and a zero E4M3 block.
        nibble = torch.full((2,8), 0xC2, dtype=torch.uint8)
        scales = torch.tensor([[.5], [0.]]).to(torch.float8_e4m3fn)
        state = dict(residual_storage=dict(format='nvfp4_e2m1_packed_v1',shape=[2,16],scale_floor=1e-10),
                     residual_nibbles=nibble, scales=scales, global_scale=torch.tensor(2.0),
                     smooth=torch.ones(16), up=torch.zeros(2,32), down=torch.zeros(32,16))
        weight = torch.tensor([[1.,-2.]*8, [0.]*16]).bfloat16()
        self.assertTrue(torch.equal(physical_weight(state), weight.float()))
        x = (torch.arange(128).reshape(8,16).float().sin()*2.75).bfloat16()
        bias = torch.tensor([.125,.25]).bfloat16()
        counts, terms = compare(x,state,weight,bias)
        for flag, key in ((False,'stock'),(True,'recoded')):
            # A two-term scalar oracle for the repeated (+1,-2) physical row.
            q = nvfp4(x.float(),outer='unit',round_scale_first=flag)
            y = (q[:,0::2].sum(1) - 2*q[:,1::2].sum(1)).bfloat16()+bias[0]
            ref = (x.float()[:,0::2].sum(1)-2*x.float()[:,1::2].sum(1)+bias[0].float()).bfloat16()
            np.testing.assert_array_equal(terms['output_'+key], (y.double()-ref.double()).square().numpy())
        self.assertEqual(counts['zero_scale_groups'],0)
        simulated = {'layer':dict(counts=counts,prompt_sums={k:terms[k].tolist() for k in FIELDS})}
        unchanged = summarize(simulated,['layer'],set())
        self.assertEqual(unchanged['counts']['code_changes'],0)
        self.assertEqual(unchanged['output_mse_ratio'],1.)


if __name__ == '__main__':
    unittest.main()
