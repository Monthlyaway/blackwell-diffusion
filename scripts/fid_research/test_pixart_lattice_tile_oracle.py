import unittest

import torch

from pixart_lattice_tile_oracle import bits_identical, bounded_sum, compare


class NativeTileOracleTest(unittest.TestCase):
    def test_reconstructs_scaled_and_clipped_partials(self):
        x = torch.zeros(2,384)
        x[0,::128] = torch.tensor([1.5, 2.5, -1.5])/4096
        x[1,::128] = torch.tensor([2.**90, -(2.**90), 1.5])/4096
        def fields(v):
            return None, None, v.sum(1,keepdim=True)
        exact, audit = bounded_sum(x,fields)
        self.assertTrue(bits_identical(exact, torch.tensor([[2.],[2.]])/4096))
        self.assertEqual(audit['clipped_words'],2)

    def test_catches_changed_codes_or_wrong_partial_rounding(self):
        x = torch.zeros(2,256)
        x[:,::128] = 1.5/4096
        def buffers(v):
            return v.to(torch.uint8), torch.ones(2), v.sum(1,keepdim=True)
        def fused(v):
            return *buffers(v)[:2], torch.full((2,1),4./4096)
        result=compare(x,buffers,buffers,fused)
        self.assertEqual(result['ordinary_vs_repeats_changed_fp32_words'],[0]*7)
        with self.assertRaisesRegex(ValueError,'exact sum'):
            compare(x,buffers,buffers,buffers)
        def corrupt(v):
            _,s,h=fused(v)
            return torch.ones_like(v,dtype=torch.uint8),s,h
        with self.assertRaisesRegex(ValueError,'activation bytes'):
            compare(x,buffers,buffers,corrupt)
