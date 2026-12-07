"""CPU regressions for the hardware oracle. No GPU observations are generated here."""
from collections import Counter
import unittest
from unittest.mock import patch

import torch

from blackwell_quant.native import pack_native_activation
import pixart_stored_scale_smoke as smoke


class OracleTests(unittest.TestCase):
    def test_all_midpoints_sign_scale_underflow_and_neighbors(self):
        fixture = smoke.fixture(128).float().reshape(-1, 8, 16)
        scales = (fixture.abs().amax(-1) / 6).clamp_max(448.).to(torch.float8_e4m3fn).float()
        actual = smoke.exact_recode(fixture, scales)
        cuts = torch.tensor([0., 1., 1., 2., 2., 4., 4.])
        below = torch.tensor(smoke.LEVELS[:-1])
        above = torch.tensor(smoke.LEVELS[1:])
        for row, levels in enumerate((below, cuts, above, -below, -cuts, -above)):
            self.assertTrue(smoke.bits_identical(actual[row, 0, 1:8], levels))
        self.assertTrue(smoke.bits_identical(actual[9, 0, 1:8], cuts))
        self.assertTrue(smoke.bits_identical(actual[10, 0, 1:8], -cuts))
        self.assertTrue((actual[[6, 8]].view(torch.int32) == 0).all())
        self.assertEqual(actual[7, 0, :2].tolist(), [6., -6.])
        raw = (fixture.abs().amax(-1) * (1./6)).clamp_max(448.)
        stock = smoke.e2m1(fixture * raw.reciprocal().unsqueeze(-1))
        proof = smoke.coverage(fixture, scales, stock)
        self.assertGreater(proof['underflow_groups'], 0)
        self.assertGreater(proof['ideal_midpoints'], 0)
        self.assertGreater(proof['above_max_elements'], 0)

    def test_unrounded_oracle_rejects_non_tie(self):
        x = torch.zeros(1, 1, 16)
        x[0, 0, :2] = torch.tensor([6., 2.5])
        scale = torch.ones(1, 1)
        stock = smoke.exact_recode(x, scale)
        stock[0, 0, 1] = 3.
        self.assertEqual(smoke.coverage(x, scale, stock)['stock_ties_differing_from_exact'], 1)
        stock[0, 0, 2] = .5
        with self.assertRaisesRegex(ValueError, 'non-tie'):
            smoke.coverage(x, scale, stock)

    def test_rejects_one_bad_packed_code_or_scale(self):
        # Positive-only fixture allows use of the repo's independent generic CPU packer.
        g = torch.Generator().manual_seed(670)
        values = (torch.rand(9, 128, generator=g)*8).bfloat16().float().reshape(9, 8, 16)
        peak = values.amax(-1)
        raw = peak*(1./6)
        stored = raw.to(torch.float8_e4m3fn).float()
        stock = smoke.e2m1(values*raw.reciprocal().unsqueeze(-1))
        recode = smoke.exact_recode(values, stored)
        x = values.reshape(9, 128).bfloat16()
        old = pack_native_activation(stock.reshape_as(x), stored)
        new = pack_native_activation(recode.reshape_as(x), stored)
        out = dict(wheel=old, plain=old, recode=new)
        with patch.object(smoke, 'reference', return_value=(values, raw, stored, stock, recode)):
            ok = smoke.check_buffers(x, torch.ones(128), out)
            self.assertGreater(ok['changed_real_code_bits'], 0)
            for index, message in [(0, 'Stored-scale FP4 bits'), (1, 'scale bytes')]:
                damaged = [item.clone() for item in new]
                damaged[index].view(torch.uint8)[0, 0] ^= 1
                with self.assertRaisesRegex(ValueError, message):
                    smoke.check_buffers(x, torch.ones(128), dict(out, recode=damaged))

    def test_profile_requires_all_native_gemms_and_observed_encoder_species(self):
        expected = Counter({'quantize_w4a4_fuse_lora_kernel':56, 'bw_scale_recode':224,
                            'gemm_w4a4_fp4_kernel':280})
        self.assertEqual(smoke.trace_names('recode', list(expected.elements()), 224)['wheel'], 56)
        for damaged in (expected+Counter({'bw_scale_control':1}), expected-Counter({'bw_scale_recode':1}),
                        expected+Counter({'gemm_w4a4_kernel':1})):
            with self.assertRaisesRegex(ValueError, 'kernels'):
                smoke.trace_names('recode', list(damaged.elements()), 224)


if __name__ == '__main__':
    unittest.main()
