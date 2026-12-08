"""CPU tests for fitted physical rank-one corrections, padding and BF16 endpoint formation."""
import unittest

import torch

import sana_ff_up_geometry as g


class GeometryTests(unittest.TestCase):
    def test_pack_preserves_padding_and_rounds_once(self):
        rng = torch.Generator().manual_seed(197)
        u = torch.randn(g.PAD, g.RANK, generator=rng).bfloat16()
        src = g.PACK.pack_lowrank_weight(u, down=False).contiguous()
        torch.testing.assert_close(g.unpack_up(src), u, rtol=0, atol=0)
        delta = torch.zeros(g.N, g.RANK, dtype=torch.float64)
        delta[3, 5] = 1.22
        plus = g.pack_up(src, delta)
        expected = u.clone()
        expected[:g.N] = g.round_bf16(expected[:g.N].double()+delta)
        self.assertTrue(torch.equal(g.unpack_up(plus).view(torch.int16), expected.view(torch.int16)))
        self.assertTrue(torch.equal(g.line_weights(src, plus, 1)[g.KEY], plus))
        self.assertTrue(torch.equal(g.line_weights(src, plus, 0)[g.KEY], src))
        minus = g.line_weights(src, plus, -1)[g.KEY]
        self.assertTrue(torch.equal(g.unpack_up(minus)[:g.N], g.round_bf16(2*u[:g.N].double()-expected[:g.N].double())))

    def test_reduced_rank_regression_over_general_correlated_features(self):
        rng = torch.Generator().manual_seed(17)
        x = torch.randn(31, 7, generator=rng, dtype=torch.float64)
        z = x@torch.randn(7, 4, generator=rng, dtype=torch.float64)
        e = torch.randn(31, 13, generator=rng, dtype=torch.float64)
        delta, audit = g.rank_one_update(z, e)
        q, _ = torch.linalg.qr(z, mode='reduced')
        top = torch.linalg.svdvals(q.T@e)[0]
        loss = torch.linalg.norm(e-z@delta.T).square()
        self.assertAlmostEqual(float(loss), float(e.square().sum()-top.square()))
        self.assertEqual(int(torch.linalg.matrix_rank(delta)),1)
        self.assertAlmostEqual(audit['rank1_energy'], float(top.square()))

    def test_rank_deficiency_and_zero_targets(self):
        z = torch.tensor([[1, 2, 0], [2, 4, 0], [1, 2, 0]], dtype=torch.float64)
        e = z @ torch.tensor([[2., 5.], [0., 0.], [0., 0.]], dtype=torch.float64)
        delta, audit = g.rank_one_update(z, e)
        self.assertEqual(audit['rank'], 1)
        torch.testing.assert_close(z@delta.T, e, atol=1e-12, rtol=1e-12)
        zeros, _ = g.rank_one_update(z, torch.zeros_like(e))
        self.assertEqual(int(zeros.count_nonzero()), 0)

    def test_native_group_scale_and_zero_rows(self):
        x = torch.zeros(2, 32, dtype=torch.bfloat16)
        x[1, :16] = 6.
        x[1, 16:] = -12.
        sm = torch.ones(32)
        sm[16:] = 4.
        torch.testing.assert_close(g.activation_fp4(x, sm)*sm, x.float(), atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
