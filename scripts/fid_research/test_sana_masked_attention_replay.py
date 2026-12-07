"""Small CPU checks of SANA cross-attention counterfactual replay."""
from unittest import TestCase, main

import torch

import sana_masked_attention_replay as replay


class AttentionReplayTests(TestCase):
    def test_flattened_sampler_recovers_cfg_and_step_slab(self):
        indices, branches = replay.branch_rows()
        self.assertEqual(indices.tolist(), [0, 170, 341, 511, 682, 852, 1023, 1194, 1364, 1535, 1705, 1876, 2047])
        slab = torch.arange(3 * 13).view(3, 13)
        self.assertEqual(slab[:, branches[0]][1].tolist(), list(range(13, 20)))
        self.assertEqual(slab[:, branches[1]][2].tolist(), list(range(33, 39)))

    def test_per_head_matches_explicit_attention_ignoring_pad(self):
        torch.manual_seed(37)
        q = torch.randn(3, 5, 12)
        k, v = torch.randn(2, 8, 12)
        active = torch.tensor([False, True, False, True, True, False, False, True])
        expected = torch.empty_like(q)
        for step in range(len(q)):
            for head in range(3):
                channels = slice(head * 4, (head + 1) * 4)
                logits = q[step, :, channels] @ k[:, channels].T / 2
                logits[:, ~active] = -torch.inf
                expected[step, :, channels] = logits.softmax(-1) @ v[:, channels]
        torch.testing.assert_close(replay.sdpa(q, k[active], v[active], 3), expected)

    def test_single_key_is_invisible_but_value_is_not(self):
        torch.manual_seed(16)
        q = torch.randn(4, 3, 6)
        k, v = torch.randn(2, 1, 6)
        baseline = replay.sdpa(q, k, v, 2)
        perturbed = replay.sdpa(q, k + 10 * torch.randn_like(k), v, 2)
        self.assertTrue(torch.equal(baseline, v.expand_as(baseline)))
        self.assertTrue(torch.equal(perturbed, baseline))
        value_delta = replay.sdpa(q, k, v + 1, 2) - baseline
        torch.testing.assert_close(value_delta, torch.ones_like(baseline))

    def test_stats_count_blocks_and_cells_with_zero_denominator(self):
        base = torch.ones((2, 3, 4, 2), dtype=torch.float64)
        new = base.clone()
        base[..., 0] = new[..., 0] = 0
        new[0, :, :, 1] = .5
        m = replay.summarize({'a': base, 'b': new}, [('direction', 'a', 'b')])['direction']
        self.assertIsNone(m['negative']['relative'])
        self.assertEqual(m['negative']['cell']['equal'], 24)
        self.assertEqual(m['positive']['relative'], -.25)
        self.assertEqual(m['positive']['block']['lower'], 1)
        self.assertEqual(m['positive']['step']['lower'], 4)


if __name__ == '__main__':
    main()
