"""Check branch constraints and the positive-token least-squares solution independently."""
import unittest

import torch

from sana_null_value_fit import split_update


class SplitFitTest(unittest.TestCase):
    def test_solution_matches_equality_constrained_ridge(self):
        rng = torch.Generator().manual_seed(7218)
        hidden = torch.randn(13, 4, dtype=torch.float64, generator=rng)
        error = torch.randn(13, 5, dtype=torch.float64, generator=rng)
        weights = torch.arange(1., 14., dtype=torch.float64)
        branch = (torch.arange(13) % 4 > 0).long()
        null, positive, stats = split_update(hidden, error, weights, branch)
        neg, pos = branch == 0, branch == 1
        h0 = weights[neg] @ hidden[neg] / weights[neg].sum()
        e0 = weights[neg] @ error[neg] / weights[neg].sum()
        h, e, w = hidden[pos], error[pos], weights[pos] / weights[pos].sum()
        gram = h.T @ (w[:, None] * h)
        system = torch.zeros(5, 5, dtype=torch.float64)
        system[:4, :4] = gram + stats['ridge'] * torch.eye(4, dtype=torch.float64)
        system[4, :4] = system[:4, 4] = h0
        rhs = torch.cat((h.T @ (w[:, None] * e), e0[None]))
        torch.testing.assert_close((null + positive).T, torch.linalg.solve(system, rhs)[:4])
        torch.testing.assert_close(null @ h0, e0)
        torch.testing.assert_close(positive @ h0, torch.zeros_like(e0))
        self.assertLessEqual(stats['positive_response_energy'] + stats['ridge'] * stats['dual_squared_norm'],
                             stats['euclidean_positive_response_energy'] + stats['ridge'] * stats['euclidean_dual_squared_norm'])

    def test_zero_null_cannot_be_calibrated(self):
        with self.assertRaises(ValueError):
            split_update(torch.tensor([[0., 0.], [1., 1.]]), torch.ones(2, 3),
                         torch.ones(2), torch.tensor([0, 1]))


if __name__ == '__main__':
    unittest.main()
