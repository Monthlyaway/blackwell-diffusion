import unittest

import numpy as np

from sana_midpoint_moments import fit_step, score, sufficient


def direct(first, history, teacher, k):
    x = first + k * history
    m, t = x.mean(0), teacher.mean(0)
    a, b = (x - m) / np.sqrt(len(x)), (teacher - t) / np.sqrt(len(x))
    cross_trace = np.linalg.svd(a @ b.T, compute_uv=False).sum()
    covariance = ((a * a).sum() + (b * b).sum() - 2 * cross_trace) / x.shape[1]
    mean = np.square(m - t).mean()
    return np.array([mean + covariance, mean, covariance, np.square(x - teacher).mean()])


class TestMidpointMoments(unittest.TestCase):
    def test_pooled_prompts_and_singular_covariance(self):
        rng = np.random.default_rng(9682)
        fields = [rng.normal(size=(24, 6)) for _ in range(3)]
        for i, x in enumerate(fields):
            x[:12] += 2 + i
            x[:, -1] = x[:, 0]
        blocks = [sufficient(*(x[s] for x in fields)) for s in (slice(0, 12), slice(12, 24))]
        pooled = {key: .5 * (blocks[0][key] + blocks[1][key]) for key in blocks[0]}
        for k in (0, .37, 1):
            got = score(pooled, k)
            np.testing.assert_allclose([got[key] for key in ("fd", "mean", "covariance", "mse")],
                                       direct(*fields, k), atol=2e-12, rtol=1e-12)
            np.testing.assert_allclose(got["history_rms"], np.sqrt((fields[1]**2).mean()))
            np.testing.assert_allclose(got["amplitude_rms"], np.sqrt(np.square((k - 1) * fields[1]).mean()))

    def test_separate_objectives_and_realizations(self):
        target = np.array([[-1.], [1.]])
        grid = np.linspace(1, 0, 9)
        raw = [(-target, target, target), (-.75 * target + .3, .5 * target, target)]
        choice, traces = fit_step([sufficient(*fields) for fields in raw], grid)
        dense = np.array([np.mean([direct(*fields, k) for fields in raw], axis=0) for k in grid])
        np.testing.assert_allclose(traces["fd"], dense[:, 0], atol=1e-14)
        np.testing.assert_allclose(traces["mse"], dense[:, 3], atol=1e-14)
        self.assertEqual(choice, {"fd": 0., "mse": 1.})

    def test_zero_history_and_invalid_grid(self):
        x = np.arange(15.).reshape(5, 3)
        stats = sufficient(x, np.zeros_like(x), x)
        choice, traces = fit_step((stats, stats), [1., .5, 0.])
        self.assertEqual(choice, {"fd": 1., "mse": 1.})
        np.testing.assert_allclose(traces["fd"], 0, atol=1e-12)
        with self.assertRaises(ValueError):
            fit_step((stats, stats), [0., 1.])
        with self.assertRaises(ValueError):
            sufficient(x, x[:-1], x)
        with self.assertRaises(ValueError):
            score(stats, np.nan)


if __name__ == "__main__":
    unittest.main()
