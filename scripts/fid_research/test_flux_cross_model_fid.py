import unittest
from unittest.mock import patch

import numpy as np

import flux_cross_model_fid as study


class CrossModelFIDTests(unittest.TestCase):
    def test_opposite_fold_slope_with_zero_and_signed_controls(self):
        rng = np.random.default_rng(317)
        train, test = (rng.normal(size=(90, 3)) for _ in range(2))
        slopes = np.array([2., -1.5, 0.])
        train[:, 2] = 1.
        test[:, 2] = 2.
        train_target = slopes * train + 3.
        y = np.c_[test[:, :2] * slopes[:2] - 4., rng.normal(size=90)]
        adjusted, beta = study.correct((train_target, train), (y, test))
        np.testing.assert_allclose(beta, slopes)
        np.testing.assert_allclose(adjusted.mean(0), y.mean(0))
        np.testing.assert_allclose(adjusted[:, :2].var(0), 0., atol=1e-12)
        np.testing.assert_array_equal(adjusted[:, 2], y[:, 2])

    def test_equal_time_draw_extends_the_same_real_and_generated_rows(self):
        cats = np.arange(64) % 10
        with patch.object(study, 'DRAWS', 9):
            queries = list(study.draws(cats, 42, 38))
        self.assertEqual(len(queries), 9)
        for small, larger in queries:
            self.assertEqual((len(small), len(larger)), (32, 38))
            self.assertEqual(len(np.unique(larger)), 38)
            self.assertTrue(set(small) <= set(larger) <= set(range(64)))
            counts = np.bincount(cats[larger], minlength=10)
            self.assertLessEqual(max(abs(counts - 38*np.bincount(cats)/64)), 1.)

    def test_choice_uses_lowest_delta_and_ties_keep_center(self):
        scores = np.array([[0., 0.], [0., -1.]])
        outcome = study.evaluate(scores, np.array([0., -2.]))
        self.assertEqual((outcome['counts'], outcome['best_count']), ([1, 1], 1))
        self.assertEqual(outcome['mean_regret'], 1.)
