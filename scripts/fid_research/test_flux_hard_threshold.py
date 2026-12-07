"""Strict hard thresholds applied to paired, already-decoded image distributions."""
import unittest

import numpy as np

import flux_hard_threshold as study


class HardThresholdTests(unittest.TestCase):
    def test_duplicate_margins_and_ties_at_zero(self):
        margins = np.array([-2., -2., 0., 0., 1.5])
        regions = list(study.intervals(margins))
        self.assertEqual([region['lower'] for region in regions], [None, -2., 0., 1.5])
        self.assertEqual([region['upper'] for region in regions], [-2., 0., 1.5, None])
        self.assertEqual([np.sum(margins > region['threshold']) for region in regions], [5, 3, 1, 0])
        self.assertLess(regions[0]['threshold'], -2.)
        self.assertEqual(regions[1]['threshold'], np.nextafter(0., -np.inf))
        self.assertEqual(regions[2]['threshold'], 0.)
        self.assertEqual(regions[3]['threshold'], 1.5)
        for region in regions:
            threshold = region['threshold']
            if region['lower'] is not None:
                self.assertGreaterEqual(threshold, region['lower'])
            if region['upper'] is not None:
                self.assertLess(threshold, region['upper'])

    def test_exact_score_ties_prefer_zero_then_nearest(self):
        class FunctionOfCount:
            def __init__(self, scores):
                self.scores = scores

            def fid(self, indices):
                return self.scores[int((indices >= 4).sum())]

        margin = np.array([-1., 0., 0., 2.])
        lo = np.arange(4)
        results = []
        for scores in ([1., 1., 1., 1., 1.], [1., 3., 3., 1., 3.]):
            bank = FunctionOfCount(scores)
            results.append(study.cut(margin, lo, lo + 4, [bank, bank]))
        self.assertEqual(results[0]['threshold'], 0.)
        self.assertEqual(results[1]['threshold'], np.nextafter(0., -np.inf))

    def test_all_intervals_match_direct_factor_svd_of_each_realized_bank(self):
        rng = np.random.default_rng(94)
        real = rng.normal(size=(19, 7))
        first, second = [dict(unit=rng.normal(size=(8, 7)), challenger=rng.normal(size=(8, 7)))
                         for _ in range(2)]
        images = [first, second]
        ref = study.FixedReference(real)
        banks = [ref.bind(np.vstack((bank['unit'], bank['challenger']))) for bank in images]
        margins = np.array([-.75, -1.25, -1.25, .25, .25, 1., 2., 3.])
        lo = np.arange(8)
        choices = study.cut(margins, lo, lo + 8, banks)
        actual = []
        for region in choices['curve']:
            mask = margins > region['threshold']
            scores = study.physical_scores(images, mask, real)
            np.testing.assert_allclose(region['scores'], scores, atol=1e-9, rtol=0)
            actual.append(np.mean(scores))
        self.assertAlmostEqual(choices['average'], min(actual), places=9)
        self.assertEqual(choices['threshold'], choices['curve'][np.argmin(actual)]['threshold'])


if __name__ == '__main__':
    unittest.main()
