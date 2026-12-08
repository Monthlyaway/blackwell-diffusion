import unittest

import numpy as np

from flux_route_placement import evaluate_placement
from verify_deployment_table import gaussian_fid


class PlacementTests(unittest.TestCase):
    def test_complete_feature_rows_and_shared_permutation(self):
        rng = np.random.default_rng(42)
        unit, high, reference = rng.normal(size=(3, 8, 6))
        masks = dict(a=np.array([0, 0, 1, 1, 0, 1, 0, 1], dtype=bool),
                     b=np.array([1, 0, 1, 1, 1, 0, 0, 1], dtype=bool))
        categories = np.array(list('ABBABAAB'))
        got = evaluate_placement(unit, high, reference, masks, categories, 7, 941, pairs=[('a', 'b')])
        shuffled = np.random.Generator(np.random.PCG64(941))
        for i in range(7):
            order = np.arange(len(unit))
            for cat in ('A', 'B'):
                slots = np.flatnonzero(categories == cat)
                order[slots] = shuffled.permutation(slots)
            direct = {}
            for name, flags in masks.items():
                selected = np.where(flags[order, None], high, unit)
                direct[name] = gaussian_fid(selected, reference)
                self.assertAlmostEqual(got['roles'][name]['draws'][i], direct[name], places=7)
            self.assertAlmostEqual(got['contrasts']['a_minus_b']['draws'][i], direct['a'] - direct['b'], places=7)

    def test_no_within_category_assignment_choices(self):
        rng = np.random.default_rng(15)
        unit, high, reference = rng.normal(size=(3, 8, 6))
        flags = np.array([False] * 4 + [True] * 4)
        result = evaluate_placement(unit, high, reference, {'a': flags}, flags, 4, 1)
        row = result['roles']['a']
        self.assertEqual((row['lower'], row['ties'], row['rank']), (0, 4, 1.0))
        self.assertAlmostEqual(row['mc_se_mean'], 0)


if __name__ == '__main__':
    unittest.main()
