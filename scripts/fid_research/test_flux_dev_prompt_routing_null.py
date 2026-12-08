import unittest

import numpy as np

from flux_dev_prompt_routing_null import permutation_masks, summary
from sana_budget_fid_math import FixedReference
from verify_deployment_table import gaussian_fid


class RoutingControls(unittest.TestCase):
    def test_preserve_endpoint_counts_under_the_two_reassignments(self):
        # The second category is all unit. A within-category shuffle must leave those rows untouched.
        flags = np.array([True, True, False, False, False, False, False])
        categories = ['a'] * 4 + ['b'] * 3
        inside = permutation_masks(flags, categories, 'within_category', 2, 24)
        global_ = permutation_masks(flags, categories, 'global', 8, 24)
        self.assertTrue(np.all(inside.sum(axis=1) == flags.sum()))
        self.assertFalse(inside[:,4:].any())
        self.assertTrue(np.all(global_.sum(axis=1) == flags.sum()))
        self.assertTrue(global_[:,4:].any())
        np.testing.assert_array_equal(inside, permutation_masks(flags, categories, 'within_category', 2, 24))

    def test_score_measures_the_actual_selected_images(self):
        rng = np.random.default_rng(17)
        unit, alt, real = rng.normal(size=(3,12,9))
        flags = rng.random(12) < .5
        bank = FixedReference(real).bind(np.vstack((unit, alt)))
        for mask in permutation_masks(flags, ['a'] * 7 + ['b'] * 5, 'global', 4, 6):
            x = np.where(mask[:, None], alt, unit)
            self.assertAlmostEqual(gaussian_fid(x,real), bank.fid(np.arange(12) + 12*mask), places=8)

    def test_ties_and_degenerate_coverage_have_defined_ranks(self):
        flags = np.zeros(4, dtype=bool)
        self.assertFalse(permutation_masks(flags, ['a','b','a','b'], 'within_category', 2, 16).any())
        rec = summary(3., [3.] * 16)
        self.assertEqual((rec['lower'], rec['ties'], rec['lower_tail_rank_including_ties']), (0, 16, 1.))
        rec = summary(3., [2., 3.-2e-10, 3.+8e-10, 4.])
        self.assertEqual((rec['lower'], rec['ties'], rec['upper']), (1,2,1))
        self.assertEqual(rec['lower_tail_rank_including_ties'], .8)

    def test_reject_malformed_masks(self):
        for flags,cats in [([0.,1.], ['a','b']), ([True], ['a','b'])]:
            with self.assertRaises(ValueError):
                permutation_masks(flags,cats,'global',1)
