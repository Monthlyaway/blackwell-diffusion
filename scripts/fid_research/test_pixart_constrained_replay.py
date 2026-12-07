"""Rectangular fixed-bank and paired matched-bank deletion must use different reference rows."""
import unittest
import numpy as np

from cubic_kid import CubicKID
from paired_fid_sensitivity import paired_sensitivity
from pixart_constrained_replay import GROUPS, SEED, score_panel
from search_fid_features import fid_terms


class ConstrainedReplayTest(unittest.TestCase):
    def test_paired_uncertainty_for_both_references(self):
        rng = np.random.default_rng(5)
        x, y, matched = rng.normal(size=(3, 24, 12))
        bank = rng.normal(size=(41, 12))
        result = score_panel(x, y, matched, bank, dev=True)
        old = paired_sensitivity(x, y, matched, GROUPS, SEED)
        np.testing.assert_allclose(result['matched']['fid']['approximate_t95'], old['approximate_t95'])
        for i, omitted in enumerate(result['omitted_indices']):
            a, b, m = [np.delete(v, omitted, axis=0) for v in (x, y, matched)]
            for name, ref in [('matched',m), ('fixed_real',bank)]:
                for metric, calc in [('kid', CubicKID(ref).score), ('fid', lambda v:fid_terms(v,ref)['fid'])]:
                    self.assertAlmostEqual(calc(a)-calc(b), result[name][metric]['delete_group_deltas'][i])
        with self.assertRaises(ValueError):
            score_panel(x[:-1], y, matched, bank)


if __name__ == '__main__':
    unittest.main()
