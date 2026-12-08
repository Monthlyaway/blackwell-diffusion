import json
import unittest
from copy import deepcopy

from publish_sana_exact_bias import checked_contrasts
import test_plot_sana_fused_final as fixtures


class RebuiltReport(unittest.TestCase):
    def setUp(self):
        f = fixtures.Fused()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.release()
        f.rebuilt()
        self.stats = json.loads((f.b/'confirmation.json').read_text())['statistics']

    def test_three_differences_use_their_own_source_arms(self):
        intervals = checked_contrasts(self.stats)
        self.assertEqual(set(intervals), {('half','zero'),('half','released'),('zero','released')})
        self.assertAlmostEqual(intervals['half','released'][0],
                               intervals['half','zero'][0]+intervals['zero','released'][0])

    def test_changed_deleted_pair_is_rejected(self):
        changed = deepcopy(self.stats)
        changed['contrasts']['half_minus_released']['deleted'][2] += .1
        with self.assertRaises(ValueError):
            checked_contrasts(changed)
