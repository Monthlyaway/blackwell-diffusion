import unittest

import numpy as np

from flux_schnell_prompt_transfer2000 import scores_with_deletes, timing_candidate
from paired_fid_sensitivity import paired_sensitivity


class RoutedFID2000(unittest.TestCase):
    def test_only_selected_adaptive_better_than_all_static_arms_advances(self):
        scores = dict(unit=12.,challenger=10.,official=11.,local_adaptive=9.8,dev_adaptive=9.7)
        self.assertEqual(timing_candidate(scores, 'adaptive','adaptive'),'dev_adaptive')
        self.assertEqual(timing_candidate(scores, 'adaptive','unit'),'local_adaptive')
        self.assertIsNone(timing_candidate(scores, 'challenger','unit'))
        scores['local_adaptive'] = 9.7
        self.assertEqual(timing_candidate(scores,'adaptive','adaptive'),'local_adaptive')
        scores['official'] = 9.7
        self.assertIsNone(timing_candidate(scores,'adaptive','adaptive'))

    def test_all_methods_share_reference_and_delete_the_same_rows(self):
        rng = np.random.default_rng(82)
        real, unit, challenger, official = rng.normal(size=(4,20,11))
        local = np.where((np.arange(20)%3 == 0)[:,None],challenger,unit)
        dev = np.where((np.arange(20)%4 != 0)[:,None],challenger,unit)
        banks = dict(unit=unit,challenger=challenger,official=official,local_adaptive=local,dev_adaptive=dev)
        stats = scores_with_deletes(banks,real)
        for a,b in [('local_adaptive','challenger'),('dev_adaptive','local_adaptive'),('dev_adaptive','official')]:
            pair = paired_sensitivity(banks[a],banks[b],real,10,20261207)
            value = stats['contrasts'][a+'_minus_'+b]
            self.assertAlmostEqual(value['delta'],pair['full']['difference'],places=6)
            np.testing.assert_allclose(value['approximate_t95'],pair['approximate_t95'],atol=1e-6)
