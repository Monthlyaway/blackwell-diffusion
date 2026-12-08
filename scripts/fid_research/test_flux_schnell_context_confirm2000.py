import unittest

import numpy as np

import flux_schnell_context_confirm2000 as experiment
from paired_fid_sensitivity import paired_sensitivity


class FreshGainConfirmation(unittest.TestCase):
    def test_gate_uses_ordinary_scores_and_unit_clock(self):
        scores = dict(unit=12.,challenger=10.,official=11.,adaptive=9.,offline=13.)
        times = dict(unit=1.,challenger=.7,adaptive=1.05)
        self.assertTrue(all(experiment.promotion(scores,times).values()))
        self.assertFalse(experiment.promotion(scores,{**times,'adaptive':1.0500001})['speed'])
        for baseline in experiment.STATIC:
            self.assertFalse(experiment.promotion({**scores,baseline:9.},times)['quality'])
        self.assertFalse(experiment.promotion({**scores,'offline':5.,'adaptive':10.5},times)['quality'])

    def test_fresh_offline_difference_deletes_same_twenty_reference_rows(self):
        real,unit,high,official,adaptive = np.random.default_rng(82).normal(size=(5,200,14))
        mask = np.arange(200)%4 == 0
        offline = np.where(mask[:,None],high,unit)
        banks = dict(unit=unit,challenger=high,official=official,offline=offline,adaptive=adaptive)
        stats = experiment.comparisons(banks,real)
        for a,b in experiment.PAIRS:
            independent = paired_sensitivity(banks[a],banks[b],real,10,20261207)
            result = stats['paired'][a+'_minus_'+b]
            self.assertEqual(independent['omitted_indices'],stats['omitted_indices'])
            np.testing.assert_allclose(result['delete_group_deltas'],independent['leave_group_out_delta'],atol=1e-7)
            np.testing.assert_allclose(result['approximate_t95'],independent['approximate_t95'],atol=1e-7)

    def test_agreement_uses_correct_row_and_physical_hash(self):
        unit = np.zeros((4,3))
        high = np.ones((4,3))
        mask = np.array([True,False,False,True])
        offline = np.where(mask[:,None],high,unit)
        fresh = offline.copy()
        fresh[0,0] += .5
        hashes = ['a','b','c','d']
        donors = dict(challenger=['z','x','x','d'],unit=['x','b','c','x'])
        result = experiment.replay_agreement(fresh,offline,hashes,donors,mask)
        self.assertEqual(result['all']['identical_png'],3)
        self.assertEqual(result['all']['identical_features'],3)
        self.assertAlmostEqual(result['all']['mean_inception_l2'],.125)
        self.assertAlmostEqual(result['challenger']['mean_inception_l2'],.25)
        self.assertAlmostEqual(result['unit']['max_inception_l2'],0.)
