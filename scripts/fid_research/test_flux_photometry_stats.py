"""Synthetic checks of direction fitting, native-repeat controls and paired prompt resampling."""
import json
import unittest

import numpy as np

import flux_photometry_stats as stats


class Photometry(unittest.TestCase):
    def setUp(self):
        self.cats = np.array(['c'+str(i%8) for i in range(128)])
        self.split = (np.arange(128)//8)%2
        base = np.zeros((128,18))
        base[:,0] = np.arange(128)/512
        unit = base.copy()
        unit[:,:3] += np.array([.125,0,0])
        unit[:,15:] += np.array([0,.25,0])
        real = base.copy()
        real[:,0] -= .125
        self.banks = dict(bf16=base,real=real,unit1=unit,unit2=unit.copy(),high1=unit*1.,high2=unit*1.)

    def test_repeated_signal_and_signed_distances_ignore_shared_prompt_offsets(self):
        summary = stats.summarize(self.banks,self.cats,self.split)
        json.dumps(summary,allow_nan=False)
        geo = summary['geometry']['mean3']
        self.assertEqual(geo['two_run_mean_bias_cosine'],1.)
        self.assertEqual(geo['rms_l2']['avg_unit_minus_bf16'],.125)
        self.assertEqual(geo['rms_l2']['unit2_minus_unit1'],0.)
        self.assertIsNone(geo['teacher_to_repeat_rms_ratio']['unit1_minus_bf16'])
        for cut in summary['crossfit']:
            out = cut['mean3']
            self.assertEqual(out['direction'],[1.,0.,0.])
            self.assertEqual(cut['contrast3']['direction'],[0.,1.,0.])
            self.assertEqual(out['held_projections']['avg_unit_minus_real']['percentile95'],[.25,.25])
            self.assertEqual(out['held_projections']['high1_minus_unit1']['omission_range'],[0.,0.])
            a = out['single_run_controls']['unit1_to_unit2']
            self.assertEqual(a['cosine_to_held_mean'],1.)
            self.assertEqual(a['held_mean_projection']['mean'],.125)
        self.assertEqual(summary['category_means']['c1']['n'],16)
        self.assertEqual(summary['whole18']['unit2_minus_bf16']['lower95'][16],.25)

    def test_split_directions_exclude_held_rows_and_uncorrelated_dimensions(self):
        # Opposite halves have orthogonal biases; high arms do not affect a trained unit direction.
        train = self.split == 1
        for key in ('unit1','unit2'):
            self.banks[key][train,:3] = self.banks['bf16'][train,:3]+np.array([0.,.25,0.])
        self.banks['high1'][0,2] = 4.
        first,second = stats.summarize(self.banks,self.cats,self.split)['crossfit']
        self.assertEqual(first['held_half'],0)
        self.assertEqual(first['mean3']['direction'],[0.,1.,0.])
        self.assertEqual(second['mean3']['direction'],[1.,0.,0.])
        for fold in (first,second):
            self.assertEqual(fold['mean3']['held_projections']['avg_unit_minus_bf16']['mean'],0.)
            self.assertEqual(fold['mean3']['single_run_controls']['unit2_to_unit1']['cosine_to_held_mean'],0.)

    def test_common_stratified_prompt_bootstrap_and_category_omission(self):
        # Categories have differing sizes and values, so deleting a class and recomputing its complement is testable.
        cats = np.array(['oak']*3+['elm']*5+['fir']*2)
        weights = stats.stratified_weights(cats,291)
        for label in np.unique(cats):
            np.testing.assert_allclose(weights[:,cats==label].sum(1),np.mean(cats==label))
        rng = np.random.Generator(np.random.PCG64(291))
        values = np.arange(len(cats),dtype=float)**2
        draws = np.concatenate([rng.choice(np.flatnonzero(cats==cat),size=(stats.DRAWS,int(np.sum(cats==cat))))
                                for cat in np.unique(cats)],axis=1)
        result = stats.project(values[:,None],np.array([1.]),cats,weights)
        np.testing.assert_allclose(result['percentile95'],np.quantile(values[draws].mean(1),[.025,.975]))
        by_cat = {k:float(values[cats!=k].mean()) for k in np.unique(cats)}
        self.assertEqual(result['omit_category'],by_cat)
        self.assertEqual(result['omission_range'],[min(by_cat.values()),max(by_cat.values())])
        np.testing.assert_array_equal(weights,stats.stratified_weights(cats,291))
        self.assertFalse(np.array_equal(weights,stats.stratified_weights(cats,292)))

    def test_zero_direction_is_missing_and_run_specific_directions_can_disagree(self):
        self.banks['unit2'] = 2*self.banks['bf16']-self.banks['unit1']
        summary = stats.summarize(self.banks,self.cats,self.split)
        geo = summary['geometry']['mean3']
        self.assertAlmostEqual(geo['two_run_stacked_cosine'],-1.,places=13)
        self.assertEqual(geo['rms_l2']['unit2_minus_unit1'],.25)
        for fold in summary['crossfit']:
            block = fold['mean3']
            self.assertIsNone(block['direction'])
            self.assertIsNone(block['held_projections']['unit2_minus_unit1']['percentile95'])
            self.assertEqual(block['single_run_controls']['unit1_to_unit2']['held_mean_projection']['mean'],-.125)
        self.assertEqual(summary['whole18']['avg_unit_minus_bf16']['upper95'][0],0.)
        with self.assertRaises(ValueError):
            stats.summarize({**self.banks,'real':self.banks['real'].astype(np.float32)},self.cats,self.split)


if __name__ == '__main__':
    unittest.main()
