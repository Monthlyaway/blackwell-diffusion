"""CPU regressions for the centered SANA FID5000 gate and physical control lineage."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from scipy.stats import t

import sana_centered_key_final5000 as final
from search_fid_features import fid_terms


def fingerprint(name):
    return sha256(name.encode()).hexdigest()


BASE = fingerprint('baseline')
PARENT = fingerprint('parent')
CENTERED = fingerprint('centered')


class CenteredFinalTests(TestCase):
    def setUp(self):
        self.roles = {'baseline':BASE, 'parent':PARENT, 'centered_full':CENTERED}
        self.scores = {'baseline':{'fid':100.}, 'parent':{'fid':98.}, 'centered_full':{'fid':99.}}
        self.medians = {'baseline':1., 'parent':.99, 'centered_full':1.05}
        self.source = dict(roles=dict(baseline='k0_v0', selected='k4_v2'),
                           packed_sha256={'k0_v0':BASE, 'k4_v2':PARENT})

    def gate(self, roles=None, scores=None, times=None):
        return final.promotion('centered_full', self.roles if roles is None else roles,
                               self.scores if scores is None else scores,
                               self.medians if times is None else times)

    def test_strict_fid400_improvement_and_inclusive_latency_limit(self):
        # Registered primary threshold compares with ordinary SVD32.
        self.assertTrue(self.gate())
        self.assertFalse(self.gate(scores=dict(self.scores, centered_full={'fid':100.})))
        self.assertFalse(self.gate(times=dict(self.medians, centered_full=1.050001)))

    def test_equal_physical_checkpoint_never_counts_as_a_new_winner(self):
        for alias in (BASE, PARENT):
            with self.subTest(alias=alias):
                self.assertFalse(self.gate(roles=dict(self.roles, centered_full=alias)))
        self.assertFalse(final.promotion('parent', self.roles, self.scores, self.medians))

    def test_nonfinite_fid_and_latency_are_rejected(self):
        for scores,times in ((dict(self.scores,centered_full={'fid': float('nan')}),self.medians),
                             (self.scores,dict(self.medians,baseline=float('nan')))):
            with self.assertRaises(ValueError):
                self.gate(scores=scores,times=times)

    def test_controls_map_to_the_exact_physical_parent_roles(self):
        self.assertEqual(final.controls(self.roles,self.source),{'baseline':'k0_v0', 'parent':'k4_v2'})

    def test_control_labels_and_hashes_cannot_be_substituted(self):
        original = self.source['packed_sha256']
        cases = [
            dict(roles=dict(baseline='k2_v2',selected='k4_v2'),packed_sha256={'k2_v2':BASE,'k4_v2':PARENT}),
            dict(self.source,packed_sha256=dict(original,k4_v2=CENTERED)),
            dict(self.source,roles=dict(baseline='k4_v2',selected='k0_v0')),
        ]
        for source in cases:
            with self.subTest(source=source), self.assertRaises(ValueError):
                final.controls(self.roles,source)

    def test_three_native_arms_match_sample_space_fid_with_balanced_paired_omissions(self):
        rng = np.random.default_rng(894)
        rows = [dict(id=str(i),category=str(i%10)) for i in range(100)]
        labels = final.study.groups(rows)
        real = rng.normal(size=(100,5)) @ rng.normal(size=(5,5))
        latent = rng.normal(size=(100,5))
        banks = {a:latent @ rng.normal(size=(5,5)) + rng.normal(size=5)
                 for a in ('parent','selected','baseline')}
        result = final.estimates(banks,real,labels)
        controls = ('baseline','parent')
        deltas = {a:[] for a in controls}
        for i, keep in enumerate([slice(None), *(labels!=g for g in range(10))]):
            if i:
                categories = [r['category'] for r,k in zip(rows,keep,strict=True) if not k]
                self.assertEqual(sorted(categories),list(map(str,range(10))))
            sample_scores = {a:fid_terms(x[keep],real[keep]) for a,x in banks.items()}
            actual = result['scores'] if i==0 else result['deleted_scores'][i-1]
            for a,score in sample_scores.items():
                for name in ('fid','mean_squared_distance','covariance_distance'):
                    self.assertAlmostEqual(actual[a][name],score[name],places=9)
            for a in controls:
                deltas[a].append(sample_scores['selected']['fid']-sample_scores[a]['fid'])
        for a in controls:
            full, *omitted = deltas[a]
            contrast = result['contrasts']['selected_minus_'+a]
            se = np.sqrt(.9*np.square(omitted-np.mean(omitted)).sum())
            half_width = t.ppf(.975,9)*se
            self.assertAlmostEqual(contrast['delta'],full,places=9)
            self.assertAlmostEqual(contrast['se'],se,places=9)
            np.testing.assert_allclose(contrast['delete_group_deltas'],omitted,atol=1e-9,rtol=0)
            np.testing.assert_allclose(contrast['approximate_t95'],[full-half_width,full+half_width],atol=1e-9,rtol=0)

    def test_three_arm_score_rejects_unequal_omissions(self):
        real = np.ones((30,3))
        banks = {a:real for a in ('baseline','parent','selected')}
        labels = np.tile(np.arange(10),3)
        labels[0] = 1
        with self.assertRaises(ValueError):
            final.estimates(banks,real,labels)

    def test_closed_gate_records_zero_final_images_without_gpu(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            folder = Path(tmp)
            stack.enter_context(patch.object(final,'OUT',folder))
            stack.enter_context(patch.object(final,'register',return_value=([],{})))
            stack.enter_context(patch.object(final,'bind',return_value=([], [], {}, {}, {}, {})))
            stack.enter_context(patch.object(final,'freeze',return_value=dict(advance=False)))
            measured = stack.enter_context(patch.object(final,'measure'))
            final.record(folder/'protocol.json',{})
            final.record(folder/'implementation.json',{})
            final.run('run')
            measured.assert_not_called()
            self.assertFalse(final.read(folder/'selection.json')['advance'])
            completed = final.read(folder/'completion.json')
            self.assertEqual((completed['status'], completed['n']), ('not_advanced',0))
            self.assertEqual(list(folder.rglob('*.png')), [])


if __name__=='__main__':
    main()
