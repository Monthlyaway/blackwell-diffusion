"""CPU tests of the preregistered route, contrasts, and confirmation ordering."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import flux_policy_rb_confirm as confirm
from paired_fid_sensitivity import paired_sensitivity


class ExpectedFidConfirmation(unittest.TestCase):
    def test_folded_t5_threshold_and_shape(self):
        w = np.zeros(4096)
        w[-1] = 4
        model = dict(weights=w,intercept=-1.)
        mean = np.zeros((3,4096))
        mean[:,-1] = [0,.25,.5]
        flags, logits = confirm.hard(mean,model)
        np.testing.assert_array_equal(flags,[False,False,True])
        np.testing.assert_array_equal(logits,[-1.,0.,1.])
        for invalid in (mean[:,:-1],mean.astype(np.float32),np.full_like(mean,np.nan)):
            with self.subTest(shape=invalid.shape,dtype=invalid.dtype), self.assertRaises(ValueError):
                confirm.hard(invalid,model)
        with self.assertRaises(ValueError):
            confirm.hard(mean,dict(weights=w[:-1],intercept=0))

    def test_clock_gate_excludes_any_tie_with_preregistered_comparators(self):
        scores = dict(rb=4.,unit=5.,challenger=6.,t5=7.,clip=2.,official=1.)
        self.assertTrue(confirm.clock_gate(scores))
        for key in ('unit','challenger','t5'):
            for other in (3.,4.):
                with self.subTest(key=key,other=other):
                    self.assertFalse(confirm.clock_gate({**scores,key:other}))

    def test_contrast_sign_and_paired_real_deletions(self):
        rng = np.random.default_rng(221)
        real = rng.normal(size=(40,64))
        drift = rng.normal(loc=.5,scale=.25,size=real.shape)
        scales = dict(rb=1.,unit=0.,challenger=3.,t5=1.5,clip=.5,official=1.)
        arms = {k:real+scale*drift for k,scale in scales.items()}
        stats = confirm.comparisons(arms,real)
        self.assertGreater(stats['rb_minus']['unit']['delta'],0)
        self.assertLess(stats['rb_minus']['challenger']['delta'],0)
        self.assertEqual(stats['rb_minus']['official']['delta'],0)
        for name in confirm.BASELINES:
            independent = paired_sensitivity(arms['rb'],arms[name],real,groups=10,seed=20261207)
            estimate = stats['rb_minus'][name]
            with self.subTest(name=name):
                self.assertEqual(stats['omitted_indices'],independent['omitted_indices'])
                self.assertAlmostEqual(estimate['delta'],independent['full']['difference'])
                np.testing.assert_allclose(estimate['deleted'],independent['leave_group_out_delta'])
                self.assertAlmostEqual(estimate['se'],independent['delete_group_se'])
                np.testing.assert_allclose(estimate['t95'],independent['approximate_t95'])

    def test_confirmation_requires_frozen_routes_before_opening_images(self):
        with TemporaryDirectory() as tmp, patch.object(confirm,'OUT',Path(tmp)):
            (Path(tmp)/confirm.RULE).touch()
            with patch.object(confirm,'rule',return_value={'eligible':True}), \
                 patch.object(confirm.archive,'physical_banks') as open_images, patch.object(confirm,'route') as route:
                with self.assertRaisesRegex(ValueError,'Freeze complete text routes'):
                    confirm.confirm([])
                route.assert_not_called()
                open_images.assert_not_called()

    def test_ineligible_fit_seals_zero_evaluations_and_consistency(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            panel, train = out/'panel.json', out/'selection.json'
            for path in (panel,out/confirm.REG,out/'protocol.json'):
                path.write_text('{}')
            protocol_hash = confirm.digest(out/'protocol.json')
            diagnostic = out/'diagnostic.json'
            diagnostic.write_text(json.dumps(dict(protocol=protocol_hash,decision=False)))
            selection = dict(protocol=protocol_hash,diagnostic=confirm.digest(diagnostic),eligible=False)
            train.write_text(json.dumps(selection))
            with patch.multiple(confirm,OUT=out,PANEL=panel,TRAIN=train), \
                 patch.object(confirm,'input_sources',return_value={}), \
                 patch.multiple(confirm.archive.donor,SHARED=out/'shared',OUT=out/'donor'):
                frozen = confirm.rule()
                self.assertFalse(frozen['eligible'])
                self.assertIsNone(frozen['folded'])
                receipt = confirm.read(out/confirm.RESULT)
                self.assertEqual(receipt['rule'],confirm.digest(out/confirm.RULE))
                self.assertEqual(receipt['scored_rows'],0)
                self.assertFalse(receipt['timing_eligible'])
                self.assertFalse((out/confirm.ROUTES).exists())
                with patch.object(confirm.archive,'physical_banks') as open_images:
                    confirm.confirm([])
                    open_images.assert_not_called()
                train.write_text(json.dumps({**selection,'eligible':True}))
                with self.assertRaisesRegex(ValueError,'Training decision'):
                    confirm.rule()


if __name__ == '__main__':
    unittest.main()
