"""Checks that native-repeat perturbation and masks preserve their intended paired controls."""
import unittest

import numpy as np

from flux_dev_prompt_repeat4 import compare_masks, delta_summary, overlay, routed
from flux_dev_prompt_repeat4_register import OUT, PRIOR, ROOT
from flux_dev_prompt_repeat4_effects import crossed_scores, split_effect
from sana_budget_fid_math import FixedReference
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import read, digest


class RepeatControlTest(unittest.TestCase):
    def test_four_row_overlay(self):
        unit=np.arange(24,dtype=np.float32).reshape(8,3)
        source=unit.copy()
        updated=overlay(unit,np.full_like(unit[:4],-1.))
        self.assertTrue(np.array_equal(source,unit))
        self.assertTrue(np.all(updated[:4]==-1))
        self.assertTrue(np.array_equal(updated[4:],unit[4:]))
        with self.assertRaises(ValueError):
            overlay(unit,unit[:3])
        with self.assertRaises(ValueError):
            overlay(unit,unit[:4].astype(float))

    def test_signed_changes_and_decision_ties(self):
        a,b=np.array([False,False,True]),np.array([True,False,False])
        d=compare_masks(a,b)
        self.assertEqual((d['unit_to_high'],d['high_to_unit'],d['changed_indices']),(1,1,[0,2]))
        c=delta_summary(np.array([-1.,0.,2.]),np.array([3.,0.,-1.]))
        self.assertEqual(c['sign_flips'],2)
        fit=dict(winner='unit',model=dict(weights=[1.],intercept=0.))
        adaptive,selected=routed(fit,np.array([[-1.],[0.],[1.]]))
        self.assertEqual(adaptive.tolist(),[True,False,False])
        self.assertEqual(selected.tolist(),[False]*3)

    def test_local_native_source_receipts(self):
        if not (OUT/'result.json').is_file():
            self.skipTest('Repeat results unavailable')
        source=read(OUT/'result.json')['physical']
        prior=read(PRIOR/'result.json')
        for arm,name in [('center','original'),('native_smoke','repeat')]:
            proof=source['arm_rows'][name]
            if any(not (ROOT/row['path']).is_file() for row in proof):
                self.skipTest('Full native PNG archives unavailable')
            actual=[digest(ROOT/row['path']) for row in proof]
            self.assertEqual(actual,prior['arms'][arm]['image_hashes'])
            self.assertEqual(actual,[row['image_sha256'] for row in proof])
            self.assertEqual([row['id'] for row in proof],prior['manifest_ids'])
            self.assertEqual([row['seed'] for row in proof],prior['seeds'])

    def test_factorial_scores_and_identity(self):
        rng=np.random.default_rng(441)
        orig,rep,hi,real=rng.normal(size=(4,12,16))
        units={'original':orig,'repeat':overlay(orig,rep[:4])}
        masks={'original':np.arange(12)%3==0,'repeat':np.arange(12)%2==0}
        ids=np.arange(2,9)
        table=crossed_scores(FixedReference(real),units,hi,masks,ids)
        for bank,x in units.items():
            for rule,mask in masks.items():
                direct=gaussian_fid(np.where(mask[:,None],hi,x)[ids],real)
                self.assertAlmostEqual(table[bank][rule],direct,places=10)
        effect=split_effect(table)
        self.assertAlmostEqual(effect['image_bank']+effect['rerouted'],effect['total'],places=12)


if __name__=='__main__':
    unittest.main()
