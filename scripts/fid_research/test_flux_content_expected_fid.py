import unittest
from unittest.mock import patch

import numpy as np

import flux_content_expected_fid as study


class ContentPolicyTests(unittest.TestCase):
    def test_crossfit_never_sees_held_image_or_text_in_its_preprocessing(self):
        labels=np.tile(np.arange(4),4)
        text=np.arange(16,dtype=float)[:,None]
        bank={k:text+offset for k,offset in [('unit',2.),('challenger',20.)]}
        ref=study.FixedReference(np.arange(20,dtype=float)[:,None])
        seen=[]
        def fit(op,lo,hi,x,seed,**opts):
            hold=seed-1-555
            take=labels!=hold
            np.testing.assert_array_equal(x,text[take])
            np.testing.assert_array_equal(op.offsets+ref.mean,np.vstack([bank[k][take] for k in ('unit','challenger')]))
            np.testing.assert_array_equal(lo,np.arange(12))
            np.testing.assert_array_equal(hi,lo+12)
            seen.append(hold)
            return dict(weights=[.5],intercept=hold),dict(trace=[],final=[])
        with patch.object(study,'optimize',side_effect=fit):
            values,proof=study.train_subsets(text,bank,ref,labels,555,{})
        self.assertEqual(seen,[0,1,2,3])
        np.testing.assert_array_equal(values,.5*text[:,0]+labels)
        self.assertTrue(all(not set(a['training_rows'])&set(a['validation_rows']) for a in proof))

    def test_secondary_gate_is_strict_for_both_quality_and_cross_model_stability(self):
        scores={'content':10.,'unit':11.,'high':12.,'full_expected':10.2}
        self.assertTrue(study.secondary(1,256,scores,79))
        for role in ['unit','high','full_expected']:
            self.assertFalse(study.secondary(120,256,{**scores,role:10.},79))
        self.assertFalse(study.secondary(0,256,scores,10))
        self.assertFalse(study.secondary(256,256,scores,10))
        self.assertFalse(study.secondary(120,256,scores,80))

    def test_delete_groups_use_only_genuine_physical_endpoint_rows(self):
        rng=np.random.default_rng(14)
        u,h=rng.normal(size=(2,16,5))
        bank={'unit':u,'challenger':h}
        masks={k:rng.uniform(size=16)>.5 for k in study.NAMES}
        for ref,match in [(rng.normal(size=(16,5)),True),(rng.normal(size=(27,5)),False)]:
            score=study.physical_fid(bank,ref,masks,match)
            mixed={k:np.where(m[:,None],h,u) for k,m in masks.items()}
            unit=score['content_minus']['unit']
            for omitted,delta in zip(score['groups'],unit['deleted'],strict=True):
                ix=np.setdiff1d(np.arange(16),omitted); actual_ref=ref[ix] if match else ref
                expected=study.gaussian_fid(mixed['content'][ix],actual_ref)-study.gaussian_fid(mixed['unit'][ix],actual_ref)
                self.assertAlmostEqual(delta,expected,places=9)


if __name__=='__main__':
    unittest.main()
