"""CPU regressions for nesting the threshold inside the outer-training rows."""
import unittest
from unittest.mock import patch

import numpy as np

import flux_hard_threshold_nested as nested


class NestedCalibration(unittest.TestCase):
    def test_inner_prior_only_sees_complementary_run_one_rows(self):
        labels = np.repeat([0,2,3],4)
        text = np.arange(len(labels),dtype=float)[:,None]
        ref = nested.FixedReference(np.linspace(-1.,1.,21)[:,None])
        data = [dict(unit=text+100*j,challenger=text+10+100*j) for j in (0,1)]
        calls = []
        def observe_optimizer(bank,lo,hi,x,seed,**kw):
            inner = seed-777-100-4
            complement = text[labels!=inner]
            np.testing.assert_array_equal(x,complement)
            np.testing.assert_allclose(bank.offsets+ref.mean,np.vstack((complement,complement+10)),atol=1e-12)
            np.testing.assert_array_equal(lo,np.arange(len(complement)))
            np.testing.assert_array_equal(hi,lo+len(lo))
            calls.append((inner,seed))
            return dict(weights=[0.],intercept=float(inner)),dict(final=[],trace=[])
        def observe_cut(logits,lo,hi,banks):
            np.testing.assert_array_equal(logits,labels)
            self.assertEqual(len(banks),2)
            for bank, src in zip(banks,data,strict=True):
                np.testing.assert_allclose(bank.offsets+ref.mean,np.vstack((src['unit'],src['challenger'])),atol=1e-12)
            return dict(threshold=2.,interval=[2.,3.])
        with patch.object(nested,'optimize',side_effect=observe_optimizer):
            result = nested.calibrate(data,text,labels,1,ref,777,{},observe_cut)
        self.assertEqual(calls,[(0,881),(2,883),(3,884)])
        np.testing.assert_array_equal(result['inner_mask'],labels>2.)
        for job in result['inner_fit']:
            self.assertEqual(set(job['train']).intersection(job['test']),set())
            self.assertEqual(sorted(job['train']+job['test']),list(range(len(labels))))
        invalid = labels.copy()
        invalid[0] = 1
        with self.assertRaisesRegex(ValueError,'Outer training subset'):
            nested.calibrate(data,text,invalid,1,ref,777,{},observe_cut)

    def test_realized_fids_are_two_distinct_physical_runs(self):
        rng = np.random.default_rng(32)
        real = rng.normal(size=(28,7))
        data = [dict(unit=rng.normal(size=(16,7)),challenger=rng.normal(loc=j,size=(16,7))) for j in (0,1)]
        ref = nested.FixedReference(real)
        mask = np.arange(16)%3==0
        summary = nested.evaluate(mask,[nested.bound(ref,d) for d in data],data,real)
        direct = [nested.gaussian_fid(np.where(mask[:,None],d['challenger'],d['unit']),real) for d in data]
        np.testing.assert_allclose(summary['per_run'],direct,atol=1e-7,rtol=0)
        self.assertAlmostEqual(summary['mean'],sum(direct)/2,places=7)
        self.assertEqual(summary['high_count'],6)


if __name__=='__main__':
    unittest.main()
