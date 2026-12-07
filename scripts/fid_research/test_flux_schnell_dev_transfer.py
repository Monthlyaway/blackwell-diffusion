import unittest

import numpy as np

import flux_schnell_dev_transfer as x


class TransferTests(unittest.TestCase):
    def test_original_rule_signs_including_ties(self):
        text=np.array([[0.,1.],[1.,0.],[2.,-1.]])
        head=dict(weights=[1.,0.],intercept=-1.)
        expected,old,values=x.apply_policies(text,head,head)
        np.testing.assert_array_equal(expected,[False,False,True])
        np.testing.assert_array_equal(old,[True,False,False])
        self.assertEqual(values['expected_logit'],[-1.,0.,1.])

    def test_group_deletions_use_actual_masked_endpoint_and_registered_real_mode(self):
        rng=np.random.default_rng(44)
        n=16
        unit=rng.normal(size=(n,8))
        high=rng.normal(size=(n,8))
        masks={'unit':np.zeros(n,bool),'high':np.ones(n,bool)}
        masks.update({k:rng.random(n)>.4 for k in x.ROUTERS})
        groups=rng.permutation(n).reshape(8,2)
        for ref,matched in [(rng.normal(size=(n,8)),True),(rng.normal(size=(27,8)),False)]:
            summary=x.measured_panel(masks,unit,high,ref,groups,matched)
            label='schnell_expected'
            actual=np.where(masks[label][:,None],high,unit)
            for group,deleted in zip(groups,summary['deleted_scores'],strict=True):
                keep=np.setdiff1d(np.arange(n),group)
                expected=x.gaussian_fid(actual[keep],ref[keep] if matched else ref)
                self.assertAlmostEqual(deleted[label],expected,places=9)
            self.assertAlmostEqual(summary['comparisons'][label+'_minus_unit']['delta'],
                                   x.gaussian_fid(actual,ref)-x.gaussian_fid(unit,ref),places=9)


if __name__=='__main__':
    unittest.main()
