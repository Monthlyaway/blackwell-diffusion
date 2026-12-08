"""CPU fixtures for repeated-response geometry, finite FID swaps and fixed-category controls."""
import unittest
import numpy as np

from flux_schnell_repeated_signal import feature_signal, reliability, gaussian_fid, AppendOneFID
from verify_flux_schnell_repeated_signal import conditioned_response, endpoint_mean_check


class RepeatedSignalTest(unittest.TestCase):
    def test_feature_geometry_reports_undefined_and_antiparallel(self):
        zero=np.zeros((3,2))
        first=np.array([[2.,0.],[1.,0.],[0.,0.]])
        second=np.array([[4.,0.],[-1.,0.],[1.,0.]])
        stats=feature_signal(dict(unit=zero,challenger=first),dict(unit=zero+2,challenger=second+2))
        np.testing.assert_array_equal(stats['defined'],[True,True,False])
        np.testing.assert_array_equal(stats['cross'],[8.,-1.,0.])
        np.testing.assert_array_equal(stats['cosine'],[1.,-1.,0.])
        np.testing.assert_allclose(stats['total'],[10.,1.,.5])
        np.testing.assert_allclose(stats['unit_repeat'],np.sqrt(8.))

    def test_label_covariance_and_signed_disagreement(self):
        a=np.array([-2.,-1.,1.,2.])
        inverse=reliability(a,-a)
        self.assertAlmostEqual(inverse['relative_repeat_covariance'],-1.)
        self.assertAlmostEqual(inverse['spearman'],-1.)
        self.assertEqual(inverse['sign_agreement'],0.)
        self.assertEqual(inverse['half_difference_mean_square'],2*np.mean(a*a))
        tied=reliability(np.full(4,-1.),np.full(4,-2.))
        self.assertIsNone(tied['spearman'])
        self.assertIsNone(tied['relative_repeat_covariance'])

    def test_distinct_prompt_control_with_unequal_category_counts(self):
        groups=np.array(['a','a','b','b','b'])
        aa=np.array([[1.,0.],[2.,1.],[3.,0.],[4.,-1.],[2.,4.]])
        bb=np.roll(aa,1,axis=0)
        explicit=np.mean([np.mean([a@bb[j] for j,g in enumerate(groups) if j!=i and g==groups[i]])
                          for i,a in enumerate(aa)])
        self.assertAlmostEqual(conditioned_response(aa,bb,groups),explicit)
        with self.assertRaisesRegex(ValueError,'at least two'):
            conditioned_response(aa[:3],bb[:3],groups[:3])

    def test_finite_mean_terms_and_append_one_match_explicit_fid(self):
        rng=np.random.default_rng(947)
        real=rng.normal(size=(7,5))
        bg=rng.normal(size=(4,5))
        unit,high=(rng.normal(size=(3,5)) for _ in range(2))
        formula=(high-unit)@(unit.mean(0)+high.mean(0)-2*real.mean(0))
        op=AppendOneFID(bg,real)
        scores=op.score(high)-op.score(unit)
        for i in range(len(unit)):
            self.assertAlmostEqual(endpoint_mean_check(unit,high,real.mean(0),i),formula[i],places=12)
            expected=gaussian_fid(np.vstack([bg,high[i]]),real)-gaussian_fid(np.vstack([bg,unit[i]]),real)
            self.assertAlmostEqual(scores[i],expected,places=8)


if __name__=='__main__':
    unittest.main()
