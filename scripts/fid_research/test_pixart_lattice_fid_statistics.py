"""Independent CPU checks of the crossed FID analysis and release-donor replay."""
import unittest

import numpy as np

import pixart_lattice_fid_donor as donor
import pixart_lattice_fid_statistics as study


def covariance_fid(generated, reference):
    """Compute the plug-in Fréchet distance in feature space using symmetric eigensystems."""
    mean_difference = generated.mean(axis=0) - reference.mean(axis=0)
    cov_g = np.cov(generated, rowvar=False, ddof=1)
    cov_r = np.cov(reference, rowvar=False, ddof=1)
    eigenvalues, basis = np.linalg.eigh(cov_r)
    root_r = (basis * np.sqrt(eigenvalues)) @ basis.T
    middle = root_r @ cov_g @ root_r
    cross = np.sqrt(np.linalg.eigvalsh(middle)).sum()
    return mean_difference @ mean_difference + np.trace(cov_g + cov_r) - 2 * cross


class FactorialTest(unittest.TestCase):
    def test_unique_arms_collapse_only_within_one_backend(self):
        for first, second, count in [('keys','values',6), ('keys','keys',4), ('svd32','values',4),
                                     ('keys','svd32',4), ('svd32','svd32',2)]:
            with self.subTest(first=first, second=second):
                roles, physical = study.factorial(first, second)
                self.assertEqual(len(physical), count)
                for backend in ('release','hybrid'):
                    for role, candidate in [('baseline','svd32'), ('release_selected',first),
                                            ('hybrid_selected',second)]:
                        self.assertEqual(physical[roles[backend][role]], [backend,candidate])
                self.assertTrue(set(roles['release'].values()).isdisjoint(roles['hybrid'].values()))
                self.assertEqual(set(physical), set(roles['release'].values()) | set(roles['hybrid'].values()))
        with self.assertRaisesRegex(ValueError,'Unknown FID200 winner'):
            study.factorial('unregistered','keys')

    def test_alias_cancellation_preserves_backend_effect_at_fixed_weights(self):
        roles, physical = study.factorial('keys','keys')
        index = np.arange(11,dtype=np.float64)
        samples = {a:index*(i+1)+0.5*i for i,a in enumerate(physical)}
        results = study.contrasts(samples, roles)
        for name in ('release_hybrid_selection_minus_release_selection',
                     'hybrid_hybrid_selection_minus_release_selection','selection_by_backend_interaction'):
            self.assertEqual(results[name], dict(coefficients={},estimate=0.,leave_group_out=[0.]*10,
                                               delete_group_se=0.,approximate_t95=[0.,0.]))
        delta = samples['hybrid--keys'] - samples['release--keys']
        r = results['hybrid_minus_release_hybrid_selected']
        self.assertEqual(r['coefficients'], {'hybrid--keys':1,'release--keys':-1})
        np.testing.assert_array_equal([r['estimate'],*r['leave_group_out']], delta)


class PairedFIDTest(unittest.TestCase):
    def check_estimates(self, actual, samples):
        full, dropped = samples[0], samples[1:]
        # Standard delete-a-group jackknife; 2.262157... is the .975 quantile for nine degrees of freedom.
        se = 3. / np.sqrt(10.) * np.linalg.norm(dropped-dropped.mean())
        expected_ci = [full-2.262157162798203*se, full+2.262157162798203*se]
        np.testing.assert_allclose([actual['estimate'], *actual['leave_group_out']], samples, rtol=1e-10,atol=1e-11)
        np.testing.assert_allclose(actual['delete_group_se'],se,rtol=1e-10,atol=1e-11)
        np.testing.assert_allclose(actual['approximate_t95'],expected_ci,rtol=1e-10,atol=1e-11)

    def test_independent_covariance_oracle_for_six_cells_all_paired_differences(self):
        roles, physical = study.factorial('keys', 'values')
        rng = np.random.default_rng(56193)
        groups = rng.permutation(np.tile(np.arange(10),6))
        real = rng.normal(size=(60,4)) @ np.array([[1.,0.,.4,0.],[.1,.8,.3,0.],
                                                   [.4,0.,1.,.2],[0.,.5,0.,.9]])
        banks = {'reference': real}
        for i,a in enumerate(physical,1):
            # Unequal group influence and non-commuting arm/reference covariances exercise paired SE.
            matrix = np.eye(4) + .14 * rng.normal(size=(4,4))
            banks[a] = real @ matrix + .04*i*groups[:,None]*rng.normal(size=(1,4)) + .2*rng.normal(size=real.shape)
        measured = study.heldout(banks, roles, groups)
        masks = [np.ones(len(real),dtype=bool), *(groups!=g for g in range(10))]
        scores = {a:np.array([covariance_fid(banks[a][m],real[m]) for m in masks]) for a in physical}
        for a,expected in scores.items():
            self.check_estimates(measured['absolute'][a],expected)

        rb,rk,rv = (scores['release--'+name] for name in ('svd32','keys','values'))
        hb,hk,hv = (scores['hybrid--'+name] for name in ('svd32','keys','values'))
        expected = dict(primary_deployed=hv-rb,
                        release_hybrid_selection_minus_release_selection=rv-rk,
                        release_release_selected_minus_baseline=rk-rb,
                        release_hybrid_selected_minus_baseline=rv-rb,
                        hybrid_hybrid_selection_minus_release_selection=hv-hk,
                        hybrid_release_selected_minus_baseline=hk-hb,
                        hybrid_hybrid_selected_minus_baseline=hv-hb,
                        hybrid_minus_release_baseline=hb-rb,
                        hybrid_minus_release_release_selected=hk-rk,
                        hybrid_minus_release_hybrid_selected=hv-rv,
                        selection_by_backend_interaction=(hv-hk)-(rv-rk))
        self.assertEqual(set(expected),set(measured['contrasts']))
        for name, vector in expected.items():
            with self.subTest(name=name):
                self.check_estimates(measured['contrasts'][name],vector)
        self.assertEqual(measured['contrasts']['selection_by_backend_interaction']['coefficients'],
                         {'hybrid--values':1, 'hybrid--keys':-1, 'release--values':-1, 'release--keys':1})
        with self.assertRaisesRegex(ValueError,'ten deletion groups'):
            study.heldout(banks,roles,np.minimum(groups,8))
        with self.assertRaisesRegex(ValueError,'ten deletion groups'):
            study.heldout(banks,roles,groups[:-1])


class DonorReplayTest(unittest.TestCase):
    def test_roundoff_in_fid_does_not_relax_source_identity(self):
        expected = dict(n=200, roles=['release','keys'], scores={'fid':187.32})
        donor.compare(expected | {'scores':{'fid':187.320000001}},expected)
        for wrong in [expected | {'scores':{'fid':187.32001}}, expected | {'scores':{'fid':np.nan}},
                      expected | {'n':200.0}, expected | {'roles':['keys','release']},
                      expected | {'roles':('release','keys')}, expected | {'extra':None}]:
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                donor.compare(wrong,expected)


if __name__ == '__main__':
    unittest.main()
