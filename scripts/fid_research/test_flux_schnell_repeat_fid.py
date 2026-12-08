import unittest
import numpy as np

import flux_schnell_repeat_fid as study


class NativeRepeatFit(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(882)
        self.text=rng.normal(size=(20,7))
        self.real=rng.normal(size=(38,9))
        self.banks=[tuple(rng.normal(size=(20,9)) for _ in range(2)) for _ in range(2)]
        self.ids=['prompt-'+str(i) for i in range(20)]

    def test_two_replicates_are_fit_separately_and_equal_ridge_average(self):
        fits=study.fit_replicates(self.text,self.banks,self.real,self.ids)
        archives=[dict(unit=u,challenger=c) for u,c in self.banks]
        independent=study.validate_fits(fits,self.ids,self.text,self.real,archives)
        self.assertEqual(independent['prior']['single_image_replacements'],160)
        self.assertLess(independent['fresh']['maximum_error'],1e-7)
        for nm,pair in zip(('prior','fresh'),self.banks):
            original=study.ctx.policy.fit(self.text,*pair,self.real,self.ids)
            np.testing.assert_allclose(original['symmetrized_cost'],fits[nm]['labels'],atol=1e-9)
            self.assertEqual(original['winner'],fits[nm]['winner'])
        self.assertTrue(any(abs(a-b)>1e-3 for a,b in zip(fits['prior']['labels'],fits['fresh']['labels'])))
        # Concatenating or averaging features across repetitions changes the FID objective.
        averaged=[np.mean([r[i] for r in self.banks],axis=0) for i in range(2)]
        wrong=study.ctx.policy.fit(self.text,*averaged,self.real,self.ids)
        self.assertFalse(np.allclose(wrong['symmetrized_cost'],fits['average']['labels']))

    def test_validation_fold_images_cannot_change_own_oof_predictions(self):
        orig=study.fit_replicates(self.text,self.banks,self.real,self.ids)
        changed=[tuple(x.copy() for x in r) for r in self.banks]
        fold=np.array(orig['average']['folds'])==2
        for u,h in changed:
            u[fold]+=1.9
            h[fold]-=3.1
        other=study.fit_replicates(self.text,changed,self.real,self.ids)
        for name in orig:
            np.testing.assert_allclose(np.array(orig[name]['oof_predicted_cost'])[fold],
                                       np.array(other[name]['oof_predicted_cost'])[fold],
                                       atol=1e-8,rtol=0)
        with self.assertRaises(ValueError):
            study.fit_replicates(self.text,self.banks[:1],self.real,self.ids)


if __name__=='__main__':
    unittest.main()
