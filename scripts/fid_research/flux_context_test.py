"""Regression checks for folded routes and paired whole-image FID calculations."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from flux_context_gain import check_fold, fold_model, save
from flux_context_evaluate import mask_for_winner, paired_panels
from paired_fid_sensitivity import paired_sensitivity


class ContextGainTest(unittest.TestCase):
    def test_projected_token_mean_and_bias_fold(self):
        rng = np.random.default_rng(52)
        x = rng.normal(size=(9,7,11))
        x[:,-3:] = .25
        w,b = rng.normal(size=(5,11)),rng.normal(size=5)
        # Mimic exact BF16 cache values, including the nonzero padded positions.
        x = torch.tensor(x).bfloat16().double().numpy()
        mean = x.mean(axis=1)
        h = (x @ w.T + b).mean(axis=1)
        self.assertTrue(np.allclose(h,mean @ w.T + b))
        self.assertFalse(np.allclose(h,x[:,:-3].mean(axis=1) @ w.T + b))
        head = dict(weights=rng.normal(size=5).tolist(),intercept=-.55)
        error,score = check_fold(mean,h,head,fold_model(w,b,head))
        self.assertLess(error,1e-11)
        self.assertEqual(score.shape,(9,))

    def test_policy_and_zero_cost_tie(self):
        x = np.array([[0.,0.],[1.,1.],[-1.,-1.]])
        head = dict(weights=[1.,1.],intercept=0.)
        _,score = check_fold(x,x,head,head)
        adaptive = score<0
        self.assertEqual(adaptive.tolist(),[False,False,True])
        for winner,target in [('unit',[False]*3),('challenger',[True]*3),('adaptive',adaptive.tolist())]:
            self.assertEqual(mask_for_winner(winner,adaptive).tolist(),target)
        with self.assertRaises(ValueError):
            mask_for_winner('unknown',adaptive)
        with self.assertRaises(ValueError):
            check_fold(x,x,head,dict(weights=[-1.,-1.],intercept=0.))

    def test_paired_scores_match_independent_reference(self):
        rng = np.random.default_rng(26)
        unit,challenger,real = rng.normal(size=(3,32,48))
        mask = np.arange(32)%3 == 1
        adaptive = np.where(mask[:,None],challenger,unit)
        arms = dict(adaptive=adaptive,selected=adaptive,unit=unit,challenger=challenger)
        result = paired_panels(arms,real,17)
        direct = paired_sensitivity(adaptive,unit,real,8,17)
        self.assertEqual(result['groups'],direct['omitted_indices'])
        self.assertAlmostEqual(result['scores']['adaptive'],direct['full']['candidate'],places=10)
        self.assertTrue(np.allclose(result['paired']['selected_minus_unit']['approximate_t95'],
                                    direct['approximate_t95'],atol=1e-10))

    def test_immutable_selection(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'selection.json'
            save(path,{'winner':'unit'})
            save(path,{'winner':'unit'})
            with self.assertRaises(ValueError):
                save(path,{'winner':'adaptive'})


if __name__ == '__main__':
    unittest.main()
