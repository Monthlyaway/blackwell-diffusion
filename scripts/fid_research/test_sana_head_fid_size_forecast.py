"""Regression checks for nested, row-aligned finite-size forecasts on fixed heads."""
from collections import Counter
import unittest

import numpy as np

import sana_head_fid_size_forecast as study


class FiniteSizeTest(unittest.TestCase):
    def test_partitions_preserve_category_and_nesting(self):
        rows=[dict(id='r'+str(i),category=f'c{i%10}') for i in range(400)]
        groups=study.partitions(rows,4)
        for n,blocks in groups.items():
            self.assertEqual(sorted(i for block in blocks for i in block),list(range(400)))
            for block in blocks:
                self.assertEqual(sorted(Counter(rows[i]['category'] for i in block).values()),[n//10]*10)
            if n>50:
                self.assertEqual(blocks,[sorted(a+b) for a,b in zip(groups[n//2][::2],groups[n//2][1::2],strict=True)])
        self.assertNotEqual(groups[200],study.partitions(rows,5)[200])

    def test_affine_recovery_and_finite_target_can_reverse_rank(self):
        alpha=np.array([0.,-.3,.4]); beta=np.array([0.,90.,-80.])
        values={n:alpha+beta/n for n in (50,100,200)}
        np.testing.assert_allclose(study.forecast(values,400),alpha+beta/400,atol=1e-13)
        np.testing.assert_allclose(study.forecast(values,np.inf),alpha,atol=1e-13)
        true=dict(zip(study.ARMS,(70.+alpha+beta/400).tolist(),strict=True))
        self.assertEqual(study.assess(values[200],true)['winner'],'stock')
        output=study.assess(study.forecast(values,400),true)
        self.assertEqual(output['winner'],'static')
        self.assertEqual(output['regret'],0.)
        self.assertAlmostEqual(output['margin_mae'],0.,places=12)

    def test_full_budget_ols_omits_full_measurement_and_shares_arm_indices(self):
        rng=np.random.default_rng(307)
        values={n:rng.normal(size=(400//n,3)) for n in study.SIZES}
        truth=dict(zip(study.ARMS,[1.,2.,3.],strict=True))
        pred=study.predictions(values,0,8,truth)
        values[400]*=-100
        rerun=study.predictions(values,0,8,truth)
        self.assertEqual(pred['ols_to400_from50_100_200'],rerun['ols_to400_from50_100_200'])
        self.assertNotEqual(pred['raw400'],rerun['raw400'])
        expected=values[200][1]
        out=study.predictions(values,4,4,truth)['raw200']['predicted_minus_stock']
        np.testing.assert_array_equal([out[a] for a in study.ARMS],expected)


if __name__=='__main__':
    unittest.main()
