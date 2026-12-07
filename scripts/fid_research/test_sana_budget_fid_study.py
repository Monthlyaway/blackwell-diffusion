"""Check frozen prompt budgets, direct-FID assignments and bidirectional midpoint holdout routing."""
from collections import Counter
import unittest
from unittest.mock import patch

import numpy as np

import sana_budget_fid_register as reg
import sana_budget_fid_study as study
from verify_deployment_table import gaussian_fid


class AllocationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [dict(id=f'id-{i}',category=f'cat-{i%10}') for i in range(400)]

    def check_plan(self, plan):
        a,b,r = (set(plan[k]) for k in ('unique_a','unique_b','repeated'))
        self.assertEqual([len(a),len(b),len(r)], [100]*3)
        self.assertFalse(a & b)
        self.assertLessEqual(r, a|b)
        for part,n in ((a,10),(b,10),(r,10),(a&r,5),(b&r,5)):
            counts = Counter(self.rows[i]['category'] for i in part)
            self.assertEqual(sorted(counts.values()),[n]*10)

    def test_all_strata_and_salts(self):
        plans = list(reg.historical_allocations(self.rows))
        self.assertEqual(len({reg.objhash(q) for q in plans}),32)
        for plan in plans:
            self.check_plan(plan)
        panels = reg.split(self.rows,'midpoint/fold')
        self.assertEqual(set(panels[0])|set(panels[1]),set(range(400)))
        self.assertFalse(set(panels[0])&set(panels[1]))
        for f,ids in enumerate(panels):
            self.check_plan(reg.allocation(self.rows,ids,f'midpoint/{f}'))

    def test_distinct_process_means_and_opposite_holdout(self):
        rng = np.random.default_rng(23834)
        panels = [dict(fold=sorted(ids),**reg.allocation(self.rows,ids,f'midpoint/{f}'))
                  for f,ids in enumerate(reg.split(self.rows,'midpoint/fold'))]
        banks = {p:{a:rng.normal(3*j+i, 1, (400,6)) for i,a in enumerate(reg.MID_ARMS)} for j,p in enumerate(reg.PASSES)}
        real,matched = rng.normal(size=(41,6)),rng.normal(size=(400,6))
        design = dict(prospective=dict(panels=panels))
        with patch.object(study,'training_reference',return_value=(real,{})), \
             patch.object(study,'midpoint_inputs',return_value=(banks,matched,{})), patch.object(study,'sha',return_value='test'):
            result = study.midpoint(design,self.rows)
        for i,output in enumerate(result['directions']):
            plan,held = panels[i],panels[1-i]['fold']
            self.assertEqual([output['search_fold'], output['holdout_fold']], [i,1-i])
            for a in reg.MID_ARMS:
                x,y = [banks[p][a] for p in reg.PASSES]
                unique = np.vstack([x[plan['unique_a']],y[plan['unique_b']]])
                self.assertAlmostEqual(output['scores']['unique200'][a],gaussian_fid(unique,real),places=9)
                repeated = np.mean([gaussian_fid(b[plan['repeated']],real) for b in (x,y)])
                self.assertAlmostEqual(output['scores']['repeat100x2'][a],repeated,places=9)
                fid = np.mean([gaussian_fid(b[held],matched[held]) for b in (x,y)])
                self.assertAlmostEqual(output['eval_mean_fid200'][a],fid,places=9)

    def test_ties_and_regret(self):
        scores = {r:dict(fd=1.,stock=1.,mse=1.) for r in study.RULES}
        observed = dict(fd=10.,stock=12.,mse=14.)
        res = study.decisions(reg.MID_ARMS,scores,observed)
        self.assertEqual(res['choices'],dict(unique200='stock',repeat100x2='stock'))
        self.assertEqual(res['unique_minus_repeat'],0.)
        self.assertEqual(res['regret'],dict.fromkeys(study.RULES,2.))
        scores['repeat100x2']['mse'] = float('nan')
        with self.assertRaises(ValueError):
            study.decisions(reg.MID_ARMS,scores,observed)


if __name__ == '__main__':
    unittest.main()
