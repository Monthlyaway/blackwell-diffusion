import unittest

import numpy as np

from flux_gain_permutation_fid import path_costs
from sana_budget_fid_math import FixedReference


class PairGame:
    def fid(self, indices):
        a,b,c = np.asarray(indices)>=3
        return float(a) + 2*float(b) - float(c) + 4*float(a and b)


class Permutations(unittest.TestCase):
    def test_pairwise_interaction_has_equal_shares(self):
        draws = path_costs(PairGame(),np.arange(3),np.arange(3)+3)
        np.testing.assert_allclose(draws/3,np.tile([3,4,-1],(len(draws),1)))

    def test_no_change_is_zero(self):
        rng = np.random.default_rng(2)
        f = rng.normal(size=(6,4))
        bank = FixedReference(rng.normal(size=(9,4))).bind(f)
        draws = path_costs(bank,np.arange(6),np.arange(6),pairs=2)
        np.testing.assert_array_equal(draws,0.)

    def test_omitted_rows_never_enter_fid(self):
        class Subset:
            def fid(self,indices):
                if not set(indices)<= {1,3,5,7}:
                    raise AssertionError('Held-out row entered supervision')
                return float(sum(indices))
        costs = path_costs(Subset(),np.array([1,3]),np.array([5,7]),pairs=2)
        np.testing.assert_allclose(costs,8)
