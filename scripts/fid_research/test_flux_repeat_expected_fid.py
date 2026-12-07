import unittest

import numpy as np

from flux_policy_rb_math import coordinate_gradient, optimize
from flux_repeat_expected_fid_math import TwoRunFID, fit_two_runs
from sana_budget_fid_math import FixedReference


class TwoRunTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(33)
        ref = FixedReference(rng.normal(size=(19, 6)))
        self.a, self.b = [ref.bind(rng.normal(size=(16, 6))) for _ in range(2)]
        self.low = np.arange(8)
        self.high = self.low + 8
        self.text = rng.normal(size=(8, 5))
        self.options = dict(steps=7, contexts=3, coordinates=4, dims=2, penalty=.04, rate=.06)

    def test_duplicating_one_run_reproduces_existing_optimizer(self):
        head, info = optimize(self.a, self.low, self.high, self.text, 19, **self.options)
        new, other = fit_two_runs(TwoRunFID(self.a, self.a), self.low, self.high, self.text, 19, **self.options)
        np.testing.assert_allclose(new['weights'], head['weights'], rtol=0, atol=1e-11)
        self.assertAlmostEqual(new['intercept'], head['intercept'], places=11)
        np.testing.assert_allclose(info['initial'], other['initial'], atol=1e-12)

    def test_conditioned_gradient_averages_complete_run_gradients(self):
        joint = TwoRunFID(self.a, self.b)
        args = (self.low, self.high, self.text, np.arange(5)*.1, self.low % 3 == 1, self.low[::2])
        separate = [coordinate_gradient(b, *args) for b in (self.a, self.b)]
        np.testing.assert_allclose(coordinate_gradient(joint, *args), np.mean(separate, axis=0), atol=1e-12)
        self.assertNotAlmostEqual(self.a.fid(self.low), self.b.fid(self.low), places=4)

if __name__ == '__main__':
    unittest.main()
