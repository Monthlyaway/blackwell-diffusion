import unittest
from pathlib import Path

import numpy as np
from diffusers import FlowMatchEulerDiscreteScheduler
from scipy.optimize import minimize

from flux_error_grid_math import LOWER, STOCK, UPPER, fit_widths, physical_sigmas, velocity_gram


class ErrorGrid(unittest.TestCase):
    def test_gram_retains_cross_step_residuals(self):
        rng = np.random.default_rng(986)
        x = rng.normal(size=(4, 8, 6)).astype(np.float32)
        y = rng.normal(size=x.shape).astype(np.float32)
        g = velocity_gram(x, y)
        h = np.array([0.2, 0.3, 0.27, 0.23])
        expected = np.mean(np.tensordot(h, x.astype(float)-y, axes=1)**2)
        self.assertAlmostEqual(float(h @ g @ h), expected)
        with self.assertRaises(ValueError):
            velocity_gram(x, y[:, :2])

    def test_flat_and_partially_flat_objective(self):
        for g in (np.ones((4, 4)), np.zeros((4, 4)), np.eye(4)):
            np.testing.assert_allclose(fit_widths(g), STOCK, atol=1e-12)
        h = fit_widths(np.diag([2., 0., 0., 0.]))
        np.testing.assert_allclose(h, [LOWER] + [(1-LOWER)/3]*3, atol=1e-12)

    def test_matches_independent_constrained_solver_and_rescaling(self):
        rng = np.random.default_rng(139)
        for dim in (1, 2, 3, 4, 17):
            for _ in range(5):
                x = rng.normal(size=(4, dim))
                g = x @ x.T / dim
                h = fit_widths(g)
                self.assertAlmostEqual(sum(h), 1.)
                self.assertTrue(np.all(h >= LOWER-1e-12) and np.all(h <= UPPER+1e-12))
                opt = minimize(lambda p: p @ g @ p, STOCK.copy(), jac=lambda p: 2*g@p, method='SLSQP',
                               bounds=[(LOWER, UPPER)]*4, constraints={'type':'eq','fun':lambda p:p.sum()-1},
                               options={'ftol':1e-12})
                self.assertTrue(opt.success, opt.message)
                self.assertLess(abs(h@g@h-opt.fun), 1e-9)
                np.testing.assert_allclose(fit_widths(g*1e-22), h, atol=1e-10)
        for g in (np.full((4,4), np.nan), np.diag([1, 1, -1, 1]), np.triu(np.ones((4,4)))):
            with self.assertRaises(ValueError):
                fit_widths(g)

    def test_actual_euler_scheduler_realizes_time_grid(self):
        root = Path(__file__).resolve().parents[2]
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(root/'artifacts/models/flux/scheduler'),
                                                                   local_files_only=True)
        h = fit_widths(np.diag([3., 1., 2., 1.]))
        moved = physical_sigmas(h)
        self.assertFalse(np.array_equal(moved, physical_sigmas(STOCK)))
        scheduler.set_timesteps(sigmas=moved[:-1].tolist(), device='cpu', mu=1.15)
        np.testing.assert_array_equal(scheduler.sigmas.numpy(), moved)
        np.testing.assert_array_equal(scheduler.timesteps.numpy(), moved[:-1]*1000)
        np.testing.assert_allclose(-np.diff(moved), h, atol=8e-8)
        with self.assertRaises(ValueError):
            physical_sigmas([.25]*3)


if __name__ == '__main__':
    unittest.main()
