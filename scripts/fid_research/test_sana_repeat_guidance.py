"""CPU oracles for guided-increment calibration under independent repeated calls."""
from itertools import product
import unittest

import numpy as np
import torch

import sana_repeat_guidance as study


def paired_repeats():
    # Enumerate the Cartesian product of repeat signs for every clean example.
    signs = np.array(list(product((-1., 1.), repeat=4)))
    true_d = np.repeat([[.5, -2.], [1.5, -3.], [.25, -1.]], len(signs), axis=0)
    true_d = np.stack([true_d, true_d[:, ::-1] + [2., -.5]])
    true_u = .3 * true_d + np.array([-.5, 1.])
    eta0, xi0, eta1, xi1 = np.tile(signs, (3, 1)).T
    scales = np.array([[[.4, 1.2]], [[1.5, .3]]])
    signed_coupling = np.array([[[.75, -.5]], [[-1., 1.2]]])

    def observed(eta, xi):
        delta_noise = scales * eta[None, :, None]
        anchor_noise = signed_coupling * delta_noise + .2 * xi[None, :, None]
        return true_u + anchor_noise, true_d + delta_noise

    return *observed(eta0, xi0), *observed(eta1, xi1), true_u, true_d, scales, signed_coupling


class RepeatGuidance(unittest.TestCase):
    def test_repeat_differences_recover_branch_noise_even_with_nonzero_means(self):
        u0, d0, u1, d1, _, d, scales, coupling = paired_repeats()
        moments = study.repeat_moments(u0, d0, u1, d1)
        expected = {
            'power_d': np.square(d).mean(axis=1) + scales[:, 0] ** 2,
            'noise_d': scales[:, 0] ** 2,
            'noise_ud': (coupling * scales ** 2)[:, 0],
            'noise_u': ((coupling * scales) ** 2 + .2 ** 2)[:, 0],
            'noise_c': (((1. + coupling) * scales) ** 2 + .2 ** 2)[:, 0],
        }
        reversed_moments = study.repeat_moments(u1, d1, u0, d0)
        for key, target in expected.items():
            with self.subTest(key=key):
                np.testing.assert_allclose(moments[key], target, atol=1e-12)
                np.testing.assert_allclose(moments[key], reversed_moments[key], atol=1e-12)
        centered_power = (d0.var(axis=1) + d1.var(axis=1)) / 2
        self.assertGreater(float(np.max(abs(moments['power_d'] - centered_power))), 1.)

    def test_channel_and_tied_solutions_minimize_actual_clean_target_risk(self):
        u0, d0, u1, d1, u, d, _, _ = paired_repeats()
        moments = study.repeat_moments(u0, d0, u1, d1)
        gains = study.fit_gain(moments)
        tied = study.fit_gain(moments, tied=True)
        target = u + 4.5 * d
        self.assertEqual(gains.shape, (2, 2))
        self.assertEqual(tied.shape, (2, 1))
        candidates = np.linspace(2.25, 6.75, 9001)
        step_size = candidates[1] - candidates[0]
        for step in range(2):
            # Score all legal gains against noiseless guided velocities, independently of the moment formulas.
            errors = []
            for anchor, increment in ((u0, d0), (u1, d1)):
                pred = anchor[step] + candidates[:, None, None] * increment[step]
                errors.append(np.square(pred - target[step]).mean(axis=1))
            risk = .5 * (errors[0] + errors[1])
            np.testing.assert_allclose(gains[step], candidates[risk.argmin(axis=0)], atol=step_size * .501)
            self.assertAlmostEqual(tied[step, 0], candidates[risk.mean(axis=1).argmin()], delta=step_size * .501)
        self.assertGreater(float(np.max(abs(tied[:, 0] - gains.mean(axis=1)))), .01)

    def test_ratio_constraints_apply_after_correlated_anchor_noise(self):
        # Exact finite population with two independent repeat signs and a null conditional channel.
        s0, s1 = np.array(list(product((-1., 1.), repeat=2))).T
        sigma = np.array([1., 1., 0.])
        anchor_coupling = np.array([20., -30., 1.])
        signal = np.array([1., 1., 0.])
        u0, u1 = [s[None, :, None] * sigma * anchor_coupling for s in (s0, s1)]
        d0, d1 = [signal + s[None, :, None] * sigma for s in (s0, s1)]
        moments = study.repeat_moments(u0, d0, u1, d1)
        np.testing.assert_equal(study.fit_gain(moments), [[2.25, 6.75, 4.5]])
        all_zero = {k: np.zeros_like(v) for k, v in moments.items()}
        np.testing.assert_equal(study.fit_gain(all_zero, tied=True), [[4.5]])
        no_noise = study.repeat_moments(u0, d0, u0, d0)
        np.testing.assert_equal(study.fit_gain(no_noise), [[4.5, 4.5, 4.5]])

    def test_shared_systematic_error_is_invisible_to_repeat_differences(self):
        u0, d0, u1, d1, *_ = paired_repeats()
        original = study.repeat_moments(u0, d0, u1, d1)
        shared_u = np.array([[[2., -1.]]])
        shared_d = np.array([[[.75, 1.5]]])
        biased = study.repeat_moments(u0 + shared_u, d0 + shared_d, u1 + shared_u, d1 + shared_d)
        for key in ('noise_d', 'noise_ud', 'noise_u', 'noise_c'):
            np.testing.assert_allclose(original[key], biased[key], atol=1e-12)
        self.assertGreater(np.max(abs(original['power_d'] - biased['power_d'])), 1.)

    def test_guidance_broadcast_preserves_unconditional_anchor(self):
        u = (torch.arange(24, dtype=torch.float32).reshape(2, 4, 3) - 11.25) / 7.
        d = torch.tensor([.26, -.34, .08], dtype=torch.float32) + u.square()
        gains = np.array([[3.125, 4.3, 6.75], [2.25, 3.777, 5.0]])
        for gain in (gains, gains[:, 0], gains[:, :1]):
            expected = torch.empty_like(u)
            for step, point, channel in product(range(2), range(4), range(3)):
                value = gain[step] if gain.ndim == 1 else gain[step, min(channel, gain.shape[1] - 1)]
                expected[step, point, channel] = u[step, point, channel] + float(value) * d[step, point, channel]
            prediction = study.guided(u, d, gain)
            self.assertEqual(prediction.dtype, torch.float32)
            self.assertTrue(torch.equal(prediction, expected))
        self.assertTrue(torch.equal(study.guided(u, torch.zeros_like(d), gains), u))


if __name__ == '__main__':
    unittest.main()
