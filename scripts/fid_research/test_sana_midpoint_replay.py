import unittest

import torch

from sana_midpoint_replay import coefficients, first_and_history, scheduler


class MidpointReplayTest(unittest.TestCase):
    def test_every_endpoint_and_isolated_history(self):
        diffusion = scheduler()
        rng = torch.Generator().manual_seed(91)
        sample = torch.randn((1, 32, 2, 2), generator=rng)
        for i, step in enumerate(diffusion.timesteps):
            velocity = torch.randn(sample.shape, generator=rng)
            x0 = sample - diffusion.sigmas[i] * velocity
            previous_x0 = diffusion.model_outputs[-1]
            c = coefficients(diffusion.sigmas, i)
            first, history = first_and_history(sample, previous_x0, x0, c)
            if i == 0:
                diffusion._init_step_index(step)
            self.assertTrue(torch.equal(first, diffusion.dpm_solver_first_order_update(x0, sample=sample)))
            midpoint = diffusion.step(velocity, step, sample, return_dict=False)[0]
            self.assertTrue(torch.equal(first + history, midpoint))
            if i in (0, 19):
                self.assertTrue(torch.equal(first, midpoint))
            else:
                self.assertGreater(float(history.norm()), 0)
                torch.testing.assert_close(first + .25 * history, .75 * first + .25 * midpoint,
                                           rtol=2e-6, atol=4e-7)
                _, constant = first_and_history(sample, x0, x0, c)
                self.assertEqual(float(constant.norm()), 0.)
            sample = midpoint


if __name__ == "__main__":
    unittest.main()
