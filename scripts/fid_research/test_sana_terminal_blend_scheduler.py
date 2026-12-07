from tempfile import TemporaryDirectory
import unittest

import torch
from diffusers import DPMSolverMultistepScheduler

from blackwell_quant.research.sana_terminal_blend import SanaTerminalBlendScheduler, blend_velocity
from test_sana_midpoint_scheduler import original


class TerminalBlend(unittest.TestCase):
    def test_closed_loop_matches_stock_with_only_final_velocity_replaced(self):
        for alpha in (0., -.5, .25, .5, 1.):
            base = original()
            deployed = SanaTerminalBlendScheduler.from_scheduler(base, alpha)
            for seed in (218, 708):
                rng = torch.Generator().manual_seed(seed)
                latent = torch.randn(1, 32, 3, 3, generator=rng)
                for solver in (deployed,base):
                    solver.set_timesteps(20)
                torch.testing.assert_close(deployed.sigmas, base.sigmas, rtol=0, atol=0)
                for i,t in enumerate(base.timesteps):
                    velocity = torch.randn(latent.shape, generator=rng)
                    expected = velocity
                    if i == 18:
                        previous = velocity.clone()
                    if i == 19:
                        expected = velocity + alpha * (previous - velocity)
                    want = base.step(expected,t,latent,return_dict=False)[0]
                    got = deployed.step(velocity,t,latent).prev_sample
                    torch.testing.assert_close(got, want, rtol=0, atol=0)
                    velocity.zero_()
                    latent = got
                self.assertIsNone(deployed._previous_velocity)

    def test_serialized_configuration_restores_fitted_alpha(self):
        solver = SanaTerminalBlendScheduler.from_scheduler(original(), .25)
        with TemporaryDirectory() as folder:
            solver.save_pretrained(folder)
            loaded = SanaTerminalBlendScheduler.from_pretrained(folder)
            self.assertEqual(loaded.config.terminal_blend_alpha,.25)
            loaded.set_timesteps(20)

    def test_reinitializing_an_interrupted_trajectory_clears_the_previous_flow(self):
        solver = SanaTerminalBlendScheduler.from_scheduler(original(), .5)
        solver.set_timesteps(20)
        solver.set_begin_index(18)
        flow = torch.ones((1, 32, 3, 3))
        solver.step(flow, solver.timesteps[18], flow)
        self.assertIsNotNone(solver._previous_velocity)
        solver.set_timesteps(20)
        self.assertIsNone(solver._previous_velocity)
        solver.set_begin_index(19)
        with self.assertRaisesRegex(ValueError,'preceding guided velocity'):
            solver.step(flow,solver.timesteps[19],flow)

    def test_rejects_unfitted_grid_and_invalid_alpha(self):
        for alpha in (-.51, 1.01, float('inf'),float('nan')):
            with self.assertRaises(ValueError):
                SanaTerminalBlendScheduler.from_scheduler(original(),alpha)
        bad = DPMSolverMultistepScheduler.from_config(dict(original().config, flow_shift=2.))
        with self.assertRaises(ValueError):
            SanaTerminalBlendScheduler.from_scheduler(bad,.25)
        solver = SanaTerminalBlendScheduler.from_scheduler(original(), .25)
        with self.assertRaises(ValueError):
            solver.set_timesteps(19)
        with self.assertRaises(ValueError):
            blend_velocity(torch.zeros(3),torch.zeros(1),.5)


if __name__ == '__main__':
    unittest.main()
