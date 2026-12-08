"""Compare every deployed history coefficient with two independent Diffusers solvers."""
from tempfile import TemporaryDirectory
import unittest

from diffusers import DPMSolverMultistepScheduler
import torch

from blackwell_quant.research.sana_midpoint import SanaDampedMidpointScheduler


def original(order=2):
    return DPMSolverMultistepScheduler(
        solver_order=order, algorithm_type="dpmsolver++", solver_type="midpoint",
        prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=3.0,
        final_sigmas_type="zero", lower_order_final=True,
    )


class MidpointDeployment(unittest.TestCase):
    def compare_steps(self, weights):
        base = original()
        first = original(order=1)
        deployed = SanaDampedMidpointScheduler.from_scheduler(base, weights)
        for seed in [15, 28]:
            generator = torch.Generator().manual_seed(seed)
            sample = torch.randn((1, 32, 8, 8), generator=generator)
            for solver in (base, first, deployed):
                solver.set_timesteps(20, device="cpu")
            self.assertTrue(torch.equal(base.timesteps, deployed.timesteps))
            self.assertTrue(torch.equal(base.sigmas, deployed.sigmas))
            for k, timestep in zip(weights, deployed.timesteps, strict=True):
                flow = torch.randn(sample.shape, generator=generator)
                standard = base.step(flow, timestep, sample).prev_sample
                low = first.step(flow, timestep, sample).prev_sample
                candidate = deployed.step(flow, timestep, sample).prev_sample
                if k in (0.0, 1.0):
                    self.assertTrue(torch.equal(candidate, standard if k else low))
                else:
                    torch.testing.assert_close(candidate, torch.lerp(low, standard, k), rtol=0, atol=1e-6)
                # Use the candidate's closed-loop latent as the next input to every solver.
                sample = candidate

    def test_unit_schedule(self):
        self.compare_steps([1.0] * 20)

    def test_fractional_weights_and_independent_first_order(self):
        self.compare_steps([1.0] + [0.0, 0.125, 1.0, 0.75, 0.375, 0.0] * 3 + [1.0])

    def test_saved_scheduler_keeps_the_fitted_coefficients(self):
        weights = [1.0, 0.875] + [0.25] * 17 + [1.0]
        solver = SanaDampedMidpointScheduler.from_scheduler(original(), weights)
        with TemporaryDirectory() as folder:
            solver.save_pretrained(folder)
            loaded = SanaDampedMidpointScheduler.from_pretrained(folder)
        self.assertEqual(list(loaded.damping), weights)
        loaded.set_timesteps(20)

    def test_reject_unfitted_grid_or_invalid_weight(self):
        weights = [1.0] * 20
        solver = SanaDampedMidpointScheduler.from_scheduler(original(), weights)
        with self.assertRaises(ValueError):
            solver.set_timesteps(19)
        for i, value in [(0, 0.0), (18, float("nan")), (5, 1.5), (19, 0.2)]:
            with self.subTest(i=i), self.assertRaises(ValueError):
                SanaDampedMidpointScheduler.from_scheduler(original(), weights[:i] + [value] + weights[i + 1:])
