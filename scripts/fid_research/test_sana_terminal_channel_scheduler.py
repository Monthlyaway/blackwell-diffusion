from tempfile import TemporaryDirectory
import unittest

import torch

from blackwell_quant.research.sana_terminal_channel import SanaTerminalChannelScheduler
from test_sana_midpoint_scheduler import original


class ChannelSchedulerTest(unittest.TestCase):
    def test_serialized_per_channel_policy_and_stock_match(self):
        gains = [0., -.5, .25, -.25]*8
        solver = SanaTerminalChannelScheduler.from_scheduler(original(), gains)
        with TemporaryDirectory() as folder:
            solver.save_pretrained(folder)
            loaded = SanaTerminalChannelScheduler.from_pretrained(folder)
        self.assertEqual(list(loaded.config.terminal_channel_gains), gains)
        for dtype in (torch.float32, torch.float64):
            reference = original()
            loaded.set_timesteps(20)
            reference.set_timesteps(20)
            rng = torch.Generator().manual_seed(93)
            latent = torch.randn(2, 32, 3, 7, generator=rng, dtype=dtype)
            for i,t in enumerate(reference.timesteps):
                v = torch.randn(latent.shape, generator=rng, dtype=dtype)
                expected = v
                if i == 18:
                    previous = v.clone()
                if i == 19:
                    expected = v + v.new_tensor(gains)[None,:,None,None]*(previous-v)
                want = reference.step(expected,t,latent).prev_sample
                got = loaded.step(v,t,latent,return_dict=False)[0]
                self.assertTrue(torch.equal(got.view(torch.uint8), want.view(torch.uint8)))
                v.zero_()
                latent = got
            self.assertIsNone(loaded._previous_velocity)

    def test_zero_and_reset_after_interruption(self):
        v = torch.ones(1,32,2,3)
        for a in (0.,.5):
            solver = SanaTerminalChannelScheduler.from_scheduler(original(), [a]*32)
            solver.set_timesteps(20)
            solver.set_begin_index(18)
            solver.step(v, solver.timesteps[18], v)
            self.assertEqual(solver._previous_velocity is None, a == 0)
            solver.set_timesteps(20)
            self.assertIsNone(solver._previous_velocity)
            solver.set_begin_index(19)
            if a:
                with self.assertRaisesRegex(ValueError,'preceding guided velocity'):
                    solver.step(v, solver.timesteps[-1], v)
            else:
                reference = original()
                reference.set_timesteps(20)
                reference.set_begin_index(19)
                want = reference.step(v, reference.timesteps[-1], v).prev_sample
                self.assertTrue(torch.equal(solver.step(v, solver.timesteps[-1], v).prev_sample, want))
                self.assertIsNone(solver._gain_tensor)

    def test_gains_and_grid_validation(self):
        for gains in (None, .5, [0.]*31, [[0.]*32], [True]*32, [float('nan')]*32,
                      [float('inf')]*32, [.50000000001]*32, [complex(.25)]*32):
            with self.subTest(gains=gains), self.assertRaises(ValueError):
                SanaTerminalChannelScheduler.from_scheduler(original(), gains)
        with self.assertRaises(ValueError):
            SanaTerminalChannelScheduler.from_scheduler(original(order=1), [0.]*32)
        solver = SanaTerminalChannelScheduler.from_scheduler(original(), [0.]*32)
        with self.assertRaisesRegex(ValueError,'20-step'):
            solver.set_timesteps(19)


if __name__ == '__main__':
    unittest.main()
