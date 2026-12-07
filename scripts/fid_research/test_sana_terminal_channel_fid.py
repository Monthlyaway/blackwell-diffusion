import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from sana_terminal_channel_fid import FloatConvolutionBackward, channel_derivative, decode, scalar, source, updated


class ChannelCalibrationTest(unittest.TestCase):
    @staticmethod
    def terminal_state():
        rng = torch.Generator().manual_seed(78)
        scheduler = source.DPMSolverMultistepScheduler.from_pretrained(source.SCHEDULER, local_files_only=True)
        scheduler.set_timesteps(20, device="cpu")
        raw = torch.randn(20, 2, 32, 3, 7, generator=rng).bfloat16()
        x = torch.randn(1, 32, 3, 7, generator=rng)
        for timestep, branches in zip(scheduler.timesteps[:-1], raw[:-1], strict=True):
            flow = source.guided(branches, 4.5)
            x = scheduler.step(flow[None], timestep, x, return_dict=False)[0]
        current = source.guided(raw[-1], 4.5)
        diff = source.guided(raw[-2], 4.5) - current
        return (x, scheduler, current, diff, None, None), {"native": raw}

    def test_channel_slopes_with_real_terminal_scheduler(self):
        state, _ = self.terminal_state()
        x, solver, current, diff, _, _ = state
        self.assertEqual(solver.step_index, 19)
        self.assertEqual(float(solver.sigmas[-1]), 0.0)
        sigma = float(solver.sigmas[-2])
        coef = torch.linspace(-0.4, 0.7, 32, requires_grad=True)
        terminal = updated(state, coef)
        expected = x[0] - sigma*(current + coef[:, None, None]*diff)
        torch.testing.assert_close(terminal[0], expected, atol=2e-6, rtol=1e-6)
        dz = torch.randn(32, 3, 7, generator=torch.Generator().manual_seed(43))
        slopes = channel_derivative(dz, diff, sigma)
        auto, = torch.autograd.grad(terminal, coef, grad_outputs=dz[None])
        torch.testing.assert_close(auto.double(), slopes, rtol=2e-6, atol=2e-6)

        # Perturb the production scheduler itself along three nonscalar directions.
        # Pair in FP64 after the scheduler's required FP32 arithmetic.
        step = 0.05
        rng = torch.Generator().manual_seed(9)
        for direction in torch.randn(3, 32, generator=rng):
            plus = updated(state, coef.detach() + step*direction)
            minus = updated(state, coef.detach() - step*direction)
            fd = ((plus.double() - minus.double()) * dz).sum() / (2*step)
            torch.testing.assert_close(fd, slopes @ direction.double(), rtol=1e-5, atol=3e-5)
        self.assertEqual(solver.step_index, 19)

    def test_channel_broadcast_matches_scalar_replay_and_stock(self):
        state, data = self.terminal_state()
        x, solver = state[:2]
        gains = torch.linspace(-0.5, 1, 32)
        channel_output = updated(state, gains)[0]
        for index, gain in enumerate(gains.tolist()):
            _, scalar_output = scalar.render.suffix(data, "native", gain, x, solver)
            torch.testing.assert_close(channel_output[index], scalar_output[index], atol=0, rtol=0)
        for coefficient in (0., -0.5, 1.):
            _, scalar_output = scalar.render.suffix(data, "native", coefficient, x, solver)
            torch.testing.assert_close(updated(state, torch.full((32,), coefficient))[0], scalar_output, atol=0, rtol=0)

    def test_bf16_rounding_before_scale_and_decoder_layout(self):
        class CaptureInput:
            config = SimpleNamespace(scaling_factor=0.41407)

            def decode(self, tensor, *, return_dict):
                self.seen = tensor
                self.return_dict = return_dict
                return (tensor[:, :3],)

        z = torch.linspace(-2.31, 2.19, 2*32*3*7).reshape(2, 32, 3, 7)
        model = CaptureInput()
        rgb = decode(model, z)
        self.assertIs(model.return_dict, False)
        self.assertEqual(model.seen.dtype, torch.bfloat16)
        self.assertTrue(model.seen.is_contiguous(memory_format=torch.channels_last))
        self.assertFalse(model.seen.is_contiguous())
        expected = (z.bfloat16().float() / model.config.scaling_factor).bfloat16()
        late_round = (z / model.config.scaling_factor).bfloat16()
        self.assertGreater((expected != late_round).count_nonzero().item(), 0)
        torch.testing.assert_close(model.seen, expected, atol=0, rtol=0)
        torch.testing.assert_close(rgb, expected[:, :3], atol=0, rtol=0)

    def test_channel_gradient_matches_terminal_solver_differentiation(self):
        rng = torch.Generator().manual_seed(112)
        previous, current, state, dz = torch.randn((4,5,3,7), generator=rng, dtype=torch.float64)
        a = torch.zeros(5, dtype=torch.float64, requires_grad=True)
        terminal = state - 0.125 * (current + a[:,None,None]*(previous-current))
        direct, = torch.autograd.grad(terminal, a, grad_outputs=dz)
        torch.testing.assert_close(channel_derivative(dz,previous-current,0.125), direct)

    def test_cpu_bf16_forward_with_float_input_adjoint(self):
        rng = torch.Generator().manual_seed(591)
        x = torch.randn(1,4,8,8, generator=rng).bfloat16().requires_grad_()
        w = torch.randn(6,2,3,3, generator=rng).bfloat16()
        y = F.conv2d(x, w, padding=1, groups=2)
        dy = torch.randn(y.shape, generator=rng).bfloat16()
        with FloatConvolutionBackward():
            actual, = torch.autograd.grad(y, x, grad_outputs=dy)
        xf = x.detach().float().requires_grad_()
        yf = F.conv2d(xf, w.float(), padding=1, groups=2)
        expected, = torch.autograd.grad(yf, xf, grad_outputs=dy.float())
        torch.testing.assert_close(actual, expected.bfloat16(), atol=0, rtol=0)

    def test_grouped_strided_convolution_adjoint_by_explicit_sums(self):
        rng = torch.Generator().manual_seed(543)
        def field(shape):
            return (torch.randint(-13, 14, shape, generator=rng).float() / 8).bfloat16().requires_grad_()

        x, w, b = field((1, 4, 5, 4)), field((4, 2, 2, 3)), field((4,))
        y = F.conv2d(x, w, b, stride=(2, 1), padding=(1, 0), groups=2)
        dy = field(y.shape).detach()
        with FloatConvolutionBackward():
            actual = torch.autograd.grad(y, (x, w, b), grad_outputs=dy)

        image, kernel, grad = [v.detach().double().numpy() for v in (x, w, dy)]
        dx, dw, db = np.zeros_like(image), np.zeros_like(kernel), np.zeros(4)
        for oc in range(4):
            ic_start = 2 * (oc // 2)
            for oh in range(grad.shape[2]):
                for ow in range(grad.shape[3]):
                    slope = grad[0, oc, oh, ow]
                    db[oc] += slope
                    for kh in range(2):
                        ih = 2*oh - 1 + kh
                        if not 0 <= ih < image.shape[2]:
                            continue
                        patch = np.s_[0, ic_start:ic_start+2, ih, ow:ow+3]
                        dw[oc, :, kh, :] += slope * image[patch]
                        dx[patch] += slope * kernel[oc, :, kh, :]
        for result, expected in zip(actual, (dx, dw, db), strict=True):
            torch.testing.assert_close(result, torch.from_numpy(expected).bfloat16(), atol=0, rtol=0)
