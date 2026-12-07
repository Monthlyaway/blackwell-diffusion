"""Ordinary CPU SANA pipeline, synthetic denoiser and the released 20-step DPM configuration."""
import json
import unittest
from unittest.mock import patch

from diffusers import DPMSolverMultistepScheduler
import torch

import sana_mjhq_channel_holdout_deploy as study
from test_sana_midpoint_image_deploy import TestPipe, local_generate


class HoldoutDeploymentTest(unittest.TestCase):
    def setUp(self):
        path = study.cfg.ROOT/'results/sana/terminal_blend_image_fid_v1/protocol.json'
        self.spec = json.loads(path.read_text())
        self.gains = [-.5, .25, .5, -.25]*8
        self.roles = {'stock': ('native', [0.]*32), 'channel': ('native', self.gains)}
        self.pipes = {'native': TestPipe()}
        self.deploy = study.Deployment(self.roles, self.spec, pipes=self.pipes)
        self.addCleanup(self.deploy.restore)
        local = patch.object(study.cfg.study, 'generate_one', local_generate)
        local.start()
        self.addCleanup(local.stop)

    def test_ordinary_and_unobserved_execution(self):
        outputs = {}
        stock_solver = self.pipes['native'].scheduler
        for arm in self.roles:
            self.deploy.activate(arm)
            outputs[arm] = self.deploy.image(arm, {})
            trace = self.deploy.trace
            self.assertEqual(trace, study.expected_trace(self.spec, self.roles[arm]))
            self.assertEqual(trace['unmodified_guided_calls'], 20 if arm == 'stock' else 19)
            self.assertEqual(trace['solver_orders'], [1]+[2]*18+[1])
            self.assertEqual(trace['denoiser_timesteps'], [[t,t] for t in self.spec['timesteps']])
            pipe = self.pipes['native']
            self.assertFalse(pipe.transformer._forward_hooks)
            with self.deploy.timing(), patch.object(pipe.transformer, 'register_forward_hook',
                                                    side_effect=AssertionError('Observed timed denoiser')):
                self.assertTrue(torch.equal(self.deploy.image(arm, {}), outputs[arm]))
                self.assertIsNone(self.deploy.trace)
        self.assertFalse(torch.equal(outputs['stock'], outputs['channel']))
        self.deploy.restore()
        self.assertIs(self.pipes['native'].scheduler, stock_solver)
        self.assertIs(type(stock_solver), DPMSolverMultistepScheduler)

    def test_channel_latent_matches_independent_terminal_update(self):
        self.deploy.activate('stock')
        pipe = self.pipes['native']
        step = pipe.scheduler.step
        pairs = []
        def capture(flow, timestep, sample, **kwargs):
            pairs.append((flow.clone(), sample.clone()))
            return step(flow, timestep, sample, **kwargs)
        with patch.object(pipe.scheduler, 'step', capture):
            self.deploy.image('stock', {})
        self.deploy.activate('channel')
        adjusted = self.deploy.image('channel', {})
        current, x = pairs[-1]
        previous = pairs[-2][0]
        expected = x - self.spec['sigmas'][-2]*(current + current.new_tensor(self.gains).view(1,32,1,1)*(previous-current))
        torch.testing.assert_close(adjusted, expected, atol=2e-6, rtol=1e-6)

    def test_invalid_or_changed_gain_identity(self):
        for values in ([.5]*31, [True]*32, [float('nan')]*32, [.75]*32):
            with self.assertRaisesRegex(ValueError, '32 finite'):
                study.expected_trace(self.spec, ('native', values))
        self.gains[:] = [0.]*32
        self.deploy.activate('channel')
        self.assertNotEqual(self.deploy.expected['channel']['gains'], self.gains)
        solver = self.pipes['native'].scheduler
        solver.register_to_config(terminal_channel_gains=tuple(self.gains))
        with self.assertRaisesRegex(ValueError, 'configuration or gains'):
            self.deploy.image('channel', {})
        self.assertIsNone(self.deploy.trace)

    def test_wrong_channel_arithmetic_and_cloned_prefix_are_rejected(self):
        self.deploy.activate('channel')
        solver = self.pipes['native'].scheduler
        solver._gain_tensor = torch.tensor(self.gains).roll(1).view(1,32,1,1)
        with self.assertRaisesRegex(ValueError, 'elementwise terminal velocity'):
            self.deploy.image('channel', {})
        self.assertFalse(self.pipes['native'].transformer._forward_hooks)
        original = solver.step
        def clone(flow, *args, **kwargs):
            return original(flow.clone(), *args, **kwargs)
        with patch.object(solver, 'step', clone), self.assertRaisesRegex(ValueError, 'prefix velocity'):
            self.deploy.image('channel', {})
        def mutate(flow, *args, **kwargs):
            flow.add_(1.)
            return original(flow, *args, **kwargs)
        with patch.object(solver, 'step', mutate), self.assertRaisesRegex(ValueError, 'in place'):
            self.deploy.image('channel', {})
        self.assertIsNone(self.deploy.trace)

    def test_solver_config_and_bf16_role(self):
        pipe = TestPipe()
        roles = {'teacher':('bf16', tuple(self.gains))}
        deployment = study.Deployment(roles, self.spec, pipes={'bf16':pipe})
        try:
            deployment.activate('teacher')
            deployment.image('teacher', {})
            self.assertEqual(deployment.trace['transformer_sha256'], self.spec['bf16_transformer']['weights_sha256'])
        finally:
            deployment.restore()
        pipe.scheduler.register_to_config(euler_at_final=True)
        with self.assertRaisesRegex(ValueError, 'resident SANA scheduler'):
            study.Deployment(roles, self.spec, pipes={'bf16':pipe})


if __name__ == '__main__':
    unittest.main()
