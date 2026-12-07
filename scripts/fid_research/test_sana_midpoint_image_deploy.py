"""Exercise real Diffusers CFG and scheduler dispatch with a small CPU denoiser."""
import json
import unittest
from unittest.mock import patch

import torch
from diffusers import DPMSolverMultistepScheduler

import sana_midpoint_image_deploy as midpoint
from test_sana_cfg_image_fid import SmallPipe


class TestPipe(SmallPipe):
    def prepare_latents(self, b, c, h, w, dtype, device, generator, latents):
        return torch.linspace(-1., 1., c * 32 * 32).reshape(b, c, 32, 32)


def local_generate(deployment, model, row, resolution, steps):
    texts = torch.tensor([[[.1875]]])
    mask = torch.ones(1, 1, dtype=torch.long)
    return deployment(prompt_embeds=texts, negative_prompt_embeds=-texts, prompt_attention_mask=mask,
                      negative_prompt_attention_mask=mask, guidance_scale=4.5, height=resolution, width=resolution,
                      num_inference_steps=steps, use_resolution_binning=False, output_type='latent', return_dict=False)[0]


class TestMidpointDeployment(unittest.TestCase):
    def setUp(self):
        root = midpoint.cfg.ROOT / 'results/sana/midpoint_history_fd_v1'
        design = json.loads((root / 'design.json').read_text())
        self.schedules = json.loads((root / 'fit.json').read_text())['schedules']
        self.spec = dict(timesteps=design['timesteps'], sigmas=design['sigmas'], schedules=self.schedules,
                         stock_transformer=design['quantized_checkpoint'], bf16_transformer=design['teacher'])
        self.roles = {b+'_'+s: (b, s) for b in ('native', 'bf16') for s in ('stock', 'fd', 'mse')}
        self.pipes = {b: TestPipe() for b in ('native', 'bf16')}
        self.deploy = midpoint.Deployment(self.roles, self.schedules, self.spec, pipes=self.pipes)
        self.generator = patch.object(midpoint.cfg.study, 'generate_one', local_generate)
        self.generator.start()
        self.addCleanup(self.generator.stop)

    def tearDown(self):
        self.deploy.restore()

    def test_production_decisions_and_clean_clock_agree_for_all_schedules(self):
        for arm, role in self.roles.items():
            with self.subTest(arm=arm):
                self.deploy.activate(arm)
                result = self.deploy.image(arm, {})
                self.assertEqual(self.deploy.trace, midpoint.expected_trace(self.spec, role))
                self.assertEqual(len(self.deploy.trace['history_indices']), 18)
                if role[1] == 'stock':
                    self.assertIs(type(self.pipes[role[0]].scheduler), DPMSolverMultistepScheduler)
                pipe = self.pipes[role[0]]
                self.assertFalse(pipe.transformer._forward_pre_hooks)
                with self.deploy.timing():
                    self.assertTrue(torch.equal(self.deploy.image(arm, {}), result))
                    self.assertIsNone(self.deploy.trace)
        self.deploy.restore()
        for backend, p in self.pipes.items():
            self.assertIs(p.scheduler, self.deploy.original[backend])
            self.assertFalse(p.transformer._forward_pre_hooks)

    def test_wrong_history_timestep_or_physical_transformer_is_rejected(self):
        role = 'native_mse'
        self.deploy.activate(role)
        scheduler = self.pipes['native'].scheduler
        damping = list(scheduler.damping)
        damping[11] = .125
        scheduler.register_to_config(midpoint_damping=tuple(damping))
        with self.assertRaisesRegex(ValueError, 'damping differs'):
            self.deploy.image(role, {})
        self.assertIsNone(self.deploy.trace)
        self.assertFalse(self.pipes['native'].transformer._forward_pre_hooks)
        self.deploy.activate('native_stock')
        self.pipes['native'].transformer.config.timestep_scale = .5
        try:
            with self.assertRaisesRegex(ValueError, 'grid'):
                self.deploy.image('native_stock', {})
        finally:
            self.pipes['native'].transformer.config.timestep_scale = 1.
        actual = self.pipes['native'].transformer
        try:
            self.pipes['native'].transformer = self.pipes['bf16'].transformer
            with self.assertRaisesRegex(ValueError, 'transformer'):
                self.deploy.activate('native_stock')
        finally:
            self.pipes['native'].transformer = actual


if __name__ == '__main__':
    unittest.main()
