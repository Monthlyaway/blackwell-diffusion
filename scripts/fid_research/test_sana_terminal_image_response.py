import unittest

from diffusers import DPMSolverMultistepScheduler
import torch

import sana_terminal_image_response as response


class TerminalReplayTest(unittest.TestCase):
    def setUp(self):
        self.seed = 47
        self.scheduler = DPMSolverMultistepScheduler.from_pretrained(response.SCHEDULER, local_files_only=True)
        self.scheduler.set_timesteps(20)
        gen = torch.Generator().manual_seed(4081)
        raw = torch.randn((20,2,2,4,4), generator=gen).bfloat16()
        self.data = dict(native=raw, native_repeat=raw.clone(), teacher=raw.clone(),
                         timestep=self.scheduler.timesteps[:,None].repeat(1,2))
        self.data['native_repeat'][-1,0] += .25
        self.data['teacher'][-1,1] -= .5
        sample = torch.randn((1,2,4,4), generator=torch.Generator().manual_seed(self.seed))
        states = []
        for i,t in enumerate(self.scheduler.timesteps):
            states.append(sample[0].bfloat16())
            u,c = raw[i].float()
            sample = self.scheduler.step((u + 4.5*(c-u)).unsqueeze(0), t, sample, return_dict=False)[0]
        self.data['latent'] = torch.stack(states)
        self.stock_final = sample[0]

    def test_last_only_from_same_prefix(self):
        flows, latents, audit = response.replay(self.data,self.seed,3.75,self.scheduler)
        torch.testing.assert_close(latents['stock'],self.stock_final,atol=0,rtol=0)
        for arm in ('repeat','teacher','cfg_fd'):
            self.assertTrue(torch.any(flows[arm] != flows['stock']))
            torch.testing.assert_close(latents[arm]-latents['stock'],
                -audit['terminal_sigma'] * (flows[arm]-flows['stock']),atol=3e-6,rtol=1e-5)
        self.assertTrue(all(step == dict(unequal_fraction=0,relative_l2=0) for step in audit['steps']))

    def test_corrupted_input_is_rejected(self):
        self.data['latent'][11] += .125
        with self.assertRaisesRegex(ValueError,'step 12'):
            response.replay(self.data,self.seed,4.5,self.scheduler)

    def test_unconditional_coefficient_order(self):
        raw = torch.tensor([[.05859375],[-.09521484375]],dtype=torch.bfloat16)
        observed = response.guided(raw,4.5)
        u,c = raw.float()
        torch.testing.assert_close(observed,u+4.5*(c-u),atol=0,rtol=0)
        self.assertFalse(torch.equal(observed, (raw[0]+4.5*(raw[1]-raw[0])).float()))
