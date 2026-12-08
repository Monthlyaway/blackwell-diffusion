"""Check time ordering, realization matching and terminal input identity on synthetic guided trajectories."""
import unittest

from diffusers import DPMSolverMultistepScheduler
import torch

import sana_terminal_blend_render as render
import sana_terminal_image_response as source


class BlendReplayTest(unittest.TestCase):
    def setUp(self):
        self.seed = 421
        scheduler = DPMSolverMultistepScheduler.from_pretrained(source.SCHEDULER,local_files_only=True)
        scheduler.set_timesteps(20,device='cpu')
        gen = torch.Generator().manual_seed(505)
        native = torch.randn((20,2,2,3,3),generator=gen).bfloat16()
        repeat = native.clone()
        repeat[-2,0] += .5
        repeat[-1,1] -= .75
        self.data = dict(native=native,native_repeat=repeat,teacher=native.clone(),timestep=scheduler.timesteps[:,None].repeat(1,2))
        x = torch.randn((1,2,3,3),generator=torch.Generator().manual_seed(self.seed))
        states = []
        for i, t in enumerate(scheduler.timesteps):
            states.append(x[0].bfloat16())
            x = scheduler.step(source.guided(native[i],4.5).unsqueeze(0),t,x,return_dict=False)[0]
        self.data['latent'] = torch.stack(states)
        self.reference = x[0]
        self.log = dict(steps=[dict(unequal_fraction=0.,relative_l2=0.) for _ in states],terminal_sigma=float(scheduler.sigmas[-2]))

    def test_terminal_linear_blend_both_independently_observed_histories(self):
        x,scheduler = render.prefix(self.data,self.seed,self.log)
        for run in ('native','native_repeat'):
            u,c = self.data[run][-2:].float().unbind(1)
            previous,current = u+4.5*(c-u)
            for a in (0.,-.5,.25,1.):
                with self.subTest(run=run,a=a):
                    flow,latent = render.suffix(self.data,run,a,x,scheduler)
                    expect = current+a*(previous-current)
                    torch.testing.assert_close(flow,expect,atol=0,rtol=0)
                    torch.testing.assert_close(latent,x[0]-self.log['terminal_sigma']*expect,atol=2e-6,rtol=1e-6)
                    self.assertEqual(scheduler.step_index,19)
                    if run == 'native' and a == 0:
                        torch.testing.assert_close(latent,self.reference,atol=0,rtol=0)

    def test_changed_early_input_rejected(self):
        self.data['latent'][12] += .25
        with self.assertRaisesRegex(ValueError,'call 13'):
            render.prefix(self.data,self.seed,self.log)


if __name__ == '__main__':
    unittest.main()
