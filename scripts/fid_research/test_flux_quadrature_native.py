"""CPU regressions for real Diffusers Euler arithmetic and portable zero-sum endpoint changes."""
import inspect
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline
import numpy as np
from PIL import Image
import torch

import flux_quadrature_driver as driver
from flux_quadrature_native import (TerminalQuadratureScheduler, add_contrast, from_history,
                                    learn_geometry, tensor_sha, trajectory_stats)
from flux_quadrature_protocol import SHARED, read

class NativeQuadrature(unittest.TestCase):
    def test_constant_velocity_and_grid_geometry(self):
        v = torch.randn(11,5).bfloat16()
        stock = torch.randn_like(v)
        self.assertTrue(torch.equal(add_contrast(stock,[v]*4,[.2,-.1,.04,-.14]),stock))
        self.assertIs(add_contrast(stock,[v]*4,[0.]*4),stock)
        with self.assertRaisesRegex(ValueError,'zero-sum'):
            add_contrast(stock,[v]*4,[.05]*4)
        vv = torch.randn(4,11,5,generator=torch.Generator().manual_seed(5)).bfloat16()
        stats = [trajectory_stats(vv,stock), trajectory_stats(vv*2,stock)]
        geo = learn_geometry(stats)
        c = geo['coefficients']
        self.assertAlmostEqual(sum(c),0,14)
        self.assertLessEqual(sum(map(abs,c)),.5+1e-12)
        for bank,ratio in zip([vv,vv*2],geo['training_relative_rms'],strict=True):
            real = sum(w*v.double() for v,w in zip(bank,c,strict=True))
            self.assertAlmostEqual(float(real.norm()/stock.double().norm()),ratio,12)
        self.assertLessEqual(max(geo['training_relative_rms']),.04+1e-12)

    def test_stock_replay_reset_and_ephemeral_history(self):
        base = FlowMatchEulerDiscreteScheduler()
        alt = TerminalQuadratureScheduler.from_config(base.config)
        self.assertIn('sigmas',inspect.signature(alt.set_timesteps).parameters)
        coeff = [-.04,.06,-.05,.03]
        alt.configure(coeff)
        rng = torch.Generator().manual_seed(11)
        for restart in range(2):
            init = torch.randn(2,32,generator=rng).bfloat16()
            stock = corrected = init
            base.set_timesteps(sigmas=[1.,.75,.5,.25],device='cpu')
            alt.set_timesteps(sigmas=[1.,.75,.5,.25],device='cpu')
            history, hashes = [], []
            for i,t in enumerate(alt.timesteps):
                v = torch.randn(2,32,generator=rng).bfloat16()
                history.append(v.clone())
                stock = base.step(v,t,stock,return_dict=False)[0]
                corrected = alt.step(v,t,corrected).prev_sample
                hashes.append(tensor_sha(stock))
                want = add_contrast(stock,history,coeff) if i==3 else stock
                self.assertTrue(torch.equal(corrected,want))
                v.zero_()
            self.assertEqual(alt._previous,[])
            self.assertTrue(torch.equal(from_history(base.config,init,history,hashes),stock))
            with self.assertRaisesRegex(ValueError,'Replayed stock prefix'):
                from_history(base.config,init,history,['wrong',*hashes[1:]])

    def test_four_real_euler_steps_and_signed_public_noise_in_capture(self):
        r = read(SHARED/'train_manifest.json')[0]
        pipeline = SimpleNamespace(vae_scale_factor=8,_prepare_latent_image_ids=FluxPipeline._prepare_latent_image_ids,
                                   _pack_latents=FluxPipeline._pack_latents)
        def prepare():
            return FluxPipeline.prepare_latents(pipeline,1,16,1024,1024,torch.bfloat16,torch.device('cpu'),
                                                torch.Generator('cpu').manual_seed(r['seed']))
        class Denoiser(torch.nn.Module):
            def forward(self,x):
                return (x*.5,)
        pipeline.prepare_latents = prepare
        pipeline.scheduler = FlowMatchEulerDiscreteScheduler()
        pipeline.transformer = Denoiser()
        def generation(pipe,_):
            x,_ = pipe.prepare_latents()
            pipe.scheduler.set_timesteps(sigmas=[1.,.75,.5,.25],device='cpu')
            for t in pipe.scheduler.timesteps:
                x = pipe.scheduler.step(pipe.transformer(x)[0],t,x,return_dict=False)[0]
            return Image.new('RGB',(1,1))
        with patch.object(driver.public,'image',side_effect=generation):
            data,_ = driver.observe(pipeline,r,read(SHARED/'official_noise.json')['rows'][0])
        self.assertEqual(data['velocity'].shape,(4,1,4096,64))
        actual = from_history(pipeline.scheduler.config,data['initial'],data['velocity'],data['post'])
        self.assertTrue(torch.equal(actual,data['stock']))

    def test_principal_direction_and_orientation(self):
        temporal = torch.tensor([1.,-2.,4.,-3.],dtype=torch.float64)
        x = torch.randn(8,40,generator=torch.Generator().manual_seed(8)).bfloat16()
        v = torch.stack([(s*x.double()).bfloat16() for s in temporal])
        g = learn_geometry([trajectory_stats(v,x)])
        self.assertGreater(np.dot(g['unit_direction'],temporal.numpy()/float(temporal.norm())),.9999)
        self.assertGreater(g['explained_fraction'],.9999)

if __name__ == '__main__':
    unittest.main()
