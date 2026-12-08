"""Exercisable CPU checks for hidden-space rank one and terminal latent-offset fitting/deployment."""
import unittest

import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler

from sana_hidden_rank_axis import axis
from sana_hidden_rank_diagnostics import hidden_nullspace, rank_one, ROOT
from sana_offset_gradients import l2_step, scale_radius
from sana_offset_mjhq import ordinary_offset, shifted
from sana_offset_confirm import paired


class HiddenRankTest(unittest.TestCase):
    def test_nullspace_and_reduced_rank(self):
        rng=np.random.default_rng(94)
        h=rng.normal(size=(60,7))
        basis=np.linalg.qr(rng.normal(size=(7,2)))[0]
        x=hidden_nullspace(h,basis)
        u,center,scale,share=axis(h,basis)
        self.assertLess(np.linalg.norm(x@basis),1e-10)
        self.assertLess(np.linalg.norm(u@basis),1e-10)
        self.assertGreater(share,0.)
        self.assertAlmostEqual(np.std((h@u-center)/scale),1.,places=10)
        y=np.outer(x@u,[1.,2.,-3.])
        w,fraction=rank_one(x,y)
        self.assertEqual(np.linalg.matrix_rank(w,tol=1e-10),1)
        self.assertAlmostEqual(fraction,1.,places=10)
        self.assertLess(np.mean((x@w.T-y)**2),.01*np.mean(y**2))

    def test_radius_and_minimizing_step(self):
        y=np.ones((3,32,4,4))*2
        x=np.zeros_like(y)
        self.assertAlmostEqual(scale_radius(x,x,y)['radius'],2.)
        self.assertAlmostEqual(scale_radius(x,2*y,y)['radius'],0.)
        g=np.arange(1,33)
        v=l2_step(g,.13)
        self.assertAlmostEqual(np.mean(v*v)**.5,.13)
        self.assertLess(v@g,0)
        self.assertTrue(np.array_equal(l2_step(np.zeros(32),.3),np.zeros(32)))

    def test_offset_is_constant_in_space_and_differentiable(self):
        z=torch.zeros((1,32,32,32),dtype=torch.float32)
        b=torch.arange(32,dtype=torch.float32).requires_grad_()
        updated=shifted(z,b,.1)
        self.assertTrue(torch.equal(updated[0,:,0,1],updated[0,:,-1,-1]))
        self.assertTrue(torch.equal(updated[0,:,0,1],-.1*b))
        g,=torch.autograd.grad(updated.sum(),b)
        torch.testing.assert_close(g,torch.full_like(b,-102.4))

    def test_confirmation_uses_paired_stratified_deletions(self):
        rng=np.random.default_rng(324)
        x=rng.normal(size=(400,5))
        labels=np.tile(np.arange(10),40)
        zero=paired({'stock':x,'offset':x},x,labels)
        self.assertEqual(zero['delta'],0.)
        self.assertEqual(zero['t95'],[0.,0.])
        changed=paired({'stock':x,'offset':x+1.},x,labels)
        self.assertAlmostEqual(changed['delta'],5.,places=9)
        np.testing.assert_allclose(changed['t95'],[5.,5.])
        with self.assertRaises(ValueError):
            paired({'stock':x,'offset':x},x,np.zeros(400,dtype=int))

    def test_ordinary_20_step_solver_matches_cached_latent_shift(self):
        path=ROOT/'artifacts/models/sana/scheduler'
        if not path.is_dir():
            self.skipTest('Pinned SANA scheduler unavailable')
        original=DPMSolverMultistepScheduler.from_pretrained(path,local_files_only=True)
        live=DPMSolverMultistepScheduler.from_config(original.config)
        original.set_timesteps(20)
        live.set_timesteps(20)
        rng=torch.Generator().manual_seed(82)
        z=torch.randn(1,32,32,32,generator=rng)
        actual=z.clone()
        b=torch.linspace(-.2,.2,32)
        saved=live.step
        with ordinary_offset(live,b,'cpu'):
            for i,t in enumerate(original.timesteps):
                velocity=torch.randn(z.shape,generator=rng)
                z=original.step(velocity,t,z,return_dict=False)[0]
                actual=live.step(velocity,t,actual,return_dict=False)[0]
                expected=z if i<19 else shifted(z,b,float(live.sigmas[-2]))
                self.assertTrue(torch.equal(actual,expected))
        self.assertEqual(live.step,saved)
        with self.assertRaises(RuntimeError):
            with ordinary_offset(live,b,'cpu'):
                raise RuntimeError('interrupted')
        self.assertEqual(live.step,saved)


if __name__=='__main__':
    unittest.main()
