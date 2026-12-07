"""Independent small CPU checks for full-covariance, branch-preserving CFG calibration."""
import unittest

import numpy as np
import torch

import sana_cfg_distribution as q


class CFG(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(178)
        # Correlated branch coordinates distinguish the full-covariance loss from diagonal moments.
        d=rng.normal(size=(2,240,3))
        d[:,:,2]=.7*d[:,:,0]+.4*d[:,:,2]
        u=.3*d+rng.normal(size=d.shape)
        self.u,self.d=[torch.tensor(t,dtype=torch.float32) for t in (u,d)]

    def test_cast_rounding_and_native_anchor(self):
        raw=torch.tensor([0.52734375,0.82421875],dtype=torch.bfloat16).reshape(1,2,1,1,1)
        u,d=q.branches(raw)
        actual=q.guided(u,d,3.317)
        c=raw[:,1].reshape_as(u).float()
        expected=u+3.317*(c-u)
        low=(raw[:,0]+3.317*(raw[:,1]-raw[:,0])).float().reshape_as(expected)
        self.assertTrue(torch.equal(actual,expected))
        self.assertFalse(torch.equal(actual,low))
        self.assertTrue(torch.equal(q.guided(u,d,0.),u))
        self.assertTrue(torch.equal(q.guided(u,d,q.BASE),q.ls.guided(q.ls.field_rows(raw))))

    def test_step_solution_and_global_mse_projection(self):
        y=q.guided(self.u,self.d,[3.25,5.75])
        stats=q.TrainingObjective([q.packed_stats(self.u,self.d,y)])
        scales=stats.fit()
        self.assertTrue(np.allclose(scales['mse_step'],[3.25,5.75],atol=1e-6))
        self.assertTrue(np.allclose(scales['fd_step'],[3.25,5.75],atol=1e-6))
        exact=((y.double()-self.u.double())*self.d.double()).sum()/self.d.double().square().sum()
        self.assertAlmostEqual(scales['mse_global'][0],float(exact),places=9)
        num=self.u.double().numpy()+4.*self.d.double().numpy()
        obs=y.double().numpy()
        expected=[]
        for x,t in zip(num,obs):
            expected.append(q.fd.gaussian_fd(x.mean(0),np.cov(x,rowvar=False,ddof=0),t.mean(0),np.cov(t,rowvar=False,ddof=0))['fd'])
        self.assertAlmostEqual(stats.loss(4.,slice(None)),np.mean(expected),places=10)

    def test_fd_invariant_to_permutation_of_teacher_samples_within_steps(self):
        y=q.guided(self.u,self.d,5.).flip(1)
        obj=q.TrainingObjective([q.packed_stats(self.u,self.d,y)])
        scales=obj.fit()
        self.assertAlmostEqual(scales['fd_global'][0],5.,places=5)
        self.assertGreater(abs(scales['mse_global'][0]-scales['fd_global'][0]),1.)
        upper=q.guided(self.u,self.d,12.)
        bounded=q.TrainingObjective([q.packed_stats(self.u,self.d,upper)]).fit()
        self.assertEqual(bounded['mse_step'],[q.BOUNDS[1]]*2)
        self.assertEqual(bounded['fd_step'],[q.BOUNDS[1]]*2)

    def test_cross_channel_signal_with_identical_coordinate_marginals(self):
        x=torch.tensor([[-1.,-1.],[1.,-1.],[-1.,1.],[1.,1.]])
        u=x[None].repeat(1,20,1)
        d=torch.zeros_like(u)
        d[:,:,0]=u[:,:,1]
        y=q.guided(u,d,1.)
        # Flipping only coordinate 1 leaves each coordinate mean/variance unchanged but changes covariance.
        y[:,:,1]*=-1
        obj=q.TrainingObjective([q.packed_stats(u,d,y)])
        self.assertGreater(obj.loss(1.,0),.1)
        for k in range(2):
            self.assertAlmostEqual(float(q.guided(u,d,1.)[:,:,k].var()),float(y[:,:,k].var()))

    def test_delete_one_fd_recomputes_reference_and_generation_covariances(self):
        a=self.u[:1].repeat(1,1,1)
        b=a+.5*self.d[:1]
        xs=[a[:,:80],a[:,80:160],a[:,160:]+.91]
        ys=[b[:,:80],b[:,80:160],b[:,160:]]
        moments=([q.fd.batch_moments(x) for x in xs],[q.fd.batch_moments(y) for y in ys])
        losses=[(x.double()-y.double()).square().mean((1,2)).numpy() for x,y in zip(xs,ys)]
        observed=q.evaluate_metric(moments,losses,drop=1)
        x,y=[torch.cat([z[0],z[2]],1).squeeze(0).double().numpy() for z in [xs,ys]]
        fd=q.fd.gaussian_fd(x.mean(0),np.cov(x,rowvar=False,ddof=0),y.mean(0),np.cov(y,rowvar=False,ddof=0))
        self.assertAlmostEqual(observed['average']['fd'],fd['fd'],places=10)
        self.assertAlmostEqual(observed['average']['mse'],np.square(x-y).mean(),places=10)
        self.assertNotAlmostEqual(observed['average']['fd'],q.evaluate_metric(moments,losses)['average']['fd'])
