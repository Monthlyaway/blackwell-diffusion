"""Independent population-Gaussian, affine regression, and native-repeat identities."""
import unittest

import numpy as np
from scipy.optimize import minimize
import torch

import sana_public_velocity_fd as fd


class MarginalVelocityTests(unittest.TestCase):
    def test_unregularized_transformed_permuted_marginals(self):
        # Symmetric row reversal changes the paired regression but preserves every 1D marginal.
        time = torch.tensor([-1.0, .25, 1.75], dtype=torch.float64).view(-1, 1, 1)
        offset = torch.tensor([.3, -.4, 1.1], dtype=torch.float64)
        scale = torch.tensor([.65, 1.35, 2.4], dtype=torch.float64)
        row = torch.tensor([-2., -1., 0., 1., 2.], dtype=torch.float64).view(1, -1, 1)
        x = time * torch.tensor([.2, .4, .6]) + (.9+.1*time)*row*torch.tensor([1., 2., .8])
        y = (x * scale + offset).flip(1)
        fitted, bias, ridge = fd.fit_marginal(x.numpy(), y.numpy(), ridge=0.)
        self.assertEqual(float(ridge), 0.)
        np.testing.assert_allclose(fitted, scale.numpy(), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(bias, offset.numpy(), atol=1e-12, rtol=1e-12)
        loss = fd.marginal_loss(x.numpy().mean(1), y.numpy().mean(1), x.numpy().std(1),
                                y.numpy().std(1), fitted, bias, ridge)
        self.assertAlmostEqual(loss['objective'], 0., places=12)
        centered = x-x.mean((0,1))
        paired_slope = (centered*(y-y.mean((0,1)))).mean((0,1))/centered.square().mean((0,1))
        self.assertTrue(torch.all(paired_slope < 0.))

    def test_closed_form_against_independent_dense_minimization(self):
        rng = np.random.default_rng(202625)
        shifts = np.array([[-1., .4], [.1, .8], [1.5,-.6], [.7, 1.8]])
        x = rng.normal(size=(4,7,2))*np.exp(.2*shifts[:,None,:]) + shifts[:,None,:]
        y = np.roll(x[:,::-1,:], 2, axis=1)*np.array([1.55,.65]) + .3*shifts[:,None,:]**2
        y += rng.normal(size=y.shape)*.15
        ridge_fraction = .08
        # Compute the independent oracle from transformed raw samples, not the closed form.
        lam = ridge_fraction*x.reshape(-1,2).var(0,ddof=0).mean()
        y_mu = y.mean(1)
        y_sd = y.std(1,ddof=0)

        def objective(params):
            a,b = params[:2],params[2:]
            z = x*a+b
            return ((z.mean(1)-y_mu)**2+(z.std(1,ddof=0)-y_sd)**2).mean()+lam*np.square(a-1.).mean()

        optimum = minimize(objective, x0=[1.,1.,0.,0.], method='L-BFGS-B',
                           bounds=[(1e-12,None)]*2+[(None,None)]*2,
                           options={'ftol':1e-15,'gtol':1e-10,'maxiter':200})
        self.assertTrue(optimum.success)
        fit_a,fit_b,fit_lam = fd.fit_marginal(x, y, ridge=ridge_fraction)
        self.assertAlmostEqual(float(fit_lam), float(lam), places=13)
        np.testing.assert_allclose(np.r_[fit_a,fit_b], optimum.x, rtol=2e-7,atol=2e-7)
        for z in (np.array([.2,1.8,-.4,1.]), optimum.x):
            actual = fd.marginal_loss(x.mean(1),y_mu,x.std(1),y_sd,z[:2],z[2:],fit_lam)
            self.assertAlmostEqual(actual['objective'],float(objective(z)),places=12)

    def test_positive_constraint_with_reversed_step_means(self):
        x = torch.tensor([[[-11.],[-9.]],[[9.],[11.]]],dtype=torch.float64)
        y = -x+2.
        fitted,bias,_ = fd.fit_marginal(x.numpy(),y.numpy(),ridge=.01)
        self.assertEqual(float(fitted[0]), float(torch.finfo(torch.bfloat16).tiny))
        self.assertAlmostEqual(float(bias[0]), 2., places=12)


class GaussianMetricTests(unittest.TestCase):
    def test_rotated_full_covariance_and_symmetry(self):
        # For a positive 2-by-2 P, tr(sqrt(P))=sqrt(tr(P)+2*sqrt(det(P))).
        # tr(sqrt(S) T sqrt(S)) and its determinant equal those of S*T.
        s = np.array([[1.7,.85],[.85,.8]])
        t = np.array([[.9,-.48],[-.48,2.9]])
        a,b = np.array([.5,-1.]),np.array([.2,.7])
        cross = np.sqrt(np.trace(s@t)+2*np.sqrt(np.linalg.det(s)*np.linalg.det(t)))
        # The registered metric is the full Gaussian W2 squared divided by channel count.
        expected_cov = (np.trace(s)+np.trace(t)-2*cross)/len(a)
        expected_mean = ((a-b)**2).mean()
        for mu,cov,nu,target in [(a,s,b,t),(b,t,a,s)]:
            result = fd.gaussian_fd(mu,cov,nu,target)
            self.assertAlmostEqual(float(result['covariance']),float(expected_cov),places=11)
            self.assertAlmostEqual(float(result['mean']),float(expected_mean),places=11)
            self.assertAlmostEqual(float(result['fd']),float(expected_cov+expected_mean),places=11)

    def test_singular_psd_matrices_and_rejection_of_indefinite_input(self):
        u = torch.tensor([3.,4.,0.],dtype=torch.float64)
        v = torch.tensor([5.,12.,0.],dtype=torch.float64)
        a,b = torch.outer(u,u),torch.outer(v,v)
        z = torch.zeros_like(u)
        expected = float(u@u + v@v - 2*(u@v).abs())/len(u)
        self.assertAlmostEqual(float(fd.gaussian_fd(z,a,z,b)['fd']),expected,delta=3e-6)
        self.assertAlmostEqual(float(fd.gaussian_fd(z,a,z,a)['fd']),0.,delta=3e-6)
        self.assertAlmostEqual(float(fd.gaussian_fd(z,torch.zeros_like(a),z,b)['fd']),float(v@v)/len(v),places=10)
        bad = torch.diag(torch.tensor([1.,2.,-.1],dtype=torch.float64))
        with self.assertRaises(ValueError):
            fd.gaussian_fd(z,bad,z,b)


class RepeatedVelocityTests(unittest.TestCase):
    def test_signed_cross_and_noise_identity_by_step(self):
        y = torch.arange(48,dtype=torch.float64).view(3,2,4,2)*.125
        h = torch.tensor([[.25,1.],[2.,-.5]],dtype=torch.float64).view(1,2,1,2)
        first = y+h
        second = y+h*torch.tensor([-2.,0.,1.],dtype=torch.float64).view(3,1,1,1)
        mse,half_repeat,cross = fd.noise_decomposition(first.numpy(),second.numpy(),y.numpy())
        def per_step(z):
            return z.flatten(1).mean(1)
        err_a,err_b=first-y,second-y
        expected={'error0':per_step(err_a**2),'error1':per_step(err_b**2),
                  'half_repeat':.5*per_step((first-second)**2),'cross':per_step(err_a*err_b)}
        expected['mse']=(expected['error0']+expected['error1'])*.5
        for key,actual in [('mse',mse),('half_repeat',half_repeat),('cross',cross)]:
            np.testing.assert_allclose(actual,expected[key].numpy(),rtol=1e-12,atol=1e-12)
        self.assertLess(cross[0],0.)
        np.testing.assert_allclose(mse,half_repeat+cross,rtol=1e-12,atol=1e-12)


if __name__=='__main__':
    unittest.main()
