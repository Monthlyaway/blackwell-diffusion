"""CPU regression checks for sample-FID differentiation and rank-one logical native UP geometry."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

import sana_ff_image_math as math


class CotangentTests(unittest.TestCase):
    def test_independent_reference_score_and_three_distinct_directions(self):
        rng = np.random.default_rng(231)
        for n,m,d in [(12,12,53),(17,14,5),(5,13,34)]:
            x,y = rng.normal(size=(n,d)).astype(np.float32),rng.normal(size=(m,d)).astype(np.float32)
            fid,grad,audit = math.cotangents(x,y)
            self.assertEqual(grad.dtype,np.float64)
            self.assertEqual(grad.shape,x.shape)
            self.assertAlmostEqual(fid,math.gaussian_fid(x,y),places=11)
            np.testing.assert_allclose(grad.sum(0),2*(x.astype(float).mean(0)-y.astype(float).mean(0)),atol=2e-15)
            self.assertEqual(set(audit['directions']),{'single_row','centered','mean_shift'})
            for item in audit['directions'].values():
                self.assertLessEqual(item['absolute_error'],item['tolerance'])

    def test_additional_rank_loss_and_mean_only(self):
        rng = np.random.default_rng(34)
        x = np.ones((12,7))*rng.normal(size=7)
        y = rng.normal(size=(12,7))
        _,cot,audit = math.cotangents(x,y)
        np.testing.assert_allclose(cot,np.broadcast_to(2*(x[0]-y.mean(0))/12,cot.shape))
        self.assertAlmostEqual(audit['directions']['centered']['analytic'],0)
        _,zero,_ = math.cotangents(np.ones((5,2)),np.ones((5,2)))
        np.testing.assert_array_equal(zero,0.0)

    def test_numeric_check_rejects_incorrect_analytic_derivative(self):
        rng = np.random.default_rng(12)
        x,y = rng.normal(size=(10,7)),rng.normal(size=(11,7))
        with patch.object(math,'fid_cotangent',return_value=(math.gaussian_fid(x,y),np.zeros_like(x))):
            with self.assertRaisesRegex(ValueError,'direction check'):
                math.cotangents(x,y)


class TrustGeometryTests(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(746)
        self.rand = lambda *shape:torch.randn(*shape,dtype=torch.float64,generator=self.gen)
        self.z = self.rand(150,5)@self.rand(5,5)
        self.z[:,-1] = self.z[:,0] + .25*self.z[:,1]
        self.gradient = self.rand(9,5)
        self.teacher = self.rand(9,1)@self.rand(1,5)
        self.gram = self.z.T@self.z

    def test_closed_form_against_cholesky_and_sample_moments(self):
        direction,s = math.solve(self.gradient,self.gram,len(self.z),self.teacher)
        self.assertEqual(direction.dtype,torch.float64)
        self.assertEqual(int(torch.linalg.matrix_rank(direction)),1)
        c = self.gram/len(self.z)
        ridge = 1e-4*float(c.trace())/len(c)
        L = torch.linalg.cholesky(c + ridge*torch.eye(len(c),dtype=c.dtype))
        # ||D L|| is the trust norm, and the Cholesky dual is G L^{-T}.
        dual = torch.linalg.solve_triangular(L,self.gradient.T,upper=False).T
        left,singular,right = torch.linalg.svd(dual,full_matrices=False)
        trust = (self.teacher@L).norm()
        optimal_white = -trust*left[:,:1]@right[:1]
        expected = torch.linalg.solve_triangular(L.T,optimal_white.T,upper=True).T
        torch.testing.assert_close(direction,expected,rtol=5e-10,atol=2e-10)
        self.assertAlmostEqual(s['rho'],float(trust),places=10)
        self.assertAlmostEqual(s['ridge'],ridge,places=14)
        self.assertAlmostEqual(s['fid_slope'],float(-trust*singular[0]),places=7)
        self.assertAlmostEqual(s['teacher_fid_slope'],float((self.teacher*self.gradient).sum()))
        self.assertAlmostEqual(s['top_energy_fraction'],float((singular[0]**2)/singular.square().sum()))
        self.assertAlmostEqual(s['weighted_cos_teacher'],float(((self.teacher@L)*(direction@L)).sum()/trust.square()))
        self.assertAlmostEqual(s['direction_raw_output_rms'],float((self.z@direction.T).square().mean().sqrt()))
        self.assertAlmostEqual(s['teacher_raw_output_rms'],float((self.z@self.teacher.T).square().mean().sqrt()))

    def test_raw_gram_and_gradient_scalings_are_separate(self):
        d,s = math.solve(self.gradient,self.gram,len(self.z),self.teacher)
        d2,s2 = math.solve(7*self.gradient,7*self.gram,7*len(self.z),self.teacher)
        torch.testing.assert_close(d2,d)
        self.assertAlmostEqual(s2['rho'],s['rho'])
        self.assertAlmostEqual(s2['fid_slope'],7*s['fid_slope'])
        flip,a = math.solve(-self.gradient,self.gram,len(self.z),self.teacher)
        torch.testing.assert_close(flip,-d)
        self.assertAlmostEqual(a['weighted_cos_teacher'],-s['weighted_cos_teacher'])

    def test_diagonal_analytic_singular_step_and_exact_alignment(self):
        g = torch.diag(torch.tensor([1.,8.,2.],dtype=torch.float64))
        gram = torch.diag(torch.tensor([1.,9.,4.],dtype=torch.float64))
        teacher = torch.diag(torch.tensor([0.,2.,0.],dtype=torch.float64))
        d,a = math.solve(g,gram,1,teacher)
        torch.testing.assert_close(d,-teacher)
        self.assertAlmostEqual(a['fid_slope'],-16.)
        self.assertAlmostEqual(a['weighted_cos_teacher'],-1.)
        self.assertAlmostEqual(a['weighted_relative_distance'],2.)

    def test_invalid_normalization_empty_signal_and_indefinite_gram(self):
        z,t,g = self.gram,self.teacher,self.gradient
        asymmetric = z.clone()
        asymmetric[-1,0] += .001
        for gradient,gram,n,teacher in [(g,z,0,t),(g,z,True,t),(g,z.float(),15,t),
                (g,asymmetric,150,t),(g,-z,150,t),(g,z*0,150,t),(g,z,150,t*0),(g*0,z,150,t),
                (g,z,150,t[:,:-1]),(g,z+float('nan'),150,t)]:
            with self.assertRaises(ValueError):
                math.solve(gradient,gram,n,teacher)


if __name__ == '__main__':
    unittest.main()
