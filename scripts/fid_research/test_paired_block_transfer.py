"""Numerical checks for centered OLS transfer, exact identity and the trace correction."""
from unittest import TestCase,main

import numpy as np

import paired_block_transfer as fit


class ConditionalMoments(TestCase):
    def test_affine_population_transport_is_exact_without_residual(self):
        rng=np.random.default_rng(37)
        x=rng.normal(size=(3,128,5))+1
        anchor=fit.moments(rng.normal(size=(3,1499,5))*1.5-.7)
        b=rng.normal(size=(3,5,5))
        intercept=rng.normal(size=(3,1,5))
        y=x@b+intercept
        p=fit.prepare_transfer(x,anchor)
        mu,cov=fit.transfer(y,p)
        np.testing.assert_allclose(mu,np.einsum('bi,bij->bj',anchor[0],b)+intercept[:,0],rtol=1e-13,atol=1e-13)
        np.testing.assert_allclose(cov,b.transpose(0,2,1)@anchor[1]@b,rtol=1e-12,atol=1e-12)

    def test_identity_is_exact_globally_and_on_single_block(self):
        rng=np.random.default_rng(81)
        x=rng.normal(size=(3,128,16))
        anchor=fit.moments(rng.normal(size=(3,1499,16)))
        p=fit.prepare_transfer(x,anchor)
        a,b=fit.transfer(x.copy(),p)
        self.assertTrue(np.array_equal(a,anchor[0]))
        self.assertTrue(np.array_equal(b,anchor[1]))
        y=x.copy()
        y[1:]*=1.1
        a,b=fit.transfer(y,p)
        self.assertTrue(np.array_equal(a[0],anchor[0][0]))
        self.assertTrue(np.array_equal(b[0],anchor[1][0]))

    def test_trace_corrected_residual_recovers_population_in_simulation(self):
        # Repeat independent homoskedastic residuals with one fixed X and known conditional distribution.
        rng=np.random.default_rng(18)
        x=rng.normal(size=(1,32,3))
        c0=np.diag([2.,1.3,.5])
        mu0=np.array([[1.2,-1.,.7]])
        p=fit.prepare_transfer(x,(mu0,c0[None]))
        b=np.array([[.2,.6,-.3],[.8,.4,.1],[.1,-.3,.5]])
        chol=np.array([[1.,0,0],[.3,1.,0],[0,.1,.7]])
        truth=b.T@c0@b+chol@chol.T
        n,k=x.shape[1:]
        xc=x[0]-x[0].mean(0)
        correction=1-np.trace(c0@np.linalg.inv(xc.T@xc))
        self.assertAlmostEqual(float(p['coefficient'][0]),correction,places=13)
        acc=np.zeros((3,3))
        for _ in range(3000):
            y=x@b+rng.normal(size=(1,n,k))@chol.T
            acc+=fit.transfer(y,p)[1][0]
        np.testing.assert_allclose(acc/3000,truth,atol=.020,rtol=.025)

    def test_explicit_block_closures_and_rejection_of_substantive_negative_eigenvalues(self):
        rng=np.random.default_rng(21)
        x=rng.normal(size=(2,30,3))
        a=fit.moments(x)
        bad=x.copy();bad[1,:,2]=bad[1,:,1]
        with self.assertRaises(fit.InvalidBlocks) as exc:
            fit.prepare_transfer(bad,a)
        self.assertEqual(exc.exception.details['blocks'],[1])
        with self.assertRaises(fit.InvalidBlocks) as exc:
            fit.prepare_transfer(x,(a[0],1e5*a[1]))
        self.assertEqual(exc.exception.details['cause'],'coefficient')
        with self.assertRaises(fit.InvalidBlocks):
            fit.root_psd(np.array([np.diag([1.,-1e-4])]))
        _,info=fit.root_psd(np.array([np.diag([1.,-1e-16])]))
        self.assertEqual(info['roundoff_clips'],1)

    def test_bures_moment_score_reproduces_sample_factor_score(self):
        rng=np.random.default_rng(44)
        x,y=rng.normal(size=(2,128,32))
        metric=fit.BlockFID(np.eye(32),y,16)
        z=metric.project(x)
        mu,c=fit.moments(metric._blocks(z))
        v,_=fit.frechet(mu,c,metric)
        self.assertAlmostEqual(v,metric.score_projected(z),places=11)


if __name__=='__main__':
    main()
