"""Independent numerical checks of the localized FID derivatives and the paired U-statistic."""
import unittest

import numpy as np
from scipy.linalg import sqrtm

from benchmark_paired_objectives import gaussian_influence
from second_order_transport import Transport


def moments(rows):
    return rows.mean(0),np.cov(rows,rowvar=False)


def frechet(mu,cov,mr,cr):
    root=sqrtm(cr)
    return np.square(mu-mr).sum()+np.trace(cov+cr)-2*np.trace(sqrtm(root@cov@root))


class SecondOrder(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(310)
        self.b=self.rng.normal(size=(120,5))@self.rng.normal(size=(5,5))*.35
        self.r=self.rng.normal(size=(160,5))@self.rng.normal(size=(5,5))*.55+.2
        self.metric=Transport(self.b,self.r,5)
        self.x,self.y=self.rng.normal(size=(2,17,5))

    def test_both_derivatives_for_uncentered_moment_path(self):
        metric=self.metric
        mb,cb=moments(self.b)
        mr,cr=moments(self.r)
        cb+=np.eye(5)*metric.ridge
        cr+=np.eye(5)*metric.ridge
        c,b=self.x,self.y
        dm=(c-b).mean(0)
        dc=c-mb; db=b-mb
        dM=(dc.T@dc-db.T@db)/len(b)
        linear=gaussian_influence(c,b,mb,mr,metric.gradient).mean()
        q,covtot=dm @ metric.transport @ dm,0.
        h=metric.project.T@dM@metric.project
        covtot=np.square(h[metric.i,metric.j]*metric.factor).sum()
        def exact(t):
            return frechet(mb+t*dm,cb+t*dM-t*t*np.outer(dm,dm),mr,cr)
        step=.001
        self.assertAlmostEqual((exact(step)-exact(-step))/(2*step),linear,places=5)
        self.assertAlmostEqual((exact(step)+exact(-step)-2*exact(0))/(2*step**2),q+covtot,places=5)
        self.assertGreater(covtot,0.)

    def test_one_dimensional_derivatives(self):
        b=self.b[:,:1]
        r=self.r[:,:1]
        fit=Transport(b,r,1)
        cb=b.var(ddof=1)+fit.ridge
        cr=r.var(ddof=1)+fit.ridge
        self.assertAlmostEqual(fit.transport.item(),np.sqrt(cr/cb),places=12)
        self.assertAlmostEqual(float(fit.factor[0]**2*fit.project[0,0]**4),np.sqrt(cr)/(4*cb**1.5),places=12)

    def test_unbiased_ordered_pairs_independent_of_gram_formula(self):
        fit=self.metric
        terms=fit.paired(self.x,self.y)
        ix=[0,3,6,7,15]
        mu=np.zeros(2)
        for i in ix:
            for j in ix:
                if i==j:
                    continue
                dm_i,dm_j=self.x[i]-self.y[i],self.x[j]-self.y[j]
                mu[0]+=dm_i @ fit.transport @ dm_j
                def sample_h(idx):
                    a=self.x[idx]-fit.base
                    b=self.y[idx]-fit.base
                    return fit.project.T @ (np.outer(a,a)-np.outer(b,b)) @ fit.project
                hi,hj=sample_h(i),sample_h(j)
                mu[1]+=(hi[fit.i,fit.j]*hj[fit.i,fit.j]*fit.factor**2).sum()
        mu/=len(ix)*(len(ix)-1)
        score=terms(ix)
        np.testing.assert_allclose(mu,[score['mean_cross'],score['covariance_cross']],rtol=1e-13)
        self.assertAlmostEqual(score['second'],score['first']+sum(mu),places=13)

    def test_identity_teacher_rotation_and_negative_estimates(self):
        ix=np.arange(len(self.x))
        self.assertTrue(all(v==0 for v in self.metric.paired(self.x,self.x)(ix).values()))
        same=Transport(self.b,self.b,5)
        np.testing.assert_allclose(same.gradient,0,atol=1e-12)
        self.assertAlmostEqual(same.paired(self.x,self.y)(ix)['first'],0.,places=12)
        rot=np.linalg.qr(self.rng.normal(size=(5,5)))[0]
        other=Transport(self.b@rot,self.r@rot,5)
        ref=self.metric.paired(self.x,self.y)(ix)
        actual=other.paired(self.x@rot,self.y@rot)(ix)
        for k in ref:
            self.assertAlmostEqual(ref[k],actual[k],places=11)
        swaps=self.metric.paired(self.x[:2],self.x[1::-1])([0,1])
        self.assertLess(swaps['mean_cross'],0.)
        self.assertLess(swaps['covariance_cross'],0.)
        self.assertAlmostEqual(swaps['first'],0.,places=12)

    def test_invalid_indices_and_rank(self):
        x=self.metric.paired(self.x,self.y)
        for ix in ([2,2],[3],[-1,0],[0,len(self.x)]):
            with self.assertRaises(ValueError):
                x(ix)
        with self.assertRaises(ValueError):
            Transport(self.b,self.r,6)


if __name__=='__main__':
    unittest.main()
