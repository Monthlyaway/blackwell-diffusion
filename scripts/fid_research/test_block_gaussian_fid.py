"""Check PCA pooling, block FID values, and gradients in original coordinates."""
import unittest

import numpy as np
from block_gaussian_fid import BlockFID, pooled_basis
from pixart_fid_cotangent import fid_cotangent


class GaussianBlocks(unittest.TestCase):
    def test_pooled_within_source_covariance(self):
        rng = np.random.default_rng(902)
        b, r = rng.normal(size=(17,7)), rng.normal(size=(23,7))+20
        v = pooled_basis(b,r)
        c = (np.cov(b.T)+np.cov(r.T))/2
        np.testing.assert_allclose(v.T@c@v,np.diag(np.linalg.eigvalsh(c)[::-1]),atol=1e-12)
        np.testing.assert_allclose(v,pooled_basis(b+40,r-30),atol=1e-12)

    def test_block_sums_full_block_and_fd(self):
        rng = np.random.default_rng(519)
        for n,m,d,w in [(19,23,7,7),(12,18,9,4),(4,16,7,7),(18,4,12,12),(14,17,6,1)]:
            x, r = rng.normal(size=(n,d)),rng.normal(size=(m,d))
            q = np.linalg.qr(rng.normal(size=(d,d)))[0]
            metric = BlockFID(q,r,w)
            loss,g = metric.score_gradient(x)
            z,t = x@q,r@q
            terms = [fid_cotangent(z[:,k:k+w],t[:,k:k+w]) for k in range(0,d,w)]
            self.assertAlmostEqual(loss,sum(a for a,_ in terms),places=10)
            np.testing.assert_allclose(g,np.column_stack([h for _,h in terms])@q.T,atol=1e-10)
            self.assertAlmostEqual(loss,metric.score(x),places=11)
            self.assertAlmostEqual(loss,metric.score_projected(metric.project(x)),places=11)
            h = rng.normal(size=x.shape)
            eps = 1e-5
            self.assertAlmostEqual((metric.score(x+eps*h)-metric.score(x-eps*h))/(2*eps),np.vdot(g,h),places=7)
            if w==d:
                unprojected,ug = fid_cotangent(x,r)
                self.assertAlmostEqual(loss,unprojected,places=10)
                np.testing.assert_allclose(g,ug,atol=1e-10)
        x,r = np.zeros((5,6)),np.ones((7,6))
        loss,g = BlockFID(np.eye(6),r,4).score_gradient(x)
        np.testing.assert_allclose(g,-.4*np.ones_like(x))
        self.assertEqual(loss,6.)


if __name__=='__main__':
    unittest.main()
