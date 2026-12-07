"""Check full cubic KID and its generated-feature derivative against explicit sums."""
import unittest

import numpy as np
from cubic_kid import CubicKID


def explicit(x, y):
    def k(a,b):
        return (1+a@b/len(a))**3
    def within(z):
        return sum(k(a,b) for i,a in enumerate(z) for j,b in enumerate(z) if i!=j)/(len(z)*(len(z)-1))
    return within(x)+within(y)-2*sum(k(a,b) for a in x for b in y)/(len(x)*len(y))


class CubicKIDTest(unittest.TestCase):
    def test_rectangular_full_u_and_differences(self):
        rng = np.random.default_rng(20261207)
        for n,m,d in [(2,5,1),(7,3,4),(4,4,12)]:
            x,y = rng.normal(size=(n,d)), rng.normal(size=(m,d))
            kernel = CubicKID(y)
            value,g = kernel.score_gradient(x)
            self.assertAlmostEqual(value, explicit(x,y), places=11)
            self.assertEqual(value,kernel.score(x))
            h = 1e-5
            for i,j in np.ndindex(x.shape):
                delta = np.zeros_like(x)
                delta[i,j] = h
                fd = (explicit(x+delta,y)-explicit(x-delta,y))/(2*h)
                self.assertAlmostEqual(fd,g[i,j],places=7)
        x = rng.normal(size=(5,8))
        self.assertLess(CubicKID(x).score(x),0)
        self.assertEqual(CubicKID(np.ones((5,8))).score(np.ones((2,8))),0)
        for invalid in (np.ones((1,8)), np.ones((2,0)), np.full((2,8),np.inf)):
            with self.assertRaises(ValueError):
                CubicKID(invalid)


if __name__=='__main__':
    unittest.main()
