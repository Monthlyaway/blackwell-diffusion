"""CPU numerical fixtures for the rank-32 atomic reduction experiment."""
import unittest
from itertools import permutations

import numpy as np

import pixart_rank32_atomic_lattice as sim


class TestLattice(unittest.TestCase):
    def test_saturating_all_orders(self):
        # At T=3, floor(2^24/T) is not a power of two. Both signs saturate.
        p = np.array([[np.finfo(np.float32).max, 1.],[-np.finfo(np.float32).max, 2.**-30],
                      [np.finfo(np.float32).max, -1.]], np.float32)
        q, exact, hits = sim.lattice(p)
        self.assertEqual(hits.sum(), 3)
        self.assertEqual(int(np.ldexp(q[0,0], -sim.GRID_EXP)), (1<<24)//3)
        for order in permutations(range(3)):
            self.assertTrue(np.array_equal(sim.combine(q, order).view(np.uint32), exact.view(np.uint32)))
        self.assertEqual(exact[1].view(np.uint32), 0)

    def test_tile_padding_and_gauge(self):
        rng = np.random.default_rng(14)
        x = sim.bf16(rng.normal(size=(9,135)).astype(np.float32))
        d = sim.bf16(rng.normal(size=(3,135)).astype(np.float32))
        p = sim.partials(x, d)
        self.assertEqual(p.shape, (2,9,3))
        np.testing.assert_array_equal(p[1], (x[:,128:].astype(np.float64)@d[:,128:].astype(np.float64).T).astype(np.float32))
        exp = sim.fit(p)
        folded = sim.fold(d, exp[:,None])
        self.assertTrue(np.array_equal(sim.partials(x, folded), np.ldexp(p,exp)))
        q, exact, hits = sim.lattice(sim.partials(x,folded))
        self.assertFalse(hits.any())
        self.assertTrue(np.array_equal(sim.combine(q,[1,0]), exact))
        cap = (1<<24)//2
        units = np.abs(np.ldexp(p,exp-sim.GRID_EXP)).max((0,1))
        self.assertTrue((units <= cap/4).all() and (units > cap/8).all())

    def test_bf16_midpoint(self):
        fixture = sim.boundary_fixture()
        self.assertEqual(fixture["ordinary_bf16"], [1+2.**-7,1.])
        self.assertEqual(fixture["lattice_bf16"],1.)

    def test_rejects_nonfinites_and_inexact_factor_folds(self):
        with self.assertRaisesRegex(ValueError, "finite contract"):
            sim.lattice(np.asarray([[np.inf]],dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "factor fold"):
            sim.fold(np.asarray([2.**-133],dtype=np.float32), np.array([-1]))
        with self.assertRaisesRegex(ValueError,"Invalid atomic order"):
            sim.combine(np.ones((2,2),np.float32),[0,0])

if __name__ == "__main__":
    unittest.main()
