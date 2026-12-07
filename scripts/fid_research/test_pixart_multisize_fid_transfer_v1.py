from collections import Counter
import unittest

import numpy as np

from pixart_multisize_fid_transfer_v1 import ARMS, compare, partitions, predict


class TransferTest(unittest.TestCase):
    def test_balanced_nested_blocks(self):
        rows = [{"id": f"{c}/{i}", "category": str(c)} for c in range(10) for i in range(40)]
        by_start = {s: {} for s in range(4)}
        for s, j, indices in partitions(rows, 2):
            self.assertEqual(Counter(rows[i]["category"] for i in indices), {str(c): 10*j for c in range(10)})
            self.assertEqual(len(set(indices)), 100*j)
            if j > 1:
                self.assertLess(by_start[s][j-1], set(indices))
            by_start[s][j] = set(indices)
        for j in (1,2,3):
            self.assertEqual(Counter(i for ds in by_start.values() for i in ds[j]), {i:j for i in range(400)})

    def test_affine_in_inverse_count(self):
        truth = lambda size: {a: float(i + 1000*(4-i)/size) for i,a in enumerate(ARMS)}
        src = {s: truth(s) for s in (100,200,300,400)}
        for target in (200,800,5000):
            out = predict(src, target)
            self.assertEqual(out["carry"], src[400])
            for method in ("inverse_n_two", "inverse_n_four"):
                for arm in ARMS:
                    self.assertAlmostEqual(out[method][arm], truth(target)[arm])

    def test_result_sign_and_regret(self):
        p = dict(zip(ARMS, (1., 2., 3.), strict=True))
        t = dict(zip(ARMS, (4., 3., 2.), strict=True))
        stats = compare(p, t)
        self.assertEqual(stats["rank"], list(ARMS))
        self.assertEqual(stats["correctly_ranked_pairs"], 0)
        self.assertEqual(stats["regret"], 2.)
        self.assertAlmostEqual(stats["contrast_mae"], np.mean([2.,4.,2.]))


if __name__ == "__main__":
    unittest.main()
