import unittest

import numpy as np

from sana_spatial_fid import effects, split_delta


class SpatialFIDTest(unittest.TestCase):
    def test_constant_and_single_cosine(self):
        n = 32
        t = np.arange(n) + .5
        a = np.full((n, n, 3), 128, dtype=np.float32)
        low = np.cos(np.pi * 3 * t / n)[None, :, None]
        high = np.cos(np.pi * 12 * t / n)[:, None, None]
        b = np.asarray(a + 10 + 5 * low + 4 * high, dtype=np.float32)
        x, y, e = split_delta(a, b)
        np.testing.assert_allclose(x, a + 10 + 5 * low, atol=3e-5)
        np.testing.assert_allclose(y, a + 4 * high, atol=3e-5)
        self.assertAlmostEqual(e[0], e[1] + e[2], places=4)
        self.assertEqual(e[3:], [0., 0.])

    def test_identity_and_interaction(self):
        a = np.full((17, 19, 3), 255, dtype=np.float32)
        x, y, e = split_delta(a, a)
        np.testing.assert_array_equal(x, a)
        np.testing.assert_array_equal(y, a)
        self.assertEqual(e, [0.] * 5)
        values = effects(dict(local=100, low=106, high=102, image_fid=101))
        self.assertEqual(values['low_symmetric'], 2.5)
        self.assertEqual(values['high_symmetric'], -1.5)
        self.assertEqual(values['interaction'], -7)


if __name__ == '__main__':
    unittest.main()
