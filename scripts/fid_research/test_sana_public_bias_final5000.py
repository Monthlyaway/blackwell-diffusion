import unittest

from sana_public_bias_final5000 import promotion


class PublicPromotion(unittest.TestCase):
    def test_requires_distinct_weights_and_lower_fid_at_registered_speed(self):
        self.assertTrue(promotion(True, -.01, 1.05))
        self.assertFalse(promotion(True, -.01, 1.05001))
        self.assertFalse(promotion(True, 0, 1.0))
        self.assertFalse(promotion(False, -1, 1.0))
        self.assertFalse(promotion(True, .343595, .996384))

    def test_incomplete_measurements_do_not_pass(self):
        for delta, ratio in ((float('nan'), 1), (-1, 0), (-1, float('inf'))):
            with self.assertRaises(ValueError):
                promotion(True, delta, ratio)


if __name__ == '__main__':
    unittest.main()
