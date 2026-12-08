import unittest

import numpy as np
from PIL import Image

import flux_photometry as study


class ImageStatistics(unittest.TestCase):
    def test_covariance_and_code_endpoints_use_all_rgb_pixels(self):
        rgb = np.array([[[255, 0, 32], [0, 1, 129]], [[77, 0, 255], [32, 120, 223]]], np.uint8)
        measurement = study.photometry(Image.fromarray(rgb))
        values = measurement['values']
        pixels = rgb.reshape(-1, 3).astype(float) / 255.
        covariance = np.cov(pixels.T, bias=True)
        np.testing.assert_allclose(values[:3], pixels.mean(0), atol=1e-15)
        np.testing.assert_allclose(values[3:6], covariance.diagonal(), atol=1e-15)
        np.testing.assert_allclose(values[6:9], covariance[[0, 0, 1], [1, 2, 2]], atol=1e-15)
        np.testing.assert_array_equal(measurement['count_0'], [1, 2, 0])
        np.testing.assert_array_equal(measurement['count_255'], [1, 0, 1])
        np.testing.assert_array_equal(values[9:15], [.25, .5, 0, .25, 0, .25])
        np.testing.assert_allclose(values[15:], pixels.std(0), atol=1e-15)

    def test_gray_conversion_and_constant_color_have_zero_covariance(self):
        gray = Image.fromarray(np.full((7, 9), 71, np.uint8))
        data = study.photometry(gray)
        self.assertEqual((data['original_mode'], data['width'], data['height']), ('L', 9, 7))
        np.testing.assert_allclose(data['values'][:3], np.full(3, 71./255.), atol=1e-15)
        np.testing.assert_allclose(data['values'][3:15], np.zeros(12), atol=1e-15)
        np.testing.assert_allclose(data['values'][15:], np.zeros(3), atol=1e-8)

    def test_split_is_balanced_order_invariant_and_uses_ids_only(self):
        rows = [dict(category=cat, id=cat+str(i)) for cat, n in [('x',3),('k',7),('b',2)] for i in range(n)]
        labels = study.split_rows(rows)
        self.assertEqual(labels.sum(), len(labels)//2)
        for cat in ('x','k','b'):
            sub = labels[[r['category'] == cat for r in rows]]
            self.assertLessEqual(abs(2*sub.sum()-len(sub)), 1)
        np.testing.assert_array_equal(study.split_rows(list(reversed(rows)))[::-1], labels)


if __name__ == '__main__':
    unittest.main()
