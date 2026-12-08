import unittest
import numpy as np

from sana_head_activation_transfer import image_effects, response_rms, sample120


class ActivationTransferTests(unittest.TestCase):
    def test_guided_response_preserves_arm_and_spatial_axes(self):
        g = np.array([[1.,-2.],[0.,3.],[-1.,2.]])
        a = np.array([[1.,0.],[0.,2.],[2.,1.]])
        b = np.array([[2.,4.],[0.,1.],[-2.,0.]])
        expected = [np.sqrt(sum((row@col)**2 for row in g for col in arm)/(len(g)*len(arm))) for arm in (a,b)]
        np.testing.assert_allclose(response_rms(g, np.concatenate((a,b))), expected)

    def test_common_translation_has_exact_quadratic_remainder(self):
        rng = np.random.default_rng(1)
        stock, ref = rng.normal(size=(8,13)), rng.normal(size=(8,13))
        shift = rng.normal(size=13)
        base, _, effects = image_effects(stock,ref,{'shifted':stock+shift})
        a = effects['shifted']
        remainder = a['score'] - base - a['first_order'].sum()
        self.assertAlmostEqual(remainder, np.dot(shift,shift), places=10)

    def test_subset_uses_ids_independently_of_manifest_order(self):
        rows = [dict(category=cat, id=f'{cat}/{i}') for cat in range(10) for i in range(40)]
        def take(records):
            return {records[i]['id'] for i in sample120(records, 3)}
        self.assertEqual(take(rows),take(rows[::-1]))
        self.assertEqual(len(take(rows)),120)
        self.assertFalse(np.array_equal(sample120(rows,3),sample120(rows,4)))
