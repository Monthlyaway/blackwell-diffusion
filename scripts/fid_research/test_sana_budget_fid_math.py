import unittest

import numpy as np

from sana_budget_fid_math import FixedReference
from verify_deployment_table import gaussian_fid


class FixedReferenceTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261208)

    def assert_subsets_match(self, real, generated, subsets, atol=1e-10):
        model = FixedReference(real).bind(generated)
        for indices in subsets:
            with self.subTest(indices=list(indices)):
                expected = gaussian_fid(generated[indices], real)
                np.testing.assert_allclose(model.fid(indices), expected, rtol=2e-11, atol=atol)

    def test_two_draws_with_subset_specific_means(self):
        real = self.rng.normal(size=(55, 14))
        prompts = self.rng.normal(size=(17, 14))
        generated = np.vstack([prompts + 3, prompts - 5 + self.rng.normal(size=prompts.shape)])
        selected = np.array([0, 3, 5, 8, 10, 15])
        self.assert_subsets_match(real, generated, [
            selected, selected + 17, np.r_[selected, selected + 17],
            [3, 3, 9, 12, 24, 24, 24], [3, 3], np.arange(len(generated)),
        ])

    def test_low_rank_and_duplicate_rows(self):
        basis = self.rng.normal(size=(3, 64))
        real = self.rng.normal(size=(23, 3)) @ basis
        generated = self.rng.normal(size=(12, 3)) @ basis
        generated[4:] = generated[:1]
        self.assert_subsets_match(real, generated, [
            np.arange(9), [4, 5, 6], [0, 2, 1, 3], [0, 0, 2, 2, 3, 3],
        ])

    def test_constant_real_or_generated(self):
        x = self.rng.normal(size=(9, 11))
        self.assert_subsets_match(np.ones_like(x), x, [np.arange(9)])
        self.assert_subsets_match(x, np.ones_like(x) * 9, [np.arange(9), [0, 1]])

    def test_identical_and_joint_translation(self):
        x = self.rng.normal(size=(32, 13))
        ix = np.arange(len(x))[::-1]
        self.assertAlmostEqual(FixedReference(x).bind(x).fid(ix), 0.0, places=11)
        real = self.rng.normal(size=(41, 13))
        shifted = np.arange(13) * 200_000
        self.assert_subsets_match(real + shifted, x + shifted, [ix, [0, 2, 7]], atol=2e-9)
        translated = FixedReference(real + shifted).bind(x + shifted).fid(ix)
        self.assertAlmostEqual(translated, FixedReference(real).bind(x).fid(ix), places=8)

    def test_malformed_inputs(self):
        real = self.rng.normal(size=(5, 4))
        ref = FixedReference(real)
        model = ref.bind(real)
        for matrix in (real[:, :0], real[:1], real[0], real * np.nan, real + 1j):
            with self.subTest(shape=matrix.shape):
                with self.assertRaises(ValueError):
                    FixedReference(matrix)
                with self.assertRaises(ValueError):
                    ref.bind(matrix)
        with self.assertRaises(ValueError):
            ref.bind(real[:, :-1])
        for indices in ([], [0], [-1, 2], [1, 5], [1.5, 2.0], [True, False], [[0, 1]]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                model.fid(indices)


if __name__ == "__main__":
    unittest.main()
