"""CPU checks for the PixArt midpoint predictions using explicit dense Gaussian moments."""
import unittest

import numpy as np

import pixart_query_midpoint100 as midpoint


def dense_moment_fid(left, right, real):
    """Form a small d × d covariance and evaluate the symmetric Bures square root."""
    n = len(left)
    left_mean, right_mean = left.mean(axis=0), right.mean(axis=0)
    mean = (left_mean + right_mean) / 2
    mean_difference = left_mean - right_mean
    covariance = (np.cov(left.T, ddof=1) + np.cov(right.T, ddof=1)) / 2
    covariance += n / (4 * (n - 1)) * np.outer(mean_difference, mean_difference)
    ref_covariance = np.cov(real.T, ddof=1)
    eigenvalues, eigenvectors = np.linalg.eigh(ref_covariance)
    root = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T
    cross_term = np.sqrt(np.linalg.eigvalsh(root @ covariance @ root)).sum()
    mean_term = np.square(mean - real.mean(axis=0)).sum()
    covariance_term = np.trace(covariance) + np.trace(ref_covariance) - 2 * cross_term
    return dict(fid=mean_term + covariance_term, mean_squared_distance=mean_term,
                covariance_distance=covariance_term, generated_trace=np.trace(covariance),
                reference_trace=np.trace(ref_covariance), cross_root_trace=cross_term)


class MidpointNumerics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2048)
        self.left = rng.normal(size=(9, 3))
        self.right = (np.square(self.left) + self.left[:, [1, 2, 0]]
                      + np.array([-2.0, 1.5, 3.0]))
        self.real = rng.normal(size=self.left.shape) + np.array([0.25, 0.0, -0.9])

    def assert_terms_agree(self, result, expected):
        self.assertEqual(set(expected), set(result))
        for key, value in expected.items():
            with self.subTest(term=key):
                self.assertAlmostEqual(result[key], value, places=11)

    def test_finite_sample_mixture_matches_dense_gaussian(self):
        result = midpoint.moment_mixture(self.left, self.right, self.real)
        expected = dense_moment_fid(self.left, self.right, self.real)
        self.assert_terms_agree(result, expected)
        # Treating the stacked rows as 2n independent images would use 2n-1.
        naive_trace = np.trace(np.cov(np.concatenate([self.left, self.right]).T))
        self.assertGreater(abs(naive_trace - result["generated_trace"]), 0.1)

    def test_identical_endpoints_recover_the_original_unbiased_covariance(self):
        result = midpoint.moment_mixture(self.left, self.left, self.real)
        self.assert_terms_agree(result, dense_moment_fid(self.left, self.left, self.real))
        self.assertAlmostEqual(result["generated_trace"], np.trace(np.cov(self.left.T)), places=12)

    def test_raw_moments_ignore_row_permutation_but_paired_prediction_changes(self):
        right_reordered = np.roll(self.right, 1, axis=0)
        expected = dense_moment_fid(self.left, self.right, self.real)
        self.assert_terms_agree(midpoint.moment_mixture(self.left, right_reordered, self.real), expected)
        paired = (self.left + self.right) / 2
        shuffled = (self.left + right_reordered) / 2
        self.assertGreater(abs(dense_moment_fid(paired, paired, self.real)["fid"]
                               - dense_moment_fid(shuffled, shuffled, self.real)["fid"]), 0.1)

    def test_all_three_saved_gain_midpoints_and_float32_tie(self):
        center = np.array([0.5, 0.5])
        # full_0 lies half an ulp below the exact midpoint. Round-to-nearest-even
        # on the two already-rounded endpoints selects the FP32 neighbor above it.
        examples = [
            ([0.75, 0.5031512379646301], [1., 0.506302535533905], [0., -.5], False),
            ([0.25, 0.4308125376701355], [0., 0.3616250455379486], [0., .5], True),
            ([0.29018935561180115, 0.25], [0.0803786963224411, 0.], [.25, 0.], True),
        ]
        for actual, end, signed_ulp, matches_rounded in examples:
            with self.subTest(gain=actual):
                result = midpoint.gain_midpoint(center, actual, end)
                exact = (center + end) / 2
                np.testing.assert_array_equal(result["exact_midpoint"], exact)
                np.testing.assert_array_equal(result["actual"], actual)
                np.testing.assert_array_equal(result["signed_error"], np.asarray(actual) - exact)
                np.testing.assert_array_equal(result["signed_float32_ulp"], signed_ulp)
                np.testing.assert_array_equal(result["rounded_float32_midpoint"], exact.astype(np.float32))
                self.assertEqual(result["equals_rounded_float32_midpoint"], matches_rounded)

    def test_order_and_regret_use_the_observed_midpoint_fids(self):
        actual = dict(secant=1.0, full=1.2, terminal=1.7)
        result = midpoint.ranking(actual, dict(terminal=3.0, secant=2.0, full=1.0))
        self.assertEqual(result["order"], ["full", "secant", "terminal"])
        self.assertEqual(result["chosen"], "full")
        self.assertAlmostEqual(result["true_fid_regret"], 0.2)
        self.assertEqual((result["correct_pairs"], result["total_pairs"]), (2, 3))


if __name__ == "__main__":
    unittest.main()
