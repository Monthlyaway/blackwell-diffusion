"""Independent dense covariance checks for the native checkpoint routing experiment."""
import itertools
import unittest

import numpy as np

from historical_routing_fid import mixture_terms, route_indices, simplex


def psd_sqrt(matrix):
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    tolerance = np.finfo(float).eps * len(values) * max(values.max(), 1) * 10
    if values.min() < -tolerance:
        raise ValueError("Expected a positive semidefinite covariance")
    return (vectors * np.sqrt(np.where(values > tolerance, values, 0))) @ vectors.T


def dense_terms(bank, real, probabilities):
    """Sum within- and between-endpoint covariances in feature coordinates."""
    n = len(real)
    probabilities = np.asarray(probabilities)
    means = bank.mean(axis=1)
    overall = probabilities @ means
    within = sum(weight * np.cov(x, rowvar=False) for weight, x in zip(probabilities, bank, strict=True))
    between = sum(
        weight * np.outer(delta, delta)
        for weight, delta in zip(probabilities, means - overall, strict=True)
    )
    generated = within + (n / (n - 1)) * between
    reference = np.cov(real, rowvar=False)
    root = psd_sqrt(reference)
    cross = np.trace(psd_sqrt(root @ generated @ root))
    mean_term = np.square(overall - real.mean(axis=0)).sum()
    covariance_term = np.trace(generated) + np.trace(reference) - 2 * cross
    return dict(fid=mean_term + covariance_term, mean_squared_distance=mean_term,
                generated_trace=np.trace(generated), reference_trace=np.trace(reference),
                covariance_distance=covariance_term, cross_root_trace=cross)


class HistoricalRoutingFID(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261207)
        self.real = rng.normal(size=(11, 4))
        self.bank = rng.normal(size=(3, *self.real.shape)) + np.array([0, 2, -1.5])[:, None, None]

    def assert_terms(self, observed, expected, atol=1.e-9):
        for key, value in expected.items():
            with self.subTest(term=key):
                np.testing.assert_allclose(observed[key], value, rtol=0, atol=atol)

    def test_quarter_simplex_covers_every_point_once_with_static_first(self):
        expected = {p for p in itertools.product(range(5), repeat=3) if sum(p) == 4}
        first = [tuple(p) for p in simplex()]
        self.assertEqual(first, [tuple(p) for p in simplex()])
        self.assertEqual(len(first), 15)
        self.assertEqual(set(first), expected)
        self.assertEqual(set(first[:3]), {(4, 0, 0), (0, 4, 0), (0, 0, 4)})

    def test_weighted_terms_match_dense_moments_at_all_points(self):
        for counts in simplex():
            with self.subTest(counts=counts):
                p = np.array(counts) / 4
                self.assert_terms(mixture_terms(self.bank, self.real, p), dense_terms(self.bank, self.real, p))

    def test_rank_deficient_routed_rows_and_inactive_endpoints(self):
        rng = np.random.default_rng(55)
        bank = rng.normal(size=(3, 6, 12))
        real = rng.normal(size=(6, 12))
        prompts = [f"row {j}" for j in range(len(real))]
        labels = route_indices(prompts, "dense-ordinary-fid", (1, 2, 1))
        selected = bank[labels, np.arange(len(real))]
        panel = np.stack([bank[0], selected, bank[2]])
        observed = mixture_terms(panel, real, np.array([0., 1., 0.]))
        self.assert_terms(observed, dense_terms(selected[None], real, [1.]), atol=1.e-7)

    def test_duplicate_endpoints_preserve_ordinary_fid_for_any_routing(self):
        duplicate = np.repeat(self.bank[1:2], 3, axis=0)
        expected = dense_terms(self.bank[1:2], self.real, [1.])
        self.assert_terms(mixture_terms(duplicate, self.real, np.array([.25, .5, .25])), expected)

    def test_moment_fid_differs_from_exact_expected_routed_fid(self):
        rng = np.random.default_rng(10)
        n, d = 4, 7
        active = rng.normal(size=(2, n, d))
        real = rng.normal(size=(n, d))
        bank = np.concatenate([active, active[:1]], axis=0)
        moment = mixture_terms(bank, real, np.array([.5, .5, 0.]))
        ordinary = []
        for labels in itertools.product(range(2), repeat=n):
            selected = active[list(labels), np.arange(n)]
            self.assertEqual(np.linalg.matrix_rank(np.cov(selected.T)), n - 1)
            ordinary.append(dense_terms(selected[None], real, [1.])["fid"])
        self.assertEqual(np.linalg.matrix_rank(np.cov(active.reshape(2*n, d).T)), d)
        self.assert_terms(moment, dense_terms(active, real, [.5, .5]), atol=1.e-7)
        self.assertGreater(np.mean(ordinary) - moment["fid"], 0.6)

    def test_routes_depend_only_on_prompt_salt_and_simplex(self):
        prompts = [f"museum photograph {i}" for i in range(128)]
        prompts += [prompts[0], prompts[11]]
        for counts in ((0, 1, 3), (2, 0, 2), (1, 3, 0), (0, 4, 0)):
            with self.subTest(counts=counts):
                labels = np.asarray(route_indices(prompts, "test-salt", counts))
                self.assertTrue(np.issubdtype(labels.dtype, np.integer))
                self.assertEqual(labels.shape, (len(prompts),))
                self.assertEqual(set(labels), set(np.flatnonzero(counts)))
                np.testing.assert_array_equal(labels[-2:], labels[[0, 11]])
                np.testing.assert_array_equal(route_indices(prompts[::-1], "test-salt", counts), labels[::-1])
                np.testing.assert_array_equal(route_indices(prompts, "test-salt", counts), labels)
        self.assertFalse(np.array_equal(route_indices(prompts, "salt-A", (2, 2, 0)),
                                        route_indices(prompts, "salt-B", (2, 2, 0))))


if __name__ == "__main__":
    unittest.main()
