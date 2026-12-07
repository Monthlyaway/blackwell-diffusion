"""CPU checks for the orientation and provenance of the held-out OAS selection endpoint."""
from copy import deepcopy
import unittest

import numpy as np
from scipy.stats import t

from oas_fid_outcome import policy_contrast
from pixart_poll_winner import paired_estimates


def scalar_fid(generated, real):
    return (generated.mean() - real.mean())**2 + (generated.std(ddof=1) - real.std(ddof=1))**2


class TestOasOutcome(unittest.TestCase):
    def setUp(self):
        self.labels = np.tile(np.arange(10), 3)
        position = np.arange(len(self.labels), dtype=float)[:, None]
        self.real = np.sin(position * .3) + .02 * position
        self.banks = {
            "secant_0": self.real * .92 + .05,
            "poll": self.real * 1.7 + .14 + (self.labels[:, None] == 2),
        }
        self.physical = {"poll": "packed-poll", "secant_0": "packed-secant"}
        self.archive = paired_estimates(self.banks["poll"], self.banks["secant_0"], self.real, self.labels)

    def contrast(self, oas, ordinary, archive=None):
        return policy_contrast({"ordinary": ordinary, "oas": oas}, self.physical, self.banks,
                               self.real, self.labels, self.archive if archive is None else archive)

    def test_policy_orientation_matches_scalar_fid_and_group_interval(self):
        for oas, ordinary in (("secant_0", "poll"), ("poll", "secant_0")):
            with self.subTest(oas=oas):
                result = self.contrast(oas, ordinary)
                candidate, original = self.banks[oas], self.banks[ordinary]
                a = scalar_fid(candidate, self.real)
                b = scalar_fid(original, self.real)
                self.assertAlmostEqual(result["full"]["candidate"]["fid"], a)
                self.assertAlmostEqual(result["full"]["original"]["fid"], b)
                self.assertAlmostEqual(result["full"]["delta"]["fid"], a-b)
                deleted = []
                for group in range(10):
                    keep = self.labels != group
                    deleted.append(scalar_fid(candidate[keep], self.real[keep])
                                   - scalar_fid(original[keep], self.real[keep]))
                np.testing.assert_allclose([row["delta"]["fid"] for row in result["leave_group_out"]], deleted)
                se = np.sqrt(.9 * np.sum(np.square(deleted - np.mean(deleted))))
                width = t.ppf(.975, 9) * se
                self.assertGreater(width, 0.)
                self.assertAlmostEqual(result["intervals"]["fid"]["delete_group_se"], se)
                np.testing.assert_allclose(result["intervals"]["fid"]["approximate_t95"], [a-b-width, a-b+width])

    def test_same_selection_preserves_absolute_endpoint_and_has_zero_delta(self):
        for arm in self.banks:
            with self.subTest(arm=arm):
                result = self.contrast(arm, arm)
                self.assertAlmostEqual(result["full"]["candidate"]["fid"], scalar_fid(self.banks[arm], self.real))
                self.assertEqual(result["full"]["candidate"], result["full"]["original"])
                for row in [result["full"], *result["leave_group_out"]]:
                    self.assertTrue(all(v == 0. for v in row["delta"].values()))
                for interval in result["intervals"].values():
                    self.assertEqual(interval["delete_group_se"], 0.)
                    self.assertEqual(interval["approximate_t95"], [0., 0.])

    def test_rejects_collapse_of_two_registered_physical_candidates(self):
        self.physical["secant_0"] = self.physical["poll"]
        with self.assertRaises(ValueError):
            self.contrast("secant_0", "poll")

    def test_rejects_changed_archive_even_when_selected_arms_coincide(self):
        paths = [
            ("full", "candidate", "generated_trace"),
            ("full", "delta", "fid"),
            ("leave_group_out", 3, "delta", "covariance_distance"),
            ("intervals", "fid", "approximate_t95", 0),
        ]
        for path in paths:
            with self.subTest(path=path):
                archive = deepcopy(self.archive)
                field = archive
                for key in path[:-1]:
                    field = field[key]
                field[path[-1]] += .1
                with self.assertRaises(ValueError):
                    self.contrast("poll", "poll", archive)


if __name__ == "__main__":
    unittest.main()
