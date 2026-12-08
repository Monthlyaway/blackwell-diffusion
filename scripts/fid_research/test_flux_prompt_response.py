import unittest

import numpy as np

from flux_prompt_response import fit, fit_linear, predict, replacement_costs, response
from sana_budget_fid_math import FixedReference
from verify_deployment_table import gaussian_fid


class ReplacementFID(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(717)
        self.unit = rng.normal(size=(12, 7))
        self.challenger = self.unit + rng.normal(size=self.unit.shape) / 3
        self.real = rng.normal(size=(24, 7))
        self.text = rng.normal(size=(12, 6))
        self.ids = [f"prompt-{i}" for i in range(12)]

    def test_each_switched_image_equals_independent_full_fid(self):
        rows = np.arange(len(self.unit))
        bank = FixedReference(self.real).bind(np.vstack((self.unit, self.challenger)))
        costs, forward, reverse = replacement_costs(bank, rows, rows + len(rows))
        unit_fid = gaussian_fid(self.unit, self.real)
        challenger_fid = gaussian_fid(self.challenger, self.real)
        for i in rows:
            unit, challenger = self.unit.copy(), self.challenger.copy()
            unit[i], challenger[i] = self.challenger[i], self.unit[i]
            self.assertAlmostEqual(forward[i], gaussian_fid(unit, self.real) - unit_fid)
            self.assertAlmostEqual(reverse[i], challenger_fid - gaussian_fid(challenger, self.real))
        np.testing.assert_allclose(costs, (forward + reverse) * len(rows) / 2)

    def test_out_of_fold_decisions_do_not_use_the_folds_images(self):
        original = fit(self.text, self.unit, self.challenger, self.real, self.ids)
        valid = np.array(original["folds"]) == 2
        unit = self.unit.copy()
        unit[valid] *= -2
        modified = fit(self.text, unit, self.challenger, self.real, self.ids)
        np.testing.assert_allclose(np.array(modified["oof_predicted_cost"])[valid],
                                   np.array(original["oof_predicted_cost"])[valid], atol=1e-12)
        assigned = np.array(original["oof_predicted_cost"]) < 0
        self.assertAlmostEqual(original["oof_scores"]["adaptive"],
                               gaussian_fid(np.where(assigned[:, None], self.challenger, self.unit), self.real))
        self.assertEqual(predict(original["model"], self.text).dtype, np.bool_)

    def test_no_route_for_identical_images_or_tied_model(self):
        same = fit(self.text, self.unit, self.unit, self.real, self.ids)
        self.assertEqual(same["winner"], "unit")
        self.assertFalse(predict(same["model"], self.text).any())
        zero = fit_linear(self.text, np.zeros(len(self.text)))
        np.testing.assert_array_equal(response(self.text, zero), 0)

    def test_equivalent_text_units_and_affine_coordinates(self):
        costs = np.linspace(-.4, .5, len(self.text))
        model = fit_linear(self.text, costs)
        move = self.text * 3 + 8
        np.testing.assert_allclose(response(self.text, model), response(move, fit_linear(move, costs)))
        flat = np.full_like(self.text, 2.)
        np.testing.assert_allclose(response(flat, fit_linear(flat, costs)), costs.mean())
