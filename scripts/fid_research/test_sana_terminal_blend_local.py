import unittest

import numpy as np
import torch

import sana_terminal_blend_local as local


def guide(raw, coefficient):
    u, c = raw.float().unbind(0)
    return u + coefficient * (c - u)


def prompts(count, seed):
    rng = torch.Generator().manual_seed(seed)
    return [{key: torch.randn((20, 2, 4, 3), generator=rng).bfloat16()
             for key in (*local.RUNS, "teacher")} for _ in range(count)]


def fields(row):
    return {key: [guide(row[key][i], 4.5).double() for i in (-2, -1)]
            for key in (*local.RUNS, "teacher")}


def direct(rows, w):
    errors = {key: [] for key in (*local.RUNS, "repeat", "two_draw_mean")}
    for row in rows:
        v = fields(row)
        blends = {key: new + w*(old - new) for key, (old, new) in v.items() if key != "teacher"}
        for key in local.RUNS:
            errors[key].append((blends[key] - v["teacher"][-1]).square().mean().item())
        a, b = (blends[key] for key in local.RUNS)
        errors["repeat"].append(0.5 * (a - b).square().mean().item())
        errors["two_draw_mean"].append(((a + b)*0.5 - v["teacher"][-1]).square().mean().item())
    return {key: float(np.mean(values)) for key, values in errors.items()}


class TerminalBlendLocalTest(unittest.TestCase):
    def test_fit_optima_against_independent_vertex(self):
        rows = prompts(8, 17)
        stats = [local.row_stats(row, guide) for row in rows]
        fit = local.fit(stats)
        samples = [direct(rows, w) for w in (-1., 0., 1.)]
        for key in ("mse", "repeat"):
            left, center, right = [
                (s["native"] + s["native_repeat"]) / 2 if key == "mse" else s["repeat"]
                for s in samples]
            vertex = (left - right) / (2*(right + left - 2*center))
            self.assertAlmostEqual(fit[key], np.clip(vertex, *local.BOUNDS), places=12)
        with self.assertRaises(ValueError):
            local.fit(stats[:-1])

    def test_frozen_heldout_score_and_mechanism(self):
        training = [local.row_stats(r, guide) for r in prompts(8, 9)]
        weights = dict(stock=0., previous=1., **local.fit(training))
        rows = prompts(5, 10)
        report = local.evaluate([local.row_stats(r, guide) for r in rows], weights)
        mech = report["mechanism"]
        e19, trend, cross = [], [], []
        for row in rows:
            v = fields(row)
            prev, curr = v["teacher"]
            trend.append((prev-curr).square().mean().item())
            for key in local.RUNS:
                e19.append((v[key][0]-prev).square().mean().item())
            a = v["native"][0] - v["native_repeat"][0]
            b = v["native"][1] - v["native_repeat"][1]
            cross.append(0.5*(a*b).mean().item())
        self.assertAlmostEqual(mech["previous_same_state_teacher_mse"], np.mean(e19))
        self.assertAlmostEqual(mech["teacher_trend_mse"], np.mean(trend))
        self.assertAlmostEqual(mech["terminal_previous_repeat_half_dot"], np.mean(cross))
        for name, w in weights.items():
            actual, expected = report["scores"][name], direct(rows, w)
            for key in local.RUNS:
                self.assertAlmostEqual(actual["teacher_mse_by_draw"][key], expected[key])
            self.assertAlmostEqual(actual["repeat_half_mse"], expected["repeat"])
            self.assertAlmostEqual(actual["two_draw_mean_teacher_mse"], expected["two_draw_mean"])
            self.assertAlmostEqual(actual["teacher_mse"] - mech["terminal_same_state_teacher_mse"],
                                   actual["mse_change_from_stock"])
            self.assertAlmostEqual(actual["mse_change_from_stock"],
                                   sum(value for key, value in actual.items() if key.endswith("_contribution")))

    def test_limits_and_flat_repeat(self):
        for previous_target, expected in ((3., 1.), (-3., -0.5), (0.25, 0.25)):
            rows = prompts(8, 2)
            for r in rows:
                for key in local.RUNS:
                    r[key][-2].fill_(1.)
                    r[key][-1].zero_()
                r["teacher"][-1].fill_(previous_target)
            stats = [local.row_stats(r, guide) for r in rows]
            self.assertEqual(local.fit(stats), {"mse": expected, "repeat": 0.0})
            self.assertEqual(local.fit(stats, bounded=False)["mse"], previous_target)
        for key in local.RUNS:
            for r in rows:
                r[key][-2].zero_()
        self.assertEqual(local.fit([local.row_stats(r, guide) for r in rows])["mse"], 0.0)


if __name__ == "__main__":
    unittest.main()
