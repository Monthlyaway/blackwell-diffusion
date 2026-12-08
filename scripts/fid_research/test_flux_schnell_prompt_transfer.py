import unittest

import numpy as np

import flux_prompt_response as policy
from flux_schnell_prompt_transfer import select_mask
from flux_schnell_prompt_verify import fit_check


class CrossModelReplay(unittest.TestCase):
    def test_report_both_selected_static_and_dynamic_research_arm(self):
        candidate = np.array([True, False, True])
        np.testing.assert_array_equal(select_mask('adaptive',candidate),candidate)
        np.testing.assert_array_equal(select_mask('unit',candidate),[False]*3)
        np.testing.assert_array_equal(select_mask('challenger',candidate),[True]*3)
        with self.assertRaises(ValueError):
            select_mask('missing',candidate)

    def test_factor_svd_recovers_per_prompt_fid_even_when_local_fit_is_small(self):
        rng = np.random.default_rng(6297)
        x = rng.normal(size=(12,7))
        real = rng.normal(size=(30,18))
        unit = rng.normal(size=(12,18))
        challenger = unit + rng.normal(size=unit.shape)/2
        ids = [str(i) for i in range(len(x))]
        local = policy.fit(x,unit,challenger,real,ids)
        proof = fit_check(local,ids,dict(unit=unit,challenger=challenger,pooled_clip=x),real)
        self.assertEqual(proof['winner'],local['winner'])
        self.assertLess(proof['maximum_error'],1e-8)
        self.assertEqual(proof['single_image_replacements'],96)
