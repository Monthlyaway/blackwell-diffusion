from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import flux_dev_prompt_gain_fid as exp


class PromptGainFID(unittest.TestCase):
    def test_rows_select_exactly_one_physical_endpoint(self):
        x = np.arange(20).reshape(4, 5).astype(np.float32)
        banks = dict(unit=x,challenger=10-x)
        mask = np.array([True,False,False,True])
        result = exp.routed(banks,mask)
        np.testing.assert_array_equal(result[mask], (10-x)[mask])
        np.testing.assert_array_equal(result[~mask], x[~mask])
        self.assertEqual(result.dtype, x.dtype)
        for bad in ([1,0,0,1], [True], [[True,False],[False,True]]):
            with self.assertRaises(ValueError):
                exp.routed(banks,bad)

    def test_static_alias_and_both_paired_reference_policies(self):
        rng = np.random.default_rng(2456)
        unit,challenger,real = rng.normal(size=(3,32,9))
        large = rng.normal(size=(67,9))
        banks = dict(unit=unit,challenger=challenger,reference=real)
        adaptive = np.arange(32) % 2 == 1
        scores,paired,fixed = exp.holdout_reports(banks,large,adaptive,np.zeros(32,dtype=bool))
        self.assertEqual(scores['matched_real128']['unit'], scores['matched_real128']['selected'])
        self.assertEqual(paired['selected_minus_unit']['approximate_t95'],[0.,0.])
        self.assertEqual(fixed['selected_minus_unit']['approximate_t95'],[0.,0.])
        result = paired['adaptive_minus_challenger']
        omit = result['omitted_indices'][0]
        keep = np.ones(32,dtype=bool)
        keep[omit] = False
        routed = np.stack([c if m else u for m,u,c in zip(adaptive,unit,challenger,strict=True)])
        for ref,expected in [(real[keep],result['leave_group_out_delta'][0]),
                             (large,fixed['adaptive_minus_challenger']['deleted'][0])]:
            self.assertAlmostEqual(exp.gaussian_fid(routed[keep],ref)-exp.gaussian_fid(challenger[keep],ref), expected)

    def test_rejects_new_fit_after_first_generation(self):
        with TemporaryDirectory() as path, patch.object(exp,'DONOR',Path(path)):
            exp.before_generation()
            (exp.DONOR/'extra128').mkdir()
            (exp.DONOR/'extra128/execution.json').touch()
            with self.assertRaises(ValueError):
                exp.before_generation()


if __name__ == '__main__':
    unittest.main()
