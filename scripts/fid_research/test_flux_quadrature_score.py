"""CPU regressions for quadrature selection and matched two-precision confirmation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import flux_quadrature_score as s


class QuadratureScores(unittest.TestCase):
    def test_tie_order_independent_of_json_order(self):
        tied = {key: 6. for key in reversed(s.ALPHA)}
        self.assertEqual(s.decision(tied), 'stock')
        tied['plus'] = tied['half_plus'] = tied['half_minus'] = 4.
        self.assertEqual(s.decision(tied), 'half_minus')
        with self.assertRaisesRegex(ValueError, 'Invalid'):
            s.decision(dict(tied, plus=float('nan')))

    def test_joint_precision_and_correction_contrasts(self):
        y = np.zeros((16,32), dtype=np.float32)
        y[:,0] = np.arange(len(y))
        banks = {}
        for k, shift in zip(s.HELD, [3.,1.,2.,1.], strict=True):
            banks[k] = y.copy()
            banks[k][:,0] += shift
        v = s.contrasts(banks, y)
        self.assertTrue(v['both_measured_fids_lower'])
        self.assertAlmostEqual(v['corrected_minus_stock']['native']['full']['difference'], -8.)
        self.assertAlmostEqual(v['corrected_minus_stock']['bf16']['full']['difference'], -3.)
        self.assertAlmostEqual(v['native_minus_bf16']['stock']['full']['difference'], 5.)
        interaction = v['native_minus_bf16_correction_effect']
        self.assertAlmostEqual(interaction['delta'], -5.)
        np.testing.assert_allclose(interaction['approximate_t95'], [-5.,-5.], atol=1e-9)
        banks['bf16_corrected'] = banks['bf16_stock'].copy()
        self.assertFalse(s.contrasts(banks, y)['both_measured_fids_lower'])

    def test_joint_deletions_cancel_common_prompt_variation(self):
        rng = np.random.default_rng(15)
        y = rng.normal(size=(32, 48))
        stock, corrected = rng.normal(size=y.shape), rng.normal(size=y.shape)
        v = s.contrasts(dict(native_stock=stock, native_corrected=corrected, bf16_stock=stock, bf16_corrected=corrected), y)
        self.assertGreater(v['corrected_minus_stock']['native']['delete_group_se'], 0.)
        self.assertEqual(v['native_minus_bf16_correction_effect']['approximate_t95'], [0.,0.])

    def test_clocks_cannot_swap_precision_arms_or_prompts(self):
        with TemporaryDirectory() as tmp, patch.object(s,'OUT',Path(tmp)), patch.object(s,'ROOT',Path(tmp)):
            folder = Path(tmp)
            (folder/'holdout').mkdir()
            selection = folder/'selection.json'
            selection.write_text('{}')
            rows = [dict(id=i) for i in range(13)]
            entries = {arm:[dict(id=i,arm=arm) for i in range(13)] for arm in s.HELD}
            (folder/'holdout/render.json').write_text(json.dumps(dict(arms=entries)))
            roots = dict(protocol='p', geometry='g', implementation='i')
            orders = [list(s.ARMS if i%2 == 0 else reversed(s.ARMS)) for i in range(13)]
            clock = dict(**roots, selection=s.digest(selection), rows=list(range(13)),orders=orders,
                         pngs={a:entries['native_'+a] for a in s.ARMS}, warmup_seconds={a:[1.]*3 for a in s.ARMS},
                         seconds={a:[2.]*10 for a in s.ARMS})
            file=folder/'latency_native.json'
            file.write_text(json.dumps(clock))
            self.assertEqual(s.timing('native', rows, roots)['corrected_to_stock_ratio'], 1.)
            file.write_text(json.dumps(dict(clock, pngs={a:entries['bf16_'+a] for a in s.ARMS})))
            with self.assertRaisesRegex(ValueError, 'clock-to-PNG'):
                s.timing('native', rows, roots)
            file.write_text(json.dumps(dict(clock, orders=[orders[0]]*13)))
            with self.assertRaisesRegex(ValueError, 'clock-to-PNG'):
                s.timing('native', rows, roots)


if __name__ == '__main__':
    unittest.main()
