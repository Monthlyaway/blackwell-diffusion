"""CPU regressions for measured fused FID, historical control eligibility and co-session clocks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import flux_lite_fused_score as score


class WideGemmScores(unittest.TestCase):
    def test_incumbent_and_strict_fid_gate(self):
        # Shared can outperform fused while fused still improves on the registered separate incumbent.
        f = dict(shared=2., fused=3., separate=4.)
        t = dict(shared=.9, fused=1.05, separate=1.)
        self.assertEqual(score.choice(f, t), ('fused', 1.05))
        self.assertEqual(score.choice(dict(f, fused=4.), t)[0], 'separate')
        self.assertEqual(score.choice(f, dict(t, fused=1.050001))[0], 'separate')

    def test_fused_paired_difference_to_each_available_control(self):
        ref = np.zeros((16, 32), dtype=np.float32)
        ref[:, 0] = np.arange(16)
        sep, shared, fused = ref.copy(), ref.copy(), ref.copy()
        sep[:,0] += 3.
        shared[:,0] += 2.
        fused[:,0] -= 1.
        v = score.endpoints(dict(fused=fused, separate=sep, shared=shared), ref)
        for arm, difference in [('shared',-3.),('separate',-8.)]:
            record = v['paired_fused_minus_control'][arm]
            self.assertAlmostEqual(record['full']['difference'], difference)
            np.testing.assert_allclose(record['approximate_t95'], [difference]*2, atol=1e-9)
        held = score.endpoints(dict(fused=fused, separate=sep), ref)
        self.assertEqual(set(held['paired_fused_minus_control']), {'separate'})

    def test_absent_shared_holdout_reuses_only_separate(self):
        with TemporaryDirectory() as tmp, patch.object(score, 'PRIOR', Path(tmp)):
            prior = Path(tmp)
            selected = prior/'selection.json'
            selected.write_text('{}')
            negative = dict(selection=score.digest(selected), winner='separate', new_holdout_images=0)
            (prior/'confirmation.json').write_text(json.dumps(negative))
            with patch.object(score.shared, 'separate_holdout', return_value=('array','bank')), patch.object(
                score.shared, 'physical', side_effect=AssertionError('Generated an ineligible shared control')
            ):
                arrays, source = score.historical_holdout([], None, None, {}, 'separate')
                self.assertEqual(arrays, {'separate':'array'})
                self.assertEqual(source, {'separate':'bank'})
                (prior/'confirmation.json').write_text(json.dumps(dict(negative, new_holdout_images=1)))
                with self.assertRaisesRegex(ValueError, 'Unexpected shared'):
                    score.historical_holdout([], None, None, {}, 'separate')

    def test_latin_timing_rotation_and_first13_quality_binding(self):
        with TemporaryDirectory() as tmp, patch.object(score, 'OUT', Path(tmp)):
            p = Path(tmp)
            (p/'train').mkdir()
            rows = [dict(id=i) for i in range(13)]
            (p/'train/render.json').write_text(json.dumps(dict(runtime={'test':True}, arms={'fused':rows})))
            roots = dict(protocol='p', implementation='i', smoke='s')
            names = score.ARMS
            orders = [list(names[i%3:] + names[:i%3]) for i in range(13)]
            clock = dict(**roots, rows=list(range(13)), runtime={'test':True}, schedule=score.shared.public.SCHEDULE,
                         warmups=3, seconds={a:[1.]*10 for a in names}, warmup_seconds={a:[1.]*3 for a in names},
                         orders=orders, quality_pngs={'fused':rows})
            path = p/'latency.json'
            path.write_text(json.dumps(clock))
            self.assertEqual(score.clock(rows, roots), dict.fromkeys(names,1.))
            path.write_text(json.dumps(dict(clock, orders=orders[::-1])))
            with self.assertRaisesRegex(ValueError, 'timing order'):
                score.clock(rows, roots)
            path.write_text(json.dumps(dict(clock, quality_pngs={'fused':rows[::-1]})))
            with self.assertRaisesRegex(ValueError, 'clock inputs'):
                score.clock(rows, roots)


if __name__ == '__main__':
    unittest.main()
