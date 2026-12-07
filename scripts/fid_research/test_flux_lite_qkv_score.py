"""CPU regressions for the Lite shared/decomposed graph image FID gate."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import flux_lite_qkv_score as score


class SharedInputTests(unittest.TestCase):
    def test_gate_handles_ties_and_speed_boundary(self):
        scores = dict(shared=4., separate=5.)
        times = dict(shared=1.05, separate=1.)
        self.assertEqual(score.winner(scores, times), ('shared', 1.05))
        self.assertEqual(score.winner(dict(shared=5., separate=5.), times)[0], 'separate')
        self.assertEqual(score.winner(scores, dict(shared=1.05001, separate=1.))[0], 'separate')

    def test_paired_endpoint_and_interval_use_shared_minus_separate(self):
        ref = np.zeros((16, 32), dtype=np.float32)
        ref[:, 0] = np.arange(len(ref))
        separate, shared = ref.copy(), ref.copy()
        separate[:, 0] -= 3.
        shared[:, 0] += 1.
        scores, _, pairs = score.statistics(dict(separate=separate, shared=shared), ref)
        self.assertAlmostEqual(scores['separate'], 9.)
        self.assertAlmostEqual(scores['shared'], 1.)
        self.assertAlmostEqual(pairs['full']['difference'], -8.)
        np.testing.assert_allclose(pairs['approximate_t95'], [-8., -8.], atol=1e-10)
        np.testing.assert_array_equal(np.sort(np.ravel(pairs['omitted_indices'])), np.arange(16))

    def test_clock_rejects_changed_order_or_missing_replication(self):
        with TemporaryDirectory() as temporary, patch.object(score, 'OUT', Path(temporary)):
            out = Path(temporary)
            roots = {}
            for name in ('protocol', 'implementation', 'smoke'):
                p = out/(name+'.json')
                p.write_text('{}')
                roots[name] = score.digest(p)
            ids = [f'prompt{i}' for i in range(13)]
            rows = [dict(id=x) for x in ids]
            (out/'train').mkdir()
            (out/'train/render.json').write_text(json.dumps(dict(runtime={'renderer': 1})))
            rec = dict(**roots, runtime={'renderer': 1}, warmup_seconds=dict(shared=[1.]*3, separate=[2.]*3), rows=ids.copy(), warmups=3, schedule=score.public.SCHEDULE,
                       seconds=dict(shared=[1.]*10, separate=[2.]*10))
            p = out/'latency.json'
            p.write_text(json.dumps(rec))
            self.assertEqual(score.clock(rows), dict(shared=1., separate=2.))
            rec['rows'].reverse()
            p.write_text(json.dumps(rec))
            with self.assertRaisesRegex(ValueError, 'Unmatched'):
                score.clock(rows)
            rec['rows'].reverse()
            rec['seconds']['shared'].pop()
            p.write_text(json.dumps(rec))
            with self.assertRaisesRegex(ValueError, 'Invalid'):
                score.clock(rows)

    def test_holdout_failure_on_unbound_public_png(self):
        with TemporaryDirectory() as temp, patch.object(score.public, 'OUT', Path(temp)):
            p = Path(temp)
            (p/'lite').mkdir()
            for name in ('quality_design.json', 'lite/render.json'):
                (p/name).write_text('{}')
            evidence = dict(render=score.digest(p/'lite/render.json'), quality=score.digest(p/'quality_design.json'),
                            implementation=score.digest(score.public.SCORER), features='unused')
            (p/'extraction.json').write_text(json.dumps(evidence))
            img = p/'one.png'
            img.write_bytes(b'physical bytes')
            with patch.object(score.public, 'verify_render', return_value=[img]), patch.object(
                score, 'read_feature', return_value=(np.zeros((1, 2048), dtype=np.float32), {'image_hashes': ['stale']})
            ):
                with self.assertRaisesRegex(ValueError, 'PNGs differ'):
                    score.separate_holdout([dict(id='row')], {})


if __name__ == '__main__':
    unittest.main()
