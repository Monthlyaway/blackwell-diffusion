"""CPU numerical and prospective-isolation checks for the finite-size PixArt forecast."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import pixart_kv_forecast5000 as study


def sample_panel():
    rows, sessions = [], []
    for session, count in (('older', 8), ('newer', 4)):
        for category in ('animals', 'indoor', 'plants'):
            for k in range(count):
                rows.append({'id': f'img-{session}-{category}-{k}', 'category': category})
                sessions.append(session)
    return rows, sessions


class KVForecast(unittest.TestCase):
    def test_complements_are_balanced_in_each_session_category_cell(self):
        rows, sessions = sample_panel()
        splits = study.splits(rows, sessions)
        self.assertEqual(len(splits), 16)
        totals = Counter((session, row['category']) for row, session in zip(rows, sessions))
        all_indices = set(range(len(rows)))
        signatures = set()
        for first, second in splits:
            first, second = list(first), list(second)
            self.assertEqual(len(first), len(rows) // 2)
            self.assertEqual(len(second), len(first))
            self.assertEqual(set(first) | set(second), all_indices)
            self.assertFalse(set(first) & set(second))
            for half in (first, second):
                self.assertTrue(all(isinstance(i, (int, np.integer)) for i in half))
                counts = Counter((sessions[i], rows[i]['category']) for i in half)
                self.assertEqual(counts, {cell: n // 2 for cell,n in totals.items()})
            signatures.add(frozenset((frozenset(first), frozenset(second))))
        self.assertEqual(len(signatures), 16)

    def test_assignments_are_keyed_on_ids_and_repeatable(self):
        rows, sessions = sample_panel()

        def id_sets(panel, sources):
            return [(set(panel[i]['id'] for i in a), set(panel[i]['id'] for i in b))
                    for a,b in study.splits(panel, sources)]

        original = id_sets(rows, sessions)
        self.assertEqual(id_sets(rows, sessions), original)
        order = np.random.default_rng(177).permutation(len(rows))
        shuffled_rows = [rows[i] for i in order]
        shuffled_sessions = [sessions[i] for i in order]
        self.assertEqual(id_sets(shuffled_rows, shuffled_sessions), original)

    def test_inverse_sample_size_fit_targets_finite_5000_and_preserves_sign(self):
        # Generate exact deltas from a known affine law in 1/n, both slope signs and a zero slope.
        for limit, slope in ((-.025, 90.), (.25, -400.), (-.4, 0.)):
            with self.subTest(limit=limit, slope=slope):
                d1200, d600 = limit + slope/1200, limit + slope/600
                out = study.forecasts(d1200, d600)
                self.assertEqual(set(out), {'carry', 'inverse_n'})
                self.assertEqual(out['carry'], d1200)
                self.assertAlmostEqual(out['inverse_n'], limit + slope/5000, places=13)
                if slope:
                    self.assertNotAlmostEqual(out['inverse_n'], limit)

    def test_absolute_error_and_three_valued_sign(self):
        predictions = {'carry': -1.75, 'inverse_n': 0.0}
        for actual in (-2., 0., .75):
            result = study.comparison(predictions, actual)
            self.assertEqual(set(result), set(predictions))
            for method, prediction in predictions.items():
                self.assertEqual(result[method]['prediction'], prediction)
                self.assertEqual(result[method]['abs_error'], abs(prediction - actual))
                self.assertEqual(result[method]['sign_match'], np.sign(prediction) == np.sign(actual))

    def test_reject_scored_final_before_forecast_freeze(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            features = root/'ordinary'/'features'
            features.mkdir(parents=True)
            (root/'ordinary'/'rows').mkdir()
            (root/'ordinary'/'rows'/'row1.json').write_text('{}')
            study.check_unscored(root)
            for marker in (features/'half_keys_values.npz', root/'confirmation.json', root/'completion.json'):
                with self.subTest(marker=marker.name):
                    marker.write_bytes(b'blocked')
                    with self.assertRaises((ValueError, RuntimeError, FileExistsError)):
                        study.check_unscored(root)
                    marker.unlink()
                    study.check_unscored(root)

    def test_compare_waits_for_linked_completion_and_checks_contrast_orientation(self):
        def put(path, data):
            path.write_text(json.dumps(data))

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, final, parent = root/'out', root/'final', root/'source.json'
            out.mkdir()
            (final/'ordinary/features').mkdir(parents=True)
            put(out/'protocol.json', {'fixture': True})
            dev = {a: {'fid': v} for a, v in zip(study.pool.ARMS, [10., 9., 13.])}
            observed = {a: {'fid': v} for a, v in zip(study.pool.ARMS, [6., 9., 12.])}
            source = {'scores': dev}
            put(parent, source)
            fore = {}
            paired = {}
            for a, b in study.PAIRS:
                d = dev[a]['fid'] - dev[b]['fid']
                fore[a+'_minus_'+b] = dict(candidate=a,control=b,mean_delta600=d+1.,**study.forecasts(d,d+1.))
                ra = 'fid' if a == study.HALF else a
                rb = 'fid' if b == study.HALF else b
                delta = observed[a]['fid'] - observed[b]['fid']
                paired[ra+'_minus_'+rb] = dict(candidate=a,control=b,delta=delta,approximate_t95=[delta-1.,delta+1.])
            put(out/'forecast.json',dict(protocol_sha256=study.digest(out/'protocol.json'),source_sha256=study.digest(parent),predictions=fore))
            markers={name:final/(name+'.json') for name in ('selection','protocol','latency','execution')}
            for path in markers.values():
                put(path, {'file': path.name})
            banks = {}
            for k in ('reference', *study.pool.ARMS):
                file = final/'ordinary/features'/(k+'.npz')
                file.write_bytes(k.encode())
                banks[k] = study.digest(file)
            score = dict(n=5000,run=study.digest(markers['execution']),roles=study.ROLES,scores=observed,
                         latency_sha256=study.digest(markers['latency']),selection_sha256=study.digest(markers['selection']),
                         feature_sha256=banks,contrasts=paired)
            put(final/'confirmation.json', score)
            receipt = dict(status='measured',n=5000,run=score['run'],latency_sha256=score['latency_sha256'],
                           selection_sha256=score['selection_sha256'],protocol_sha256=study.digest(markers['protocol']),
                           confirmation_sha256=study.digest(final/'confirmation.json'))
            with patch.multiple(study, OUT=out, FINAL=final, PARENT=parent), patch.object(study, 'register',return_value=(None,None,None,source)), redirect_stdout(StringIO()):
                study.compare_final()
                self.assertFalse((out/'outcome.json').exists())
                put(final/'completion.json', receipt)
                study.compare_final()
                result = study.read(out/'outcome.json')
                key = study.HALF+'_minus_'+study.BASE
                self.assertEqual(result['contrasts'][key]['actual'], 3.)
                self.assertEqual(result['contrasts'][key]['methods']['carry']['abs_error'], 4.)
                self.assertFalse(result['contrasts'][key]['methods']['carry']['sign_match'])
                self.assertEqual(result['contrasts'][study.BASE+'_minus_'+study.MIXED]['actual'], -6.)
                score['contrasts']['fid_minus_'+study.BASE]['delta'] *= -1
                put(final/'confirmation.json', score)
                receipt['confirmation_sha256'] = study.digest(final/'confirmation.json')
                put(final/'completion.json',receipt)
                with self.assertRaisesRegex(ValueError,'does not reproduce'):
                    study.compare_final()


if __name__ == '__main__':
    unittest.main()
