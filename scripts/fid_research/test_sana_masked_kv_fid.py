"""CPU checks for the SANA FID feedback search and its physical-arm handling."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import sana_masked_kv_fid as study


class FIDSearchTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261207)
        self.base = rng.normal(size=(24, 6))
        self.k = rng.normal(size=self.base.shape)
        self.v = rng.normal(size=self.base.shape)
        self.reference = self.feature((.25, .75))
        self.banks = {p: self.feature(p) for p in study.PROBES}

    def feature(self, p):
        return self.base + p[0] * self.k + p[1] * self.v

    def test_secants_recover_an_affine_feature_response(self):
        point, scores = study.predict(self.banks, self.reference)
        self.assertEqual(point, (.25, .75))
        self.assertEqual(len(scores), 25)
        for candidate in study.GRID:
            direct = study.fid_terms(self.feature(candidate), self.reference)['fid']
            self.assertAlmostEqual(scores[study.label(candidate)], direct, places=12)

    def test_center_is_observed_half_joint(self):
        self.banks[study.HALF] += .375
        _, scores = study.predict(self.banks, self.reference)
        expected = study.fid_terms(self.banks[study.HALF], self.reference)['fid']
        self.assertAlmostEqual(scores[study.label(study.HALF)], expected, places=12)

    def test_invalid_features_and_gains(self):
        with self.assertRaises(ValueError):
            study.predict(self.banks, self.reference[::-1, :3])
        with self.assertRaises(ValueError):
            study.label((.33, .67))

    def test_surrogate_favorite_cannot_win_on_predicted_score(self):
        ids = {study.label(p): 'hash-' + study.label(p) for p in study.GRID}
        seen = []

        def panel(folder, rows, arms, impl, binding, deployment):
            seen.append(list(arms))
            banks = {'reference': self.reference}
            for name in arms:
                p = next(p for p in study.GRID if study.label(p) == name)
                # This point is predicted to have zero FID, but its realized image response misses.
                banks[name] = self.banks[p] if p in self.banks else self.reference + 50
            scores = {a: study.fid_terms(banks[a], self.reference) for a in arms}
            return banks, dict(scores=scores, run=folder.name)

        with tempfile.TemporaryDirectory() as tmp, patch.object(study, 'panel', panel):
            root = Path(tmp)
            result = study.search_fid(root, [None] * 24, {'physical_sha256': ids}, {'implementation_sha256': 'abc'}, object())
            self.assertTrue(study.read(root / 'proposal.json')['new_physical'])
            self.assertEqual(seen[1], [study.label((.25, .75))])
            expected = min(study.PROBES, key=lambda p: study.fid_terms(self.banks[p], self.reference)['fid'])
            self.assertEqual(result['gains'], list(expected))
            self.assertEqual(study.read(root / 'selection.json'), result)

    def test_physical_aliases_and_baseline_tie(self):
        ids = {study.label(p): 'same' for p in study.GRID}
        arms, aliases = study.physical_arms(study.PROBES, ids)
        self.assertEqual(list(arms.values()), [study.BASE])
        scores = {study.label(study.BASE): {'fid': 1.0}}
        self.assertEqual(study.select(study.PROBES, aliases, scores), study.BASE)

    def test_single_physical_arm_timing_schedules_ten_measurements(self):
        import pixart_kv_fid_search as shared

        rows = [dict(id=str(i), seed=300 + i, category='x') for i in range(13)]
        arm = study.label(study.BASE)
        clock = iter(float(i) for i in range(26))
        deployment = Mock()
        with (tempfile.TemporaryDirectory() as tmp, patch.object(shared, 'exclusive'),
              patch.object(shared.torch.cuda, 'synchronize'), patch.object(shared.time, 'perf_counter', lambda: next(clock))):
            median = study.benchmark(Path(tmp), deployment, rows, [arm], 'test-run')
            self.assertEqual(median, {arm: 1.})
            self.assertEqual(deployment.image.call_count, 13)
            again = study.benchmark(Path(tmp), deployment, rows, [arm], 'test-run')
            self.assertEqual(again, median)
            self.assertEqual(deployment.image.call_count, 13)


if __name__ == '__main__':
    unittest.main()
