"""Regression checks using the completed 256-image SANA study and the original feature banks."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import plot_fid_latency as plot
from plot_sana_large_real import CANDIDATE, CONTROLS, DISPLAY, PANEL, STUDY, collect


class PlotSanaLargeReal(unittest.TestCase):
    def test_checked_reused_controls_and_new_interleaved_timing(self):
        root = plot.RESULTS/'sana'/STUDY
        if not (root/'confirmation.json').is_file():
            self.skipTest('Requires the completed SANA 256-image study')
        with tempfile.TemporaryDirectory() as tmp:
            metrics = plot.FeatureMetrics(Path(tmp))
            rows, pairs, pending = [], [], []
            collect(plot, metrics, rows, pairs, pending)
            self.assertEqual(len(rows),4)
            self.assertFalse(pending)
            self.assertTrue(all(r['protocol']==PANEL for r in rows))
            self.assertEqual({r['timing_source'] for r in rows},{plot.rel(root/'latency.json')})
            metadata = {r['method']:json.loads(r['parameters_json']) for r in rows}
            self.assertEqual({k for k,v in metadata.items() if v['reused_quality']},{'gain','svd','kid'})
            self.assertEqual(len({p['features_sha256'] for p in metadata.values()}),4)
            self.assertEqual([(s['candidate'],s['baseline']) for s in pairs],[(DISPLAY[CANDIDATE][0],DISPLAY[c][0]) for c in CONTROLS])
            expected = plot.read(root/'confirmation.json')['paired_candidate_minus']
            for entry,role in zip(pairs,CONTROLS,strict=True):
                self.assertAlmostEqual(entry['difference'],expected[role]['full']['difference'],places=7)
                for i in (0,1):
                    self.assertAlmostEqual(entry['approximate_t95'][i],expected[role]['approximate_t95'][i],places=7)
            oldread = plot.read
            def swapped_timing(path):
                item = oldread(path)
                if path==root/'latency.json':
                    item['measurements']['baseline']['samples'][0]['id']='another-prompt'
                return item
            with patch.object(plot,'read',swapped_timing), self.assertRaisesRegex(ValueError,'timing block'):
                collect(plot,metrics,[],[],[])
            def swapped_control(path):
                item = oldread(path)
                if path==root/'confirmation.json':
                    item['scores']['query_FID']['features_sha256']=item['scores'][CANDIDATE]['features_sha256']
                return item
            with patch.object(plot,'read',swapped_control), self.assertRaisesRegex(ValueError,'earlier realization changed'):
                collect(plot,metrics,[],[],[])

    def test_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with patch.multiple(plot,ROOT=base,RESULTS=base/'results'):
                rows,pairs,pending=[],[],[]
                collect(plot,None,rows,pairs,pending)
                self.assertEqual((len(rows),len(pairs),len(pending)),(0,0,1))
                self.assertEqual(pending[0]['study'],STUDY)


if __name__=='__main__':
    unittest.main()
