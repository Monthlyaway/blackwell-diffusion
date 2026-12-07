from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import plot_fid_latency as plot
import plot_sana_null_value as reader
import sana_null_value_fid as study


class NullValuePlotTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.out = self.root/'null_value_fid_v1'
        self.depth = self.root/'depth'
        stack.enter_context(patch.object(plot,'ROOT',self.root))
        stack.enter_context(patch.object(study,'OUT',self.out))
        stack.enter_context(patch.object(study.depth,'OUT',self.depth))
        self.points, self.intervals, self.pending = [], [], []
        self.select = self.out/'selection.json'
        self.search = dict(selected='positive',fid=dict(parent=10.,null=9.,positive=8.,both=9.5))
        self.rows = [dict(id=str(i),seed=i,category=str(i%10)) for i in range(400)]
        self.manifest = self.depth/'confirm400.json'

    def collect(self):
        return reader.collect(plot,self.points,self.intervals,self.pending)

    def test_unpublished_data_and_training_only_table(self):
        # Neither path is a publication marker. The unparsable files make accidental reads visible.
        self.out.mkdir()
        for f in ('confirmation.json','fid_protocol.json'):
            (self.out/f).write_text('unpublished')
        self.assertIsNone(self.collect())
        self.assertEqual(self.points,[])
        self.assertEqual(reader.markdown(None),[])
        study.record(self.select,{})
        with patch.object(reader,'search_evidence',return_value=({},self.search)):
            self.assertEqual(self.collect(),self.search)
        self.assertEqual(self.points,[])
        lines=reader.markdown(self.search)
        self.assertEqual(len([line for line in lines if line.startswith('| ')]),6)
        self.assertIn('Positive-token V',lines[-2])

    def test_panel_uses_own_clock_and_never_replaces_main(self):
        from plot_deployment_summary import STUDIES
        self.assertNotIn(reader.PANEL,STUDIES['sana'])
        self.check_confirmed('positive')

    def test_unchanged_parent_has_one_point_without_a_synthetic_contrast(self):
        self.check_confirmed('parent')

    def check_confirmed(self,winner):
        self.search['selected'] = winner
        study.record(self.select,{})
        self.search['selection_sha256']=plot.digest(self.select)
        study.record(self.manifest,self.rows)
        groups=study.objhash(study.parent.groups(self.rows).tolist())
        spec=dict(groups_sha256=groups,rows_sha256={'confirm':study.objhash(self.rows)},
                  manifest_sha256={'confirm':plot.digest(self.manifest)},physical_sha256={'parent':'sha-p','positive':'sha-v'})
        arms=list(dict.fromkeys(['parent',winner]))
        clock=self.out/'confirm400/latency.json'
        samples={a:[dict(seconds=1.+i*.1)]*10 for i,a in enumerate(arms)}
        study.record(clock,dict(samples=samples))
        delta=-1. if winner!='parent' else 0.
        report=dict(run='ordinary',advance=(winner!='parent'),scores={a:{'fid':30.-i} for i,a in enumerate(arms)},
                    selected_minus_parent={'full':{'delta':{'fid':delta}},'intervals':{'fid':{'approximate_t95':[-3.,1.] if delta else [0.,0.]}}},
                    feature_sha256={a:a for a in arms},median_seconds={a:samples[a][0]['seconds'] for a in arms})
        study.record(self.out/'confirmation.json',report)
        done=dict(status='measured',n=400,selected=winner,advance=(winner!='parent'),run='ordinary',new_quality_images=400*len(arms),
                  new_timing_calls=13*len(arms),selection_sha256=plot.digest(self.select),confirmation_sha256=plot.digest(self.out/'confirmation.json'),
                  latency_sha256=plot.digest(clock))
        study.record(self.out/'completion.json',done)
        with patch.object(reader,'search_evidence',return_value=(spec,self.search)), patch.object(study,'evaluate',return_value=report):
            self.collect()
            self.assertEqual([p['fid'] for p in self.points],[30.-i for i in range(len(arms))])
            self.assertTrue(all(p['count']==400 and p['timing_sha256']==done['latency_sha256'] for p in self.points))
            self.assertEqual([v['difference'] for v in self.intervals],[-1.] if winner!='parent' else [])
            plot.render(self.points,self.intervals,self.root)
            self.assertTrue((self.root/'fid_latency.png').stat().st_size>10000)
            self.assertTrue((self.root/'fid_latency.pdf').stat().st_size>10000)
            study.record(clock,{})
            with self.assertRaisesRegex(ValueError,'completion|timing'):
                self.collect()


if __name__ == '__main__':
    unittest.main()
