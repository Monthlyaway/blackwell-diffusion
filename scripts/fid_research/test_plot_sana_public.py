"""Publication, lineage and presentation checks for the released SANA FID400 comparison."""
import csv
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import plot_deployment_summary as main
import plot_fid_latency as plot
import plot_sana_public as reader

stock = reader.stock


class PublicSanaPlotTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.out = self.root/'sana/public'
        self.donor = self.root/'sana/joint'
        self.panel = self.root/'cohort'
        for obj,key,value in [(stock,'OUT',self.out),(stock.joint,'OUT',self.donor),(stock.scope,'PARENT',self.panel),(plot,'ROOT',self.root)]:
            stack.enter_context(patch.object(obj,key,value))
        stack.enter_context(patch.object(stock,'checked_smoke',return_value='native-smoke'))

    def save(self,path,data):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(data))
        return plot.digest(path)

    def fixture(self):
        rows = [dict(id=str(i),category=str(i%10),seed=i) for i in range(400)]
        manifest = self.save(self.panel/'confirm400.json',rows)
        physical = {a:'physical'+a for a in stock.ARMS}
        coverage = {a:dict(native=n,total=200) for a,(_,_,n) in reader.DISPLAY.items()}
        coverage[stock.PUBLIC] = dict(native_logical_projections=160,logical_linear_or_pointwise=200,
                                       bf16_text_kv=40,native_fused_gemms_per_block=6,blocks=20)
        spec = dict(manifest_sha256=manifest, ordered_rows_sha256=stock.study.objhash(rows),arms=stock.ARMS,physical=physical,
                    coverage=coverage,revision=stock.release.REV,repo=stock.release.REPO,scorer={},
                    weights_sha256=self.save(self.out/'weights.json',{}))
        rng = np.random.default_rng(151)
        real = rng.normal(size=(400,2048)).astype(np.float32)
        banks = {a:real + (1+i)/100 for i,a in enumerate(stock.ARMS)}
        def feature(path, data, provenance):
            path.parent.mkdir(parents=True,exist_ok=True)
            np.savez(path,features=data,ids=np.array([r['id'] for r in rows]),provenance=json.dumps(provenance))
            return plot.digest(path)
        donors = {}
        for a in stock.CONTROLS:
            path=self.donor/'features'/(a+'.npz')
            donors[a]=dict(feature=plot.rel(path),sha256=feature(path,banks[a],dict(source=a,run='prior')),run='prior')
        sel=self.save(self.donor/'selection.json',{})
        prior=self.save(self.donor/'confirmation.json',dict(selection_sha256=sel,sources=donors))
        spec['donor_completion_sha256']=self.save(self.donor/'completion.json',dict(selection_sha256=sel,confirmation_sha256=prior))
        plan=self.save(self.out/'protocol.json',spec)
        run=self.save(self.out/'execution.json',dict(protocol_sha256=plan,physical=physical,ordered_rows_sha256=spec['ordered_rows_sha256']))
        features={a:feature(self.out/'ordinary/features'/(a+'.npz'),x,dict(source=a,run=run,ordered_receipts_sha256='ids'))
                  for a,x in [('reference',real),(stock.PUBLIC,banks[stock.PUBLIC])]}
        seconds={a:float(9-i) for i,a in enumerate(stock.ARMS)}
        clock=self.save(self.out/'latency.json',dict(run=run,warmup=3,timed=10,order=stock.joint.masked.timing_order(rows,stock.ARMS),
                        median_seconds=seconds,samples={a:[dict(id=r['id'],seed=r['seed'],seconds=t) for r in rows[3:13]] for a,t in seconds.items()}))
        labels=stock.study.groups(rows)
        report=dict(n=400,manifest_sha256=manifest,run=run,protocol_sha256=plan,physical=physical,coverage=coverage,donors=donors,
                smoke_sha256='native-smoke',latency_sha256=clock,median_seconds=seconds,group_assignments_sha256=stock.study.objhash(labels.tolist()),
                ordinary=dict(n=400,run=run,ordered_receipts_sha256='ids',feature_sha256=features),**stock.scope.statistics(banks,real,labels))
        score=self.save(self.out/'confirmation.json',report)
        marker=self.save(self.out/'completion.json',dict(status='measured',n=400,run=run,confirmation_sha256=score,latency_sha256=clock,
                         table_sha256=self.save(self.out/'fid_latency.csv',{}),figure_sha256=self.save(self.out/'fid_latency.png',{})))
        (self.out/'verified.sha256').write_text(marker+'  '+plot.rel(self.out/'completion.json')+'\n')

    def test_wait_for_verification_and_detect_wrong_marker(self):
        self.save(self.out/'completion.json',{})
        points, intervals, pending=[],[],[]
        self.assertIsNone(reader.collect(plot,points,intervals,pending))
        self.assertEqual(points+intervals,[])
        self.assertEqual(pending[0]['missing'],[plot.rel(self.out/'verified.sha256')])
        (self.out/'verified.sha256').write_text('unrelated  completion.json')
        with self.assertRaisesRegex(ValueError,'marker'):
            reader.collect(plot,points,intervals,pending)

    def test_full_physical_panel_and_intervals(self):
        self.fixture()
        points, paired=[],[]
        reader.collect(plot,points,paired,[])
        self.assertEqual(len(points), 5)
        self.assertEqual(len(paired), 10)
        self.assertEqual({p['timing_source'] for p in points},{plot.rel(self.out/'latency.json')})
        selected=[d for d in paired if d['primary']]
        self.assertEqual(len(selected),1)
        self.assertEqual((selected[0]['candidate'],selected[0]['baseline']),('image_fid',stock.PUBLIC))
        self.assertEqual(len([s for s in reader.markdown(plot,paired) if s.startswith('|')]),12)
        old=[dict(p,protocol='sana_joint400') for p in points]
        self.assertEqual(main.panel_rows(old+points,'sana'),points)
        main.draw(points,self.root,plot.STYLE,paired=paired)
        with (self.root/'fid_latency_main.csv').open() as stream:
            table=list(csv.DictReader(stream))
        self.assertEqual(len(table),5)
        k=next(r for r in table if r['method']=='image_fid')
        self.assertAlmostEqual(float(k['selected_minus_release_fid']), selected[0]['difference'])
        self.assertEqual({r['native_projection_count'] for r in table},{'0','160','200'})
        self.assertTrue((self.root/'fid_latency_main.pdf').stat().st_size>10000)
        plot.render(points,paired,self.root)
        self.assertTrue((self.root/'fid_latency.png').stat().st_size>10000)
        with self.assertRaisesRegex(ValueError,'clock'):
            main.panel_rows([dict(points[0],timing_sha256='other'),*points[1:]],'sana')
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            main.panel_rows(points[:-1],'sana')
        changed = self.root/points[1]['feature_path']
        with changed.open('ab') as out:
            out.write(b'changed')
        with self.assertRaisesRegex(ValueError,'checksum'):
            reader.collect(plot,[],[],[])

    def test_rebuilt_pair_keeps_a_separate_clock(self):
        self.fixture()
        public, intervals = [], []
        reader.collect(plot, public, intervals, [])
        rebuilt = [dict(public[0], method=arm, label=arm, protocol='sana_exact_bias400',
                        timing_sha256='rebuilt-clock', score_sha256='rebuilt-score') for arm in ('zero', 'half')]
        matched = main.panel_rows(public + rebuilt, 'sana')
        self.assertEqual([r['common_timing_session'] for r in matched], ['T1'] * 5 + ['T2'] * 2)
        with self.assertRaisesRegex(ValueError, 'Incomplete rebuilt'):
            main.panel_rows(public + rebuilt[:1], 'sana')
        with self.assertRaisesRegex(ValueError, 'Incompatible'):
            main.panel_rows(public + [rebuilt[0], dict(rebuilt[1], ids_sha256='different')], 'sana')


if __name__=='__main__':
    unittest.main()
