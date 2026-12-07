"""CPU reporting checks for pooled training FID, ordinary validation and exact reuse."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import flux_dev_pooled_fid as dev
import pixart_pooled_physical_fid as pix
import plot_fid_latency as plot
import plot_pooled_fid as chart
from plot_deployment_summary import panel_rows
from test_plot_pixart_masked_kv import save


class PooledReportTests(unittest.TestCase):
    def setUp(self):
        self.ctx=ExitStack()
        self.addCleanup(self.ctx.close)
        self.root=Path(self.ctx.enter_context(TemporaryDirectory(dir=plot.ROOT)))
        for module,folder in ((pix,'pixart'),(dev,'dev'),(dev.panel,'dev'),(dev.screening,'dev')):
            self.ctx.enter_context(patch.object(module,'OUT',self.root/folder))
        for module in (dev,dev.panel,dev.screening):
            self.ctx.enter_context(patch.object(module,'SOURCE',self.root/'original'))
        for out in (pix.OUT,dev.OUT):
            for receipt in ('protocol','implementation'):
                save(out/(receipt+'.json'),{})
        self.points,self.ci,self.pending=[],[],[]

    def mock(self,obj,key,**kwargs):
        return self.ctx.enter_context(patch.object(obj,key,**kwargs))

    def collect(self,method):
        self.pending.clear()
        return method(plot,self.points,self.ci,self.pending)

    def test_waiting_for_quality_never_creates_a_selection(self):
        for method,source,routine,missing in ((chart.collect_dev,dev.screening,'screen',dev.OUT/'challenger.json'),
                                               (chart.collect_pixart,pix,'select',pix.OUT/'selection.json')):
            with self.subTest(missing=missing),patch.object(source,routine,side_effect=AssertionError('unmeasured')):
                self.assertIsNone(self.collect(method))
                self.assertIn(plot.rel(missing),self.pending[0]['missing'])
                self.assertFalse(missing.exists() or self.points or self.ci)

    def test_read_only_replay_rejects_new_checksums_and_runtime(self):
        path=pix.OUT/'protocol.json'
        timestamp=path.stat().st_mtime_ns
        with chart.archived():
            pix.record(path,{},immutable=True)
            self.assertEqual(path.stat().st_mtime_ns,timestamp)
            with self.assertRaises(ValueError):
                pix.record(path,{'altered':True},immutable=True)
            with self.assertRaises(ValueError):
                dev.save(dev.OUT/'selection.json',{},immutable=True)
            with self.assertRaises(ValueError):
                dev.NativeGains(None,None,None)
        self.assertFalse((dev.OUT/'selection.json').exists())

    def dev_screen(self):
        unit=list(dev.BASE)
        challenger=[1.,1.0625]
        points=[dict(gains=unit,fid128_matched=5.,fid128_real2500=4.),
                dict(gains=challenger,fid128_matched=6.,fid128_real2500=3.)]
        points.extend(dict(gains=[.25*i,1.5],fid128_matched=8.,fid128_real2500=7.) for i in range(7))
        record=dict(n=128,reference_n=2500,points=points,challenger=challenger,lowest_with_unit=challenger,
                    matched_winner=unit,real2500='reference',new_images=0)
        save(dev.OUT/'challenger.json',record)
        self.mock(dev.panel,'register',return_value={})
        self.mock(dev,'bind',return_value='impl')
        self.mock(dev.screening,'screen',return_value=(record,{},None))
        return record

    def test_training_screen_can_reverse_ranking_without_an_independent_measurement(self):
        self.dev_screen()
        save(pix.OUT/'protocol.json',dict(plan=dict(fit_n=40,query_n=100,real_n=2500,confirm_n=400)))
        with patch.object(dev,'fit',side_effect=AssertionError('created selection')):
            state=self.collect(chart.collect_dev)
        note=' '.join(chart.notes(None,state))
        for value in ('3.0000','4.0000','6.0000','5.0000'):
            self.assertIn(value,note)
        self.assertEqual(self.pending[0]['missing'],[plot.rel(dev.OUT/'selection.json')])
        self.assertFalse(self.points or self.ci or (dev.OUT/'selection.json').exists())

    def dev_holdout(self,novel):
        screen=self.dev_screen()
        unit=list(dev.BASE)
        winner=dev.CHALLENGER if novel else dev.UNIT
        selected=screen['challenger'] if novel else unit
        sel=dict(n=256,real_n=2500,winner=winner,gains=selected,new_images=256,
                 points={dev.UNIT:unit,dev.CHALLENGER:screen['challenger']},
                 manifest='training',challenger=plot.digest(dev.OUT/'challenger.json'),
                 scores={a:dict(first=4.,second=4.,pooled=4. if a==winner else 5.) for a in (dev.UNIT,dev.CHALLENGER)})
        selection=save(dev.OUT/'selection.json',sel)
        self.mock(dev,'fit',return_value=sel)
        rows=[dict(id=str(i),seed=i,filename=str(i),category='one') for i in range(256)]
        manifest=self.root/'holdout.json'
        sha=save(manifest,rows)
        save(dev.SOURCE/'design.json',dict(confirm=dict(path=str(manifest),sha256=sha,count=256,
             selected_rows_sha256='sorted'),search=dict(path=str(manifest)),steps=50,resolution=1024))
        roles={dev.UNIT:dev.UNIT,dev.MATCHED:dev.UNIT,dev.POOLED:dev.POOLED if novel else dev.UNIT}
        values={a:2. if a==dev.POOLED and novel else 3. for a in roles}
        names=list(dict.fromkeys(roles.values()))
        clock=(dev.OUT/'confirm' if novel else dev.SOURCE)/'latency.json'
        timing={a:dict(samples=[dict(seconds=1.5,id=r['id'],filename=r['filename'],seed=r['seed']) for r in rows[3:13]],
                 median_seconds=1.5) for a in names}
        payload=dict(run='run',order=dev.images.timing_order(rows,names),warmup=3,timed=10,
                     samples={a:v['samples'] for a,v in timing.items()},median_seconds=dict.fromkeys(names,1.5))
        if not novel:
            payload=dict(measurements=dict(official=dict(baseline=timing[dev.UNIT],chosen=timing[dev.UNIT])))
        ch=save(clock,payload)
        compare={k:dict(full=dict(difference=values[dev.POOLED]-values[k]),approximate_t95=[-2.,1.],groups=8,
                        seed=20261207,omitted_indices=[list(range(i,256,8)) for i in range(8)]) for k in (dev.UNIT,dev.MATCHED)}
        report=dict(status='measured',n=256,selection=selection,run='run',reference='real',scores=values,contrasts=compare,
                    points={k:(selected if k==dev.POOLED else unit) for k in roles},
                    sources={k:dict(path=plot.rel(self.root/(v+'.npz')),sha256=v) for k,v in roles.items()},
                    median_seconds=dict.fromkeys(roles,1.5),clock=plot.rel(clock),clock_sha256=ch,
                    new_images=256 if novel else 0,reused_latency=not novel)
        save(dev.OUT/'completion.json',report)
        self.mock(dev,'confirm',return_value=None)
        state=self.collect(chart.collect_dev)
        self.assertEqual(state['confirmation']['new_images'],256 if novel else 0)
        if novel:
            self.assertEqual(len(self.points),2)
            self.assertTrue(self.ci)
            self.assertTrue(all(r['count']==256 and r['calls']==10 and r['timing_sha256']==ch for r in self.points))
            old=dict(self.points[0],protocol='confirmation')
            self.assertEqual(panel_rows([old,*self.points],'flux_dev'),self.points)
            final=dict(old,protocol='fresh_final5000',count=5000)
            self.assertEqual(panel_rows([*self.points,final],'flux_dev'),[final])
        else:
            self.assertFalse(self.points or self.ci)

    def test_dev_repeated_quality_and_clock(self):
        self.dev_holdout(False)

    def test_dev_novel_candidate_cotimed_with_one_shared_control(self):
        self.dev_holdout(True)

    def test_pixart_fit_then_exact_reuse_or_new_ordinary_timing(self):
        rows=[dict(id=str(i),category='one') for i in range(400)]
        spec=dict(panels=dict(confirm=dict(manifest='holdout')))
        self.mock(pix,'register',return_value=(spec,dict(confirm=rows)))
        self.mock(pix,'bind',return_value='impl')
        choice=dict(n=140,n40=40,n100=100,real_n=2500,winner=pix.CENTER,gains=[.5,.5],fid=7.,new_images=0,
                    reused_images=420,physical={},scores={},selected_physical='half',unpooled_winner=pix.LINE,real_features='real',sources={})
        save(pix.OUT/'selection.json',choice)
        choose=self.mock(pix,'select',return_value=choice)
        state=self.collect(chart.collect_pixart)
        choose.assert_called_once()
        self.assertEqual(self.pending[0]['missing'],[plot.rel(pix.OUT/'confirm/completion.json')])
        self.assertIn('7.0000',' '.join(chart.notes(state,None)))
        self.assertFalse(self.points or self.ci)
        routes={a:pix.POOL if a==pix.CENTER else a for a in pix.ROLES}
        names=list(dict.fromkeys(routes.values()))
        path=self.root/'clock.json'
        ch=save(path,dict(median_seconds=dict.fromkeys(names,1.5),
                          samples={a:[dict(seconds=1.5)]*10 for a in names}))
        timing=dict(path=plot.rel(path),sha256=ch,session='session',arm=routes,seconds=dict.fromkeys(pix.ROLES,1.5))
        sources={a:dict(features=plot.rel(self.root/(v+'.npz')),feature_sha256=v) for a,v in routes.items()}
        d=dict(full=dict(delta=dict(fid=0.)),intervals=dict(fid=dict(approximate_t95=[-.1,.1])))
        self.mock(pix,'confirm')
        for reused in (True,False):
            report=dict(n=400,roles=routes,timing=dict(timing,reused=reused),scores={a:dict(fid=3.) for a in pix.ROLES},
                        sources=sources,physical=routes,points={},new_images=0,reference_sha256='real',
                        contrasts={a:d for a in pix.ROLES if a!=pix.POOL})
            save(pix.OUT/'confirm/completion.json',report)
            audit=self.collect(chart.collect_pixart)
            self.assertEqual(audit['confirmation']['novel_point'],not reused)
            self.assertEqual(len(self.points),0 if reused else len(names))
            self.assertEqual(len(self.ci),0 if reused else len(report['contrasts']))
        first=self.points[0]
        self.assertEqual(panel_rows([dict(first,protocol='pixart_line400'),*self.points],'pixart'),self.points)
        final=dict(first,protocol='pixart_line5000',count=5000)
        self.assertEqual(panel_rows([*self.points,final],'pixart'),[final])
