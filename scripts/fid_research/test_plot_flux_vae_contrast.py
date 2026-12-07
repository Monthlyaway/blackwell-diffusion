from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import flux_vae_contrast_runtime as rt
import flux_vae_contrast_score as score
import plot_fid_latency as plot
import plot_flux_vae_contrast as reader


class PhysicalDecoderPublication(unittest.TestCase):
    def setUp(self):
        self.s = ExitStack()
        self.addCleanup(self.s.close)
        tmp = Path(self.s.enter_context(TemporaryDirectory(dir=plot.ROOT)))
        self.s.enter_context(patch.object(plot,'RESULTS',tmp/'results'))
        self.root = plot.RESULTS/'flux'/reader.STUDY
        self.s.enter_context(patch.object(rt,'OUT',self.root))
        self.s.enter_context(patch.object(rt.study,'OUT',self.root))
        panels = {k:tmp/(k+'.json') for k in ('fit','holdout')}
        self.s.enter_context(patch.object(rt.study,'PANELS',panels))
        sources = {}
        for m in (rt,rt.study,score,rt.study.physical):
            p = Path(m.__file__)
            sources[plot.rel(p)] = plot.digest(p)
        self.hold = [dict(id='h'+str(i),seed=i+2) for i in range(256)]
        self.fit = [dict(id='f'+str(i)) for i in range(128)]
        for key,rows in [('fit',self.fit),('holdout',self.hold)]:
            sources[plot.rel(panels[key])] = self.put(panels[key],rows)
        photometry = self.root.parent/'photometric_repeat_v1/pixels.json'
        sources[plot.rel(photometry)] = self.put(photometry,{'native_repetitions':['unit1','unit2']})
        spec = dict(alpha=dict(teacher=1.,stock=0.),physics={},sources=sources)
        for key in spec['alpha']:
            path = self.root/'weights'/key
            spec['physics'][key]=dict(path=plot.rel(path),file_sha256=self.put(path,{'decoder':key}),
                                      identity='id-'+key,tensors={'bias':key,'weight':key})
        self.spec = spec
        self.proto = self.put(self.root/'protocol.json',spec)
        self.s.enter_context(patch.object(reader,'PROTOCOL',self.proto))
        self.points,self.intervals=[],[]

    def put(self,path,record):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(record,sort_keys=True))
        return plot.digest(path)

    def choice(self,winner):
        choice = dict(protocol=self.proto,winner=winner,physical=self.spec['physics'][winner]['identity'],
                      alpha=self.spec['alpha'][winner],fit_archive='fit',n=128,primary_real_n=2500)
        return choice,self.put(self.root/'selection.json',choice)

    def collect(self):
        return reader.collect(plot,self.points,self.intervals)

    def test_pending_and_stock_closure_do_not_publish_training_rows(self):
        self.points.append({'old':'point'})
        self.put(self.root/'holdout_fid.json',{'partial':True})
        self.assertIsNone(self.collect())
        _,sha = self.choice('stock')
        self.put(self.root/'completion.json',dict(protocol=self.proto,selection=sha,winner='stock',alpha=0.,new_holdout_images=0,latency=None))
        self.assertIsNone(self.collect())
        self.assertEqual((self.points,self.intervals),([{'old':'point'}],[]))

    def measured(self):
        root = self.root
        choice,select = self.choice('teacher')
        self.s.enter_context(patch.object(rt,'collect_sources'))
        for stage in ('fit','holdout'):
            self.put(root/stage/'sources.json',{'stage':stage})
        self.s.enter_context(patch.object(score,'fit_result',return_value=(choice,self.fit,['fit reference'])))
        rng = np.random.default_rng(12)
        real = rng.normal(size=(256,4))
        data = {k:real+v for k,v in zip(score.HOLD,(2.,1.,1.5,1.25),strict=True)}
        stats = score.factorial(data,real)
        self.s.enter_context(patch.object(score,'archive',side_effect=lambda *args:({**data,'real':real},{'archive':'hold'},['hold reference'])))
        self.put(root/'holdout/banks.json',dict(arm_files={k:'features-'+k for k in ('real',*score.HOLD)}))
        holdout = self.put(root/'holdout_fid.json',dict(protocol=self.proto,selection=select,winner='teacher',alpha=1.,
                           physical='id-teacher',ids=[r['id'] for r in self.hold],n=256,holdout={'archive':'hold'},**stats))
        clocks,seconds = {},{}
        for i,precision in enumerate(('native','bf16')):
            folder = root/'clock'/precision
            trial = folder/'sessions'/('session-'+precision)
            order = ['stock','teacher'] if precision=='native' else ['teacher','stock']
            execution = self.put(trial/'execution.json',rt.identity(self.proto,'clock',precision,order,self.spec))
            measured = {}
            seconds[precision] = {}
            for j,key in enumerate(order):
                value = 1.+i*2+j
                seconds[precision][key] = value
                events = [dict(id=r['id'],seed=r['seed'],seconds=value,warmup=k<3) for k,r in enumerate(self.hold[:13])]
                path = trial/(key+'.json')
                signature = self.put(path,dict(tensors=self.spec['physics'][key]['tensors'],run=execution,events=events))
                measured[key] = dict(path=plot.rel(path),sha256=signature,median_seconds=value)
            clocks[precision] = self.put(folder/'timing.json',dict(protocol=self.proto,selection=select,trial=plot.rel(trial),
                                          execution=execution,order=order,measured=measured))
        done = dict(protocol=self.proto,selection=select,winner='teacher',alpha=1.,status='measured',n=256,
                    holdout_fid=holdout,seconds=seconds,clock_sha256=clocks)
        self.put(root/'completion.json',done)
        return done,stats

    def test_published_four_physical_arms_use_own_events_and_primary_interaction(self):
        _,stats = self.measured()
        evidence = self.collect()
        by_name = {r['method']:r for r in self.points}
        self.assertEqual(set(by_name),set(score.HOLD))
        self.assertEqual({k:r['seconds'] for k,r in by_name.items()},
                         dict(native_stock=1.,native_selected=2.,bf16_stock=4.,bf16_selected=3.))
        self.assertEqual(len({r['timing_source'] for r in self.points}),2)
        self.assertEqual(len({json.loads(r['parameters_json'])['clock_events'] for r in self.points}),4)
        self.assertTrue(all(r['calls']==10 and r['count']==256 and r['fid']==stats['scores'][k] for k,r in by_name.items()))
        primary, = [t for t in self.intervals if t['primary']]
        self.assertEqual((primary['contrast'],primary['difference']),('interaction',stats['contrasts']['interaction']['delta']))
        self.assertEqual(evidence['holdout_generations_per_prompt_per_arm'],1)
        self.assertEqual(evidence['design_native_repeats'],['unit1','unit2'])

    def test_changed_holdout_or_foreign_clock_rejects_every_point(self):
        done,_ = self.measured()
        marker = self.root/'holdout_fid.json'
        saved = plot.read(marker)
        damaged = {**saved,'scores':{**saved['scores'],'native_selected':0.01}}
        self.put(self.root/'completion.json',{**done,'holdout_fid':self.put(marker,damaged)})
        with self.assertRaisesRegex(ValueError,'measurements disagree'):
            self.collect()
        self.put(marker,saved)
        self.put(self.root/'completion.json',done)
        raw = self.root/'clock/bf16/sessions/session-bf16/stock.json'
        self.put(raw,plot.read(raw.with_name('teacher.json')))
        with self.assertRaisesRegex(ValueError,'timing arm'):
            self.collect()
        self.assertEqual((self.points,self.intervals),([],[]))


if __name__=='__main__':
    unittest.main()
