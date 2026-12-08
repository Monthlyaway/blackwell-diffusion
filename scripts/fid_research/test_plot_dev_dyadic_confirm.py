"""CPU-only, synthetic selection/confirmation receipts for the two-block dyadic plots."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import flux_dev_dyadic_fid as study
import plot_fid_latency as plot
import plot_flux_dev_dyadic as chart


class DyadicPlot(unittest.TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        self.root=Path(stack.enter_context(TemporaryDirectory()))
        self.out=self.root/'results/flux_dev/text_ff_dyadic_fid_v1'
        stack.enter_context(patch.multiple(plot,ROOT=self.root,RESULTS=self.root/'results'))
        self.metrics=type('Metrics',(),{'values':{},'fid':lambda _,x,y: study.fid_terms(x[1],y[1])['fid']})()
        self.points,self.intervals,self.pending=[],[],[]
        self.spec=dict(model='FLUX.1-dev',steps=50,guidance=3.5,batch_size=1,resolution=1024,precision='nvfp4',scorer=dict(mode='clean',tf32=False),
                       historical={},cohorts={},physical={a:a+'-physical' for a in study.states.ARMS},layers=study.LAYERS,
                       powers=study.states.POWERS,arm_order=list(study.states.ARMS),checkpoint_sha256='weights',encoder_sha256='t5')
        self.cohorts={}
        self.data={}
        for phase,n in [('search',128),('confirm',256)]:
            rows=[dict(id=f'{phase}-{i}',seed=i+(0 if phase=='search' else 500),category=str(i%10),
                       filename=f'{phase}-{i}.png',prompt=f'{phase} image {i}') for i in range(n)]
            self.cohorts[phase]=rows
            paths=self.root/phase
            manifest=paths/'manifest.json'
            imghash=[str(i) for i in range(n)]
            self.spec['cohorts'][phase]=dict(n=n,manifest=plot.rel(manifest),manifest_sha256=self.write(manifest,rows),
                    ordered_rows_sha256=chart.row_hash(rows),reference_images_sha256=chart.objhash(imghash))
            x=np.zeros((n,2048),np.float32)
            x[:,:8]=np.random.default_rng(n).normal(size=(n,8))
            old=x.copy()
            old[:,0]+=.2
            cfg=self.write(paths/'config.json',{})
            refsha=self.bank(paths/'real.npz',rows,x,source='real MJHQ')
            sha=self.bank(paths/'features.npz',rows,old,config_sha256=cfg)
            old_score=study.fid_terms(old,x)['fid']
            self.write(paths/'fid.json',dict(fid=old_score,features_sha256=sha,ref_features_sha256=refsha))
            (paths/'samples.jsonl').write_text('fixture')
            self.spec['historical'][phase]={plot.rel(p):plot.digest(p) for p in paths.iterdir()}
            self.data[phase]=(x,old,dict(stage=phase,fid=old_score,reference_sha256=refsha,feature_sha256=sha,rows_sha256=chart.row_hash(rows)))
        self.spec['timing']=dict(rows_sha256=chart.row_hash(self.cohorts['search'][:13]))
        self.groups=study.floor.stratify(self.cohorts['confirm'])
        self.spec['uncertainty']=dict(indices=self.groups.tolist())
        self.specsha=self.write(self.out/'protocol.json',self.spec)
        self.implsha=self.write(self.out/'implementation.json',dict(protocol_sha256=self.specsha,physical=self.spec['physical']))

    @staticmethod
    def write(path,obj):
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(obj))
        return plot.digest(path)

    def bank(self,path,rows,x,**meta):
        path.parent.mkdir(exist_ok=True,parents=True)
        metadata=dict(self.spec['scorer'],**meta,image_hashes=[str(i) for i in range(len(rows))])
        np.savez_compressed(path,ids=np.array([r['id'] for r in rows]),features=x,provenance=json.dumps(metadata))
        return plot.digest(path)

    def stage(self,phase,close=False,selected=None):
        search=phase=='search'
        folder=self.out/('fit128' if search else 'confirm256')
        rows=self.cohorts[phase]
        arms=['m1','m3'] if search else ['unit',selected]
        x,old,donor=self.data[phase]
        sel_hash=None if search else plot.digest(self.out/'selection.json')
        ex=dict(stage=phase,arms=arms,protocol_sha256=self.specsha,implementation_sha256=self.implsha,cohort=self.spec['cohorts'][phase],
                fixed='fixed',physical={a:self.spec['physical'][a] for a in arms},scope=self.spec['layers'],gpu='RTX 5090',
                checkpoint_sha256='weights',generation_cpu_threads=4,original_unit=donor,selection_sha256=sel_hash)
        run=self.write(folder/'execution.json',ex)
        def save(a,y):
            return self.bank(folder/'features'/(a+'.npz'),rows,y,run=run,arm=a,ordered_image_receipts_sha256='rows')
        hashes={'reference':save('reference',x)}
        scores,banks={},{}
        for a in arms:
            y=x.copy()
            y[:,0]+={'unit':.22,'m1':.3,'m3':.4 if close else .1}[a]
            scores[a]=study.fid_terms(y,x)
            hashes[a]=save(a,y)
            banks[a]=y
        if search:
            scores['unit']=study.fid_terms(old,x)
            hashes['unit']=donor['feature_sha256']
        r=dict(n=len(rows),run=run,fresh_roles=arms,feature_sha256=hashes,physical=self.spec['physical'],historical_unit=donor,
               ordered_rows_sha256=chart.row_hash(rows),ordered_receipts_sha256='rows',selection_sha256=sel_hash,scores=scores)
        if search:
            r.update(winner=study.choose(scores),inherited_roles=['unit'],same_generation_session_as_unit=False)
            self.write(self.out/'selection.json',r)
        else:
            timed=self.cohorts['search'][:13]
            med={a:1.+(.01 if a==selected else 0.) for a in arms}
            clock=dict(run=run,order=chart.timing_order(timed,arms),warmup=3,timed=10,median_seconds=med,
                       samples={a:[dict(id=v['id'],seed=v['seed'],seconds=med[a]) for v in timed[3:]] for a in arms})
            self.write(folder/'latency.json',clock)
            r.update(selected=selected,same_generation_session_as_unit=True,latency_sha256=plot.digest(folder/'latency.json'),
                     median_seconds=med,advance=study.promote(selected,scores,med),selected_minus_unit=study.floor.contrast(banks[selected],banks['unit'],x,self.groups),
                     repeat_fresh_minus_historical=study.floor.contrast(banks['unit'],old,x,self.groups))
            self.write(self.out/'confirmation.json',r)
        return r

    def seal(self,close):
        winner=self.stage('search',close)['winner']
        done=dict(protocol_sha256=self.specsha,implementation_sha256=self.implsha,selection_sha256=plot.digest(self.out/'selection.json'),
                  fit_new_images=256,fit_reused_images=128,winner=winner,physical_sha256=self.spec['physical'][winner])
        if close:
            done.update(status='closed_unit',n=0,advance=False,new_quality_images=0,new_timing_calls=0)
        else:
            r=self.stage('confirm',selected=winner)
            done.update(status='measured',n=256,advance=r['advance'],new_quality_images=512,new_timing_calls=26,
                        latency_sha256=r['latency_sha256'],confirmation_sha256=plot.digest(self.out/'confirmation.json'))
        self.reseal(done)

    def reseal(self,done):
        path=self.out/'completion.json'
        sha=self.write(path,done)
        (self.out/'verified.sha256').write_text(f'{sha}  {plot.rel(path)}\n')

    def collect(self):
        return chart.collect(plot,self.metrics,self.points,self.intervals,self.pending)

    def test_unregistered(self):
        (self.out/'protocol.json').unlink()
        self.assertIsNone(self.collect())
        self.assertEqual(self.pending,[])

    def test_pending_and_closed(self):
        (self.out/'completion.json').write_text('unverified')
        self.assertIsNone(self.collect())
        self.assertEqual(self.pending[0]['missing'],[plot.rel(self.out/'verified.sha256')])
        self.seal(True)
        report=self.collect()
        self.assertEqual(report['status'],'closed_unit')
        self.assertEqual(set(report['search_fids']),set(study.states.ARMS))
        self.assertEqual((self.points,self.intervals),([],[]))
        self.assertIn('zero independent FID256', ' '.join(chart.markdown(report)))
        (self.out/'verified.sha256').write_text(plot.digest(self.out/'completion.json'))
        with self.assertRaisesRegex(ValueError,'stamp'):
            self.collect()

    def test_measured_and_changed_receipts(self):
        self.seal(False)
        report=self.collect()
        self.assertEqual(report['winner'],'m3')
        self.assertEqual([r['method'] for r in self.points],['unit','m3'])
        self.assertEqual({r['timing_source'] for r in self.points},{plot.rel(self.out/'confirm256/latency.json')})
        self.assertEqual(self.intervals[0]['approximate_t95'],report['selected_minus_unit']['approximate_t95'])
        self.assertGreater(report['repeat_fresh_minus_historical']['full']['difference'],0)
        self.assertIn('256 disjoint prompts',' '.join(chart.markdown(report)))
        with patch.object(plot.plt.Figure,'text',autospec=True,side_effect=plot.plt.Figure.text) as annotations:
            plot.render(self.points,self.intervals,self.root)
        labels=[c.args[3] for c in annotations.call_args_list]
        self.assertIn(chart.TITLE,labels)
        self.assertTrue(any('FID choice − fresh official unit' in text for text in labels))
        score=self.out/'confirmation.json'
        confirmation=plot.read(score)
        done=plot.read(self.out/'completion.json')
        confirmation['repeat_fresh_minus_historical']['approximate_t95'][0]-=.1
        done['confirmation_sha256']=self.write(score,confirmation)
        self.reseal(done)
        with self.assertRaisesRegex(ValueError,'Replayed FID differs'):
            self.collect()
        (self.out/'confirm256/features/m3.npz').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'archive'):
            self.collect()


if __name__=='__main__':
    unittest.main()
