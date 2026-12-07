"""Sealed, CPU-only image-feature fixtures for the two-run encoder search and FID400 plot."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import plot_fid_latency as plot
import plot_pixart_recode as reader
from plot_deployment_summary import panel_rows

study=reader.study


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data))
    return plot.digest(path)


class StoredScalePlot(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.results=self.root/'results'
        self.target=self.results/'pixart/activation_recode_fid_v1'
        for k,v in [('ROOT',self.root),('RESULTS',self.results)]:
            ctx=patch.object(plot,k,v)
            ctx.start()
            self.addCleanup(ctx.stop)
        self.metrics=plot.FeatureMetrics.__new__(plot.FeatureMetrics)
        self.metrics.values={}
        self.panels=[[dict(id=f'{part}-{i}',seed=i,category=str(i%10)) for i in range(n)]
                     for part,n in [('fit',200),('val',400)]]
        spec=dict(settings=dict(resolution=1024,batch=1,steps=20),scorer=dict(mode='clean',device='cuda',batch_size=8,tf32=False),
                  hardware='NVIDIA GeForce RTX 5090',choices=list(study.ORDER),primary=['selected_minus_wheel','selected_minus_local'])
        for k,rows,path in zip(('search','confirm'),self.panels,(self.results/'pixart/masked_kv_fid_v1/search200.json',self.target/'confirm400.json')):
            spec[k]=dict(manifest_sha256=save(path,rows),references_sha256=study.kv.objhash([r['id'] for r in rows]))
        spec['confirm']['groups_sha256']=study.kv.objhash(study.kv.groups(self.panels[1]).tolist())
        self.spec=spec
        self.des=save(self.target/'protocol.json',spec)
        self.impl=save(self.target/'implementation.json',dict(protocol_sha256=self.des))

    def session(self,stage,shifts,index,sel=None):
        confirm=stage=='confirm'
        rows=self.panels[int(confirm)]
        part=self.spec['confirm' if confirm else 'search']
        token=str(index)*32
        folder=self.target/'attempts'/token/stage
        arms=list(shifts)
        proc=dict(pid=index)
        run=save(folder/'execution.json',dict(stage=stage,attempt=token,arms=arms,process=proc,protocol_sha256=self.des,
                 implementation_sha256=self.impl,selected_sha256=sel,manifest_sha256=part['manifest_sha256']))
        hashes={}
        ids=[r['id'] for r in rows]
        for a,shift in dict(reference=0,**shifts).items():
            path=folder/'features'/(a+'.npz')
            path.parent.mkdir(exist_ok=True,parents=True)
            x=np.zeros((len(rows),2048),dtype=np.float32)
            x[:,0]=shift
            meta=dict(self.spec['scorer'],source=a,run=run,ordered_receipts_sha256=token,image_hashes=ids)
            np.savez_compressed(path,ids=ids,features=x,provenance=json.dumps(meta))
            hashes[a]=plot.digest(path)
        scores={a:dict(fid=float(v*v)) for a,v in shifts.items()}
        data=dict(run=run,status='measured',n=len(rows),order_sha256=stage,attempt=token,process=proc,scores=scores,feature_sha256=hashes,
                  implementation_sha256=self.impl,execution_file=plot.rel(folder/'execution.json'),new_generated_images=len(arms)*len(rows),
                  ordered_receipts_sha256=token)
        if confirm:
            winner=plot.read(self.target/'selection.json')['winner']
            mean={a:float(1+i/10) for i,a in enumerate(arms)}
            times=dict(run=run,order=study.kv.timing_order(rows,arms),warmup=3,timed=10,median_seconds=mean,
                       samples={a:[dict(id=r['id'],seed=r['seed'],seconds=mean[a]) for r in rows[3:13]] for a in arms})
            clock=save(folder/'latency.json',times)
            # Each synthetic feature bank is constant; projection to its one nonzero coordinate is exact.
            small={a:np.full((len(rows),1),v,dtype=np.float32) for a,v in dict(reference=0,**shifts).items()}
            data.update(**study.estimates(small,study.kv.groups(rows),winner),median_seconds=mean,selection_sha256=sel,
                        latency_sha256=clock,arms=arms,roles=dict(wheel='wheel',selected=winner,local='recode_all'))
        save(self.target/stage/'completion.json',data)
        return data

    def finish(self,winner):
        shifts={'wheel':2,'recode_q':2,'recode_all':2}
        shifts[winner]=1
        fits=[self.session('search-'+s,{a:v+i for a,v in shifts.items()},i+1) for i,s in enumerate(('a','b'))]
        score=[{a:b['fid'] for a,b in p['scores'].items()} for p in fits]
        sel=save(self.target/'selection.json',dict(**study.select(*score),implementation_sha256=self.impl,protocol_sha256=self.des,
                 search_sha256=[plot.digest(self.target/s/'completion.json') for s in ('search-a','search-b')],
                 feature_sha256=[p['feature_sha256'] for p in fits]))
        arms=study.confirm_arms(winner)
        data=self.session('confirm',{a:i+1 for i,a in enumerate(arms)},3,sel)
        end=save(self.target/'completion.json',dict(status='measured',n=400,selected=winner,arms=arms,
                 confirmation_sha256=plot.digest(self.target/'confirm/completion.json'),selection_sha256=sel,implementation_sha256=self.impl))
        save(self.target/'verified.json',dict(completion_sha256=end,ordered_row_receipts_sha256=data['ordered_receipts_sha256'],
             feature_sha256=data['feature_sha256'],source_run=data['run']))

    def test_pending_does_not_open_incomplete_quality(self):
        (self.target/'completion.json').write_text('in progress')
        pending=[]
        with patch.object(plot,'read',side_effect=AssertionError):
            self.assertIsNone(reader.collect(plot,self.metrics,[],[],pending))
        self.assertEqual(len(pending),1)

    def exercise(self,winner):
        self.finish(winner)
        points,intervals=[],[]
        info=reader.collect(plot,self.metrics,points,intervals,[])
        self.assertEqual(info['winner'],winner)
        self.assertEqual({r['method'] for r in points},set(study.confirm_arms(winner)))
        self.assertEqual(len({r['timing_sha256'] for r in points}),1)
        self.assertEqual({d['contrast'] for d in intervals if d['primary']},set(self.spec['primary']))
        self.assertEqual(set(info['mean_fids']),set(study.ORDER))
        self.assertIn('FID400',' '.join(reader.markdown(info)))
        # Smaller confirmations cannot replace the frozen main endpoint.
        older=dict(points[0],protocol='pixart_masked_kv5000',count=5000)
        self.assertEqual(panel_rows([*points,older],'pixart'),[older])
        return points,intervals

    def test_selected_q_and_tampered_bank(self):
        points,intervals=self.exercise('recode_q')
        with patch.object(plot.plt.Figure,'text',autospec=True,side_effect=plot.plt.Figure.text) as annotations:
            plot.render(points,intervals,self.root)
        self.assertIn(reader.TITLE,[c.args[3] for c in annotations.call_args_list])
        path=self.root/points[0]['feature_path']
        path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'checksum'):
            reader.collect(plot,self.metrics,[],[],[])

    def test_identical_selected_and_wheel(self):
        points,intervals=self.exercise('wheel')
        self.assertEqual(len(points),3)
        term=next(d for d in intervals if d['contrast']=='selected_minus_wheel')
        self.assertEqual([term['difference'],*term['approximate_t95']],[0.]*3)


if __name__=='__main__':
    unittest.main()
