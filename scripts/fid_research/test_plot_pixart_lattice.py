"""Synthetic archives/receipts verify FID200 on the original reference and the held-out factorial."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import plot_fid_latency as plot
import plot_pixart_lattice as reader
from plot_deployment_summary import panel_rows
from test_pixart_lattice_direct_fid import mock_layout
from test_plot_pixart_recode import save

study=reader.study


class LatticeReader(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name)
        self.results=self.base/'results'
        self.out=self.results/'pixart/rank32_lattice_direct_fid_v1'
        self.donor=self.out.parent/'masked_kv_fid_v1'
        kwargs=patch.multiple(plot,ROOT=self.base,RESULTS=self.results)
        kwargs.start()
        self.addCleanup(kwargs.stop)
        self.metrics=plot.FeatureMetrics.__new__(plot.FeatureMetrics)
        self.metrics.values={}

    def prepare(self):
        src,d=self.out,self.donor
        candidates=list(study.kv.POINTS)
        panels={}
        for phase,path,n in [('search',d/'search200.json',200),('confirm',src/'confirm400.json',400)]:
            rows=[dict(id=f'{phase}{i}',category=str(i%10),seed=i) for i in range(n)]
            panels[phase]=dict(n=n,manifest_sha256=save(path,rows),references_sha256=study.kv.objhash([r['id'] for r in rows]),
                               groups_sha256=study.kv.objhash(study.kv.groups(rows).tolist()))
            if phase=='search':
                panels[phase]['donor_manifest']=plot.rel(path)
        weights=dict(signatures={b:{a:b+a for a in candidates} for b in ('release','hybrid')},candidate_order=candidates,
                     layer_sha256={b:{a:a for a in candidates} for b in ('release','hybrid')},gauge_sha256='gauge')
        wh=save(src/'weights.json',weights)
        def phase(folder,rows,scores,ref_shift,execution):
            ids=[r['id'] for r in rows]
            h={}
            run=save(folder/'execution.json',execution)
            for a,s in dict(reference=ref_shift,**scores).items():
                x=np.zeros((len(rows),2048),np.float32)
                x[:,0]=s
                path=folder/'features'/(a+'.npz')
                path.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(path,ids=ids,features=x,provenance=json.dumps(dict(run=run,source=a,mode='clean',
                                   ordered_receipts_sha256='images',image_hashes=ids)))
                h[a]=plot.digest(path)
            return dict(n=len(rows),run=run,ordered_receipts_sha256='images',order_sha256='order',feature_sha256=h,
                        scores={a:dict(fid=float(x*x)) for a,x in scores.items()})
        draws=plot.read(d/'search200.json')
        aliases={a:a for a in candidates}
        selection={}
        for b,folder,w in [('release',d/'search','half_keys_values'),('hybrid',src/'search','keys')]:
            shifts={a:2+(a!=w) for a in candidates}
            info=phase(folder,draws,shifts,0 if b=='release' else 1,dict(backend=b))
            selection[b]=dict(info,selected=w,winner=w,aliases=aliases,physical_sha256=weights['signatures'][b])
        a,b=selection.values()
        common=a['feature_sha256']['reference']
        old=save(d/'selection.json',a)
        sh=save(src/'selection.json',dict(b,original_basis_sha256=weights['signatures']['release'],
                donor_selection_sha256=old,selection_reference_feature_sha256=common))
        dh=save(src/'donor.json',dict(donor=plot.rel(d),files={'selection.json':old},original_selection=a))
        panels['search']['common_reference_feature_sha256']=common
        ph=save(src/'protocol.json',dict(**panels,scorer=dict(mode='clean'),weights_sha256=wh,donor_sha256=dh,
                candidates=[dict(name=k) for k in candidates]))
        impl=save(src/'implementation.json',dict(protocol_sha256=ph))
        smoke=save(src.parent/'rank32_lattice_smoke_v1/completion.json',dict(advance=True))
        roles,choices=study.stats.factorial(a['winner'],b['winner'])
        confirm=src/'confirm'
        rows=plot.read(src/'confirm400.json')
        shifts={arm:i+1 for i,arm in enumerate(choices)}
        ans=phase(confirm,rows,shifts,0,dict(choices=choices,selection_sha256=sh,implementation_sha256=impl,weights_sha256=wh,
                     manifest_sha256=panels['confirm']['manifest_sha256'],gpu='NVIDIA GeForce RTX 5090'))
        run=ans['run']
        session=dict(run=run,process=dict(boot='b',pid=2,start_ticks=3),choices=choices,validation=mock_layout(choices,weights))
        token=study.kv.objhash(session)
        save(confirm/'sessions'/(token+'.json'),session)
        med={k:1+i/10 for i,k in enumerate(choices)}
        clock=dict(run=run,order=study.kv.timing_order(rows,list(choices)),samples={k:[dict(id=r['id'],seed=r['seed'],seconds=v)
                   for r in rows[3:13]] for k,v in med.items()},warmup=3,timed=10,median_seconds=med)
        attempt='a'*32
        self.clock=confirm/'clocks'/attempt/'latency.json'
        th=save(confirm/'timing.json',dict(run=run,session=token,attempt=attempt,median_seconds=med,latency_sha256=save(self.clock,clock)))
        trial={k:np.full((400,1),v,dtype=np.float32) for k,v in dict(reference=0,**shifts).items()}
        results=study.stats.heldout(trial,roles,study.kv.groups(rows))
        val=dict(ans,**results,roles=roles,choices=choices,implementation_sha256=impl,selection_sha256=sh,
                 release_winner=a['winner'],hybrid_winner=b['winner'],winners_identical=False,original_physical_sha256=weights['signatures']['release'],
                 groups_sha256=panels['confirm']['groups_sha256'],common_reference_feature_sha256=ans['feature_sha256']['reference'],
                 median_seconds=med,timing_sha256=th)
        done=dict(status='measured',n=400,new_search_images=1000,final5000_images=0,implementation_sha256=impl,
                  confirmation_sha256=save(src/'confirmation.json',val),search_selection_sha256=sh,smoke_sha256=smoke,
                  unique_confirm_arms=len(choices),new_confirm_images=400*len(choices),run=run,timing_sha256=th)
        save(src/'verified.json',dict(status='verified',completion_sha256=save(src/'completion.json',done),implementation_sha256=impl,
             ordered_receipts_sha256='images',search_feature_sha256=b['feature_sha256'],confirm_feature_sha256=ans['feature_sha256']))

    def test_pending_and_unregistered(self):
        pending=[]
        self.assertIsNone(reader.collect(plot,self.metrics,[],[],pending))
        self.assertEqual(pending,[])
        save(self.out/'protocol.json',{})
        (self.out/'confirmation.json').write_text('unsealed')
        with patch.object(plot,'read',side_effect=AssertionError):
            self.assertIsNone(reader.collect(plot,self.metrics,[],[],pending))
        self.assertEqual(len(pending),1)

    def test_estimates_sources_and_clock(self):
        self.prepare()
        points,intervals=[],[]
        report=reader.collect(plot,self.metrics,points,intervals,[])
        self.assertEqual((report['release_winner'],report['hybrid_winner']),('half_keys_values','keys'))
        self.assertEqual(len(points),6)
        self.assertEqual({r['calls'] for r in points},{10})
        self.assertEqual(len(report['contrasts']),11)
        self.assertEqual(intervals[0]['difference'],report['contrasts']['primary_deployed']['estimate'])
        self.assertIn('pixart_lattice_fid400.csv',' '.join(reader.markdown(report)))
        older=dict(points[0],protocol='pixart_masked_kv5000',count=5000)
        self.assertEqual(panel_rows([*points,older],'pixart'),[older])
        with patch.object(plot.plt.Figure,'text',autospec=True,side_effect=plot.plt.Figure.text) as txt:
            plot.render(points,intervals,self.base)
        self.assertIn(reader.TITLE,[c.args[3] for c in txt.call_args_list])
        self.clock.write_text('{}')
        with self.assertRaisesRegex(ValueError,'raw matched timings'):
            reader.collect(plot,self.metrics,[],[],[])


if __name__=='__main__':
    unittest.main()
