"""Test the release boundary from replicated search through held-out FID and latency."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import plot_fid_latency as plot
import plot_sana_terminal_blend as report
import sana_blend_image_search as search
from pixart_scope_baselines400 import timing_order
from test_plot_sana_cfg_image import gaussian_fid
from test_plot_sana_public_heads import write_json

hold=report.hold


class TestPublishedBlend(unittest.TestCase):
    def setUp(self):
        self.spec=plot.read(hold.OUT/'holdout_protocol.json')
        self.search=plot.read(hold.OUT/'protocol.json')
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base=Path(temp.name)
        self.enterContext(patch.multiple(plot,ROOT=base,RESULTS=base/'results'))
        self.root=base/'results/sana'/hold.OUT.name
        self.enterContext(patch.multiple(hold,ROOT=base,OUT=self.root))
        self.rows=[dict(id=f't{i}',filename=f't{i}',category=str(i%10),seed=i+9) for i in range(400)]
        path=self.root.parent/'public_cfg_image_fid_v1/confirm400.json'
        self.manifest=write_json(path,self.rows)
        img_ids=['reference-'+r['id'] for r in self.rows]
        self.labels=hold.study.groups(self.rows)
        self.spec['confirm'].update(manifest_sha256=self.manifest,ordered_rows_sha256=hold.objhash(self.rows),
                                    groups_sha256=hold.objhash(self.labels.tolist()),references_sha256=hold.objhash(img_ids))
        self.search['confirm']=self.spec['confirm']
        self.spec['order_sha256']=hold.objhash(hold.head.orders(self.rows,report.ARMS,'masked-kv/confirm'))
        self.plan=write_json(self.root/'holdout_protocol.json',self.spec)
        self.enterContext(patch.object(report,'PLAN',self.plan))
        self.sp=write_json(self.root/'protocol.json',self.search)
        self.points,self.paired,self.pending=[],[],[]
        self.metrics=SimpleNamespace(fid=lambda x,y:gaussian_fid(x[1],y[1]))

    def seal(self,file,marker):
        p=self.root/file
        (self.root/marker).write_text(plot.digest(p)+'  '+plot.rel(p)+'\n')

    def make_fixture(self):
        phases,sessions,processes={},{},{}
        for i,p in enumerate(hold.cfg.PASSES):
            phases[p]={a:float(k+.5*i) for k,a in enumerate(hold.ALPHAS)}
            proc=['boot',10+i,23]
            processes[p]=proc
            sessions[p]=write_json(self.root/p/'completion.json',dict(process=proc,independent_fid=phases[p]))
        picked=search.decisions(phases)
        # A winner of stock still compares the best nonzero coefficient under both precisions.
        choice=dict(**picked,sessions=sessions,processes=processes,protocol_sha256=self.sp,
                    implementation=write_json(self.root/'implementation.json',dict(build='test')))
        s=write_json(self.root/'selection.json',choice)
        self.seal('selection.json','selection.verified.sha256')
        roles=hold.roles_for(picked['nonstock_alpha'])
        folder=self.root/'confirm'
        ex=write_json(folder/'execution.json',dict(protocol=self.plan,search_protocol=self.sp,selection=s,
                      roles=roles,panel=self.spec['confirm'],embeddings='emb',scorer=self.spec['scorer'],order_sha256=self.spec['order_sha256']))
        banks,hashes={},{}
        for i,a in enumerate(['reference',*roles]):
            x=np.zeros((400,2048),dtype=np.float32)
            x[:,0]=np.linspace(-1,1,400)+i+self.labels*i*.03
            banks[a]=x
            fn=folder/'features'/(a+'.npz')
            fn.parent.mkdir(exist_ok=True)
            np.savez_compressed(fn,features=x,ids=[r['id'] for r in self.rows],
                                provenance=json.dumps(dict(self.spec['scorer'],run=ex,source=a,ordered_receipts_sha256='rows',
                                                           image_hashes=[a+'-'+r['id'] for r in self.rows])))
            hashes[a]=plot.digest(fn)
        stats=hold.cfg.confirm_stats(banks,self.labels)
        times=dict(zip(roles,[1.,1.1,2.,2.1],strict=True))
        samples={a:[dict(id=r['id'],seed=r['seed'],seconds=t) for r in self.rows[3:13]] for a,t in times.items()}
        latency=write_json(folder/'latency.json',dict(run=ex,warmup=3,timed=10,median_seconds=times,
                           samples=samples,order=timing_order(self.rows,report.ARMS)))
        stats.update(n=400,execution_sha256=ex,protocol=self.plan,selection=s,roles=roles,
                     calls=dict(n=1600,processes=[['boot',45,25]],traces={a:hold.deploy.expected_trace(self.spec,r) for a,r in roles.items()}),
                     ordinary=dict(n=400,run=ex,feature_sha256=hashes,ordered_receipts_sha256='rows',order_sha256=self.spec['order_sha256'],
                                   scores={a:dict(fid=f) for a,f in stats['fids'].items()}),
                     independent_fid=stats['fids'],median_seconds=times,latency_sha256=latency,
                     native_winner_minus_stock=hold.head.confidence(0.,[0.]*10),
                     timing_ratio={b:times[b+'_selected']/times[b+'_stock'] for b in ('native','bf16')},
                     native_speedup={s:times['bf16_'+s]/times['native_'+s] for s in ('stock','selected')},
                     **{k:v for k,v in picked.items() if k!='fids'})
        score=write_json(self.root/'confirmation.json',stats)
        write_json(self.root/'completion.json',dict(status='measured',n=400,new_confirmation_images=1600,
                   confirmation=score,selection=s,latency=latency))
        self.seal('completion.json','verified.sha256')

    def test_pending_and_verified_factorial(self):
        self.assertIsNone(report.collect(plot,self.metrics,self.points,self.paired,self.pending))
        self.assertFalse(self.points)
        self.make_fixture()
        e=report.collect(plot,self.metrics,self.points,self.paired,self.pending)
        self.assertEqual(e['winner'],0.)
        self.assertEqual(len(self.points),4)
        self.assertEqual(len(self.paired),6)
        self.assertEqual([p['contrast'] for p in self.paired if p['primary']],['quantization_interaction'])
        self.assertIn('NVFP4 stock','\n'.join(report.markdown(e)))
        self.assertEqual({p['quality_manifest_sha256'] for p in self.points},{self.manifest})

    def test_resealed_selection_with_unmeasured_alpha_is_rejected(self):
        self.make_fixture()
        p=self.root/'selection.json'
        selection=plot.read(p)
        selection['nonstock_alpha']=8.
        write_json(p,selection)
        self.seal('selection.json','selection.verified.sha256')
        with self.assertRaisesRegex(ValueError,'choice differs'):
            report.collect(plot,self.metrics,self.points,self.paired,self.pending)


if __name__=='__main__':
    unittest.main()
