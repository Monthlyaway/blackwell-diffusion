"""Read and plot a synthetic 2×2 image-FID realization through the ordinary report path."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import plot_fid_latency as plot
import plot_deployment_summary as deployment
import plot_sana_cfg_image as reader
from pixart_scope_baselines400 import timing_order
from test_plot_sana_public_heads import write_json, seal, scores

cfg=reader.cfg


def gaussian_fid(gen,real):
    # The synthetic population varies in exactly one of the 2048 coordinates.
    x=gen[:,0].astype(np.float64)
    y=real[:,0].astype(np.float64)
    return float((x.mean()-y.mean())**2+(x.std(ddof=1)-y.std(ddof=1))**2)


class GuidanceChartTests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base=Path(temp.name)
        self.bind(plot,'ROOT',self.base)
        self.bind(plot,'RESULTS',self.base/'results')
        self.path=plot.RESULTS/'sana/public_cfg_image_fid_v1'
        self.donor=plot.RESULTS/'sana/public_velocity_fid_v1'
        self.metrics=SimpleNamespace(fid=lambda a,b:gaussian_fid(a[1],b[1]))

    def bind(self,obj,key,value):
        h=patch.object(obj,key,value)
        h.start()
        self.addCleanup(h.stop)

    def population(self,name,path):
        rows=[dict(id=f'{name}-{i}',seed=100+i,filename=f'{name}-{i}',category=str(i%10)) for i in range(400)]
        hashes=['reference-'+r['id'] for r in rows]
        info=dict(manifest=plot.rel(path),manifest_sha256=write_json(path,rows),ordered_rows_sha256=cfg.objhash(rows),
                  groups_sha256=cfg.objhash(cfg.study.groups(rows).tolist()),references_sha256=cfg.objhash(hashes))
        return rows,info

    def fixture(self,*,bad_seed=False):
        search,si=self.population('search',self.base/'search.json')
        cohort,ci=self.population('holdout',self.path/'confirm400.json')
        schedules={cfg.STOCK:[4.5]*20,cfg.MSE:[4.7-.05*i for i in range(20)],cfg.FD:[4.6-.04*i for i in range(20)]}
        donor_sha=write_json(self.donor/'protocol.json',{'identity':'test donor'})
        self.bind(cfg,'DONOR',donor_sha)
        orders={p:cfg.objhash(cfg.donor.orders(search,list(cfg.CANDIDATES[1:]),'masked-kv/'+p)) for p in cfg.PASSES}
        spec=dict(schedules=schedules,donor_protocol=donor_sha,fit_sha256=cfg.FIT,
                  stock_transformer='stock-transformer',bf16_transformer={'weights_sha256':'bf16-transformer'},
                  native_projections=160,total_projections=200,search=si,confirm=ci,scorer=dict(mode='clean'),order_hashes=orders)
        spec_sha=write_json(self.path/'protocol.json',spec)
        self.bind(reader,'SPEC_SHA',spec_sha)
        search_values=scores(cfg.CANDIDATES,[9.,10.,11.],[10.,14.,12.])
        choice=dict(winner=cfg.STOCK,nonstock=cfg.FD,sessions={},source_fit=cfg.FIT,protocol=spec_sha,
                    groups_sha256=si['groups_sha256'],prompt_count=400,new_images=1600,inherited_images=800,
                    winner_schedule=schedules[cfg.STOCK],nonstock_schedule=schedules[cfg.FD],fids=search_values)
        for i,p in enumerate(cfg.PASSES):
            roles={arm:list(role) for arm,role in cfg.roles_for(p).items()}
            new_run=write_json(self.path/p/'execution.json',dict(stage=p,protocol=spec_sha,roles=roles,selection=None,
                               order_sha256=orders[p],real_images=si['references_sha256'],embeddings='search-embedding'))
            old_run=write_json(self.donor/p/'execution.json',dict(stage=p,protocol_sha256=donor_sha,selection=None,
                               cohort=si,embeddings_sha256='search-embedding'))
            new_features={a:p+'-'+a for a in ['reference',*cfg.CANDIDATES[1:]]}
            old_features={a:p+'-'+a+'-old' for a in ['reference',cfg.STOCK]}
            oldp=[['boot',10+i,100]]
            newp=[['boot',20+i,100]]
            vals=search_values[p]
            fresh=write_json(self.path/p/'completion.json',dict(run=new_run,calls=dict(processes=newp),embeddings='search-embedding',
                        ordinary=dict(run=new_run,order_sha256=orders[p],feature_sha256=new_features,
                                      scores={a:{'fid':vals[a]} for a in cfg.CANDIDATES[1:]})))
            old=write_json(self.donor/p/'completion.json',dict(run=old_run,calls=dict(processes=oldp),
                        ordinary=dict(run=old_run,feature_sha256=old_features,scores={cfg.STOCK:{'fid':vals[cfg.STOCK]}})))
            choice['sessions'][p]=dict(fresh=fresh,fresh_run=new_run,features=new_features,fresh_processes=newp,
                       donor=dict(completion=old,run=old_run,embeddings='search-embedding',processes=oldp,
                                  feature_sha256=old_features,fid=vals[cfg.STOCK]))
        selection=write_json(self.path/'selection.json',choice)
        arms=list(cfg.CONFIRM)
        folder=self.path/'confirm'
        order=cfg.objhash(cfg.donor.orders(cohort,arms,'masked-kv/confirm'))
        roles={a:list(v) for a,v in cfg.roles_for('confirm',cfg.FD).items()}
        run=write_json(folder/'execution.json',dict(protocol=spec_sha,selection=selection,stage='confirm',roles=roles,arms=arms,
                   real_images=ci['references_sha256'],ordered_rows=ci['ordered_rows_sha256'],embeddings='confirm-embedding',
                   order_sha256=order,scorer=spec['scorer']))
        labels=cfg.study.groups(cohort)
        ids=np.array([r['id'] for r in cohort])
        banks,sha={},{}
        (folder/'features').mkdir()
        for a,shift,slope in zip(['reference',*arms],[0,5,3,4,3],[0,.30,.05,.13,-.02],strict=True):
            matrix=np.zeros((len(cohort),2048),dtype=np.float32)
            matrix[:,0]=np.linspace(-1,1,len(cohort))+shift+slope*labels
            banks[a]=matrix
            path=folder/'features'/(a+'.npz')
            prov=dict(spec['scorer'],run=run,source=a,image_hashes=[a+'-'+r['id'] for r in cohort],ordered_receipts_sha256='ordered')
            np.savez_compressed(path,features=matrix,provenance=json.dumps(prov),ids=ids)
            sha[a]=plot.digest(path)
        with patch.object(cfg.study,'fid_terms',side_effect=lambda a,b:{'fid':gaussian_fid(a,b)}):
            report=cfg.confirm_stats(banks,labels)
        sec=dict(zip(arms,[1.,1.05,1.8,1.9],strict=True))
        raw=dict(run=run,warmup=3,timed=10,order=timing_order(cohort,arms),median_seconds=sec,
                 samples={a:[dict(id=r['id'],seed=r['seed'],seconds=s) for r in cohort[3:13]] for a,s in sec.items()})
        if bad_seed:
            raw['samples']['native_stock'][0]['seed']+=1
        timing=dict(median_seconds=sec,latency_sha256=write_json(folder/'latency.json',raw))
        calls=dict(n=1600,processes=[['boot',42,100]])
        src=write_json(folder/'completion.json',dict(ordinary=dict(run=run,n=400,ordered_receipts_sha256='ordered',
                       order_sha256=order,feature_sha256=sha,scores={a:{'fid':v} for a,v in report['fids'].items()}),
                       run=run,embeddings='confirm-embedding',calls=calls,timing=timing))
        report.update(n=400,protocol=spec_sha,selection=selection,global_winner=cfg.STOCK,confirmed_nonstock=cfg.FD,roles=roles,
                      timing=timing,native_speedup={k:sec['bf16_'+k]/sec['native_'+k] for k in ('stock','selected')},
                      groups_sha256=ci['groups_sha256'],confirm_completion=src,embeddings='confirm-embedding',features=sha,observed_calls=calls)
        ref=write_json(self.path/'confirmation.json',report)
        write_json(self.path/'completion.json',dict(status='measured',n=400,winner=cfg.STOCK,nonstock=cfg.FD,selection=selection,
                   confirmation_sha256=ref,latency_sha256=timing['latency_sha256'],new_search_images=1600,inherited_search_images=800,
                   new_confirmation_images=1600))
        seal(self.path)
        return report

    def test_holdout_uses_frozen_nonconstant_even_when_global_winner_is_stock(self):
        report=self.fixture()
        rows,contrasts,pending=[],[],[]
        e=reader.collect(plot,self.metrics,rows,contrasts,pending)
        self.assertFalse(pending)
        self.assertEqual((e['search_rank'],e['confirmed_nonstock']),([cfg.STOCK,cfg.FD,cfg.MSE],cfg.FD))
        self.assertEqual([r['method'] for r in rows],list(cfg.CONFIRM))
        self.assertEqual([r['native_projection_count'] for r in rows],[160,160,0,0])
        self.assertEqual({r['timing_sha256'] for r in rows},{report['timing']['latency_sha256']})
        self.assertEqual({(r['calls'],r['count']) for r in rows},{(10,400)})
        d,=[v for v in contrasts if v['primary']]
        f=e['fids']
        expected=(f['native_selected']-f['native_stock'])-(f['bf16_selected']-f['bf16_stock'])
        self.assertAlmostEqual(d['difference'],expected)
        self.assertLess(expected,0.)
        lo,hi=d['approximate_t95']
        self.assertLess(lo,expected)
        self.assertGreater(hi,expected)
        self.assertEqual(len(contrasts),5)
        notes='\n'.join(reader.markdown(e))
        self.assertIn('constant 4.5 overall',notes)
        self.assertIn('quantization',notes)
        self.assertIn('MJHQ reference bank',notes)
        plot.render(rows,contrasts,self.base)
        self.assertEqual((self.base/'fid_latency.pdf').read_bytes()[:5],b'%PDF-')
        self.assertEqual((self.base/'fid_latency.png').read_bytes()[:8],b'\x89PNG\r\n\x1a\n')
        deployment.draw(rows,self.base,plot.STYLE,paired=contrasts)
        self.assertEqual((self.base/'fid_latency_main.pdf').read_bytes()[:5],b'%PDF-')
        self.assertIn('native_selected',(self.base/'fid_latency_main.csv').read_text())
        with self.assertRaisesRegex(ValueError,'mixed timing'):
            deployment.panel_rows([*rows[:-1],dict(rows[-1],timing_sha256='other')],'sana')

    def test_unsealed_results_are_pending_and_never_read(self):
        pending=[]
        with patch.object(plot,'read',side_effect=AssertionError('unsealed output was read')):
            self.assertIsNone(reader.collect(plot,None,[],[],pending))
        self.assertEqual(len(pending),1)
        self.assertEqual(reader.markdown(None),[])

    def test_changed_clock_seed_fails_with_resealed_sources(self):
        self.fixture(bad_seed=True)
        rows,contrasts=[],[]
        with self.assertRaises(ValueError):
            reader.collect(plot,self.metrics,rows,contrasts,[])
        self.assertEqual((rows,contrasts),([],[]))

    def test_false_interaction_or_deletion_estimate_fails_with_resealed_sources(self):
        report=self.fixture()
        original=report['contrasts'][reader.INTERACTION]
        for key in ('value','t95'):
            stat=dict(original)
            stat[key]=-stat[key] if key=='value' else list(reversed(stat[key]))
            report['contrasts'][reader.INTERACTION]=stat
            ref=write_json(self.path/'confirmation.json',report)
            end=plot.read(self.path/'completion.json')
            write_json(self.path/'completion.json',dict(end,confirmation_sha256=ref))
            seal(self.path)
            with self.subTest(key=key),self.assertRaises(ValueError):
                reader.collect(plot,self.metrics,[],[],[])


if __name__=='__main__':
    unittest.main()
