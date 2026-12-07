"""CPU fixture coverage of the two independently timed dev FID selectors in both figures."""
import csv
from contextlib import ExitStack
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase,main
from unittest.mock import patch

import numpy as np
import torch

import plot_fid_latency as plot
import plot_flux_dev_physical as view
from plot_deployment_summary import draw, panel_rows
from search_flux_gains import save


class PhysicalPlots(TestCase):
    def setUp(self):
        self.stack=ExitStack(); self.addCleanup(self.stack.close)
        self.tmp=Path(self.stack.enter_context(TemporaryDirectory()))
        self.stack.enter_context(patch.object(plot,'ROOT',self.tmp))
        for _,(_,m,_,_) in view.CASES.items():
            self.stack.enter_context(patch.object(m,'OUT',self.tmp/m.OUT.name))
        self.verify=self.stack.enter_context(patch.object(view,'verify_archive'))
        self.metric=SimpleNamespace(values={})
        self.points,self.ds,self.pending,self.rejected=[],[],[],[]

    def targets(self,kind,n):
        prefix,mod,terminal,last=view.CASES[kind]
        return (mod.OUT,mod) if n==256 else (mod.OUT.parent/last,terminal or SimpleNamespace())

    def read(self,kind,n):
        root,mod=self.targets(kind,n)
        return view.collect_one(plot,self.metric,kind,n,root,mod,self.points,self.ds,self.pending,self.rejected)

    def fixture(self,kind,n=256,closed=False):
        root,mod=self.targets(kind,n)
        holder,parent_mod=self.targets(kind,256)
        winner='unit' if closed else ('plus' if kind=='V row' else 'p13')
        physical={r:r+'-'+kind for r in (view.v.ROLES if kind=='V row' else view.floor.ARMS)}
        rows=[dict(id='id'+str(i),seed=i,category=str(i%10),filename=str(i)) for i in range(n)]
        m=self.tmp/(str(n)+'.json'); save(m,rows)
        timed=rows[:13]; save(self.tmp/'timed.json',timed)
        jpeg=['jpeg'+str(i) for i in range(n)]
        src=dict(manifest=m.name,manifest_sha256=plot.digest(m),reference_images_sha256=view.v.objhash(jpeg))
        spec=dict(model='FLUX.1-dev',steps=50,guidance=3.5,text_length=512,batch_size=1,resolution=1024,checkpoint_sha256='checkpoint',
                  encoder_sha256='enc',cohorts=dict(confirm=src,search=dict(manifest='timed.json')),manifest=dict(path=m.name),scorer={})
        write=lambda name,obj:save(root/name,obj)
        save(holder/'protocol.json',spec)
        write('protocol.json',spec); write('implementation.json',{})
        fit=dict(n=128,winner=winner,physical=physical,scores={key:dict(fid=1. if key==winner else 2.) for key in physical})
        save(holder/'selection.json',fit)
        scoped=dict(unit=physical['unit'],selected=physical[winner])
        sel=fit if n==256 else dict(advance=not closed,selected=winner,physical=scoped)
        write('selection.json',sel); h=plot.digest(root/'selection.json')
        done=dict(protocol_sha256=plot.digest(root/'protocol.json'),implementation_sha256=plot.digest(root/'implementation.json'),
                  selection_sha256=h,selected=winner,advance=not closed,n=0 if closed else n)
        if closed:
            write('completion.json',dict(done,status='closed_unit' if n==256 else 'not_advanced',new_quality_images=0,new_timing_calls=0))
            return
        arms=['unit',winner if n==256 else 'selected']
        folder=root/('confirm256' if n==256 else 'ordinary'); score=root/'confirmation.json'
        sha={}; ids=[r['id'] for r in rows]
        paths={a:folder/'features'/(a+'.npz') for a in [*arms,'reference']}
        if n==5000:
            paths.update(unit=self.tmp/'common/unit.npz',reference=self.tmp/'common/real.npz')
        arrays={}; fixture_terms={}
        for j,(a,p) in enumerate(paths.items()):
            p.parent.mkdir(parents=True,exist_ok=True)
            arr=np.zeros((len(rows),2048),dtype=np.float32)
            arr[:,0]=np.arange(len(rows))%5
            arr[:,1]=np.sqrt(31. if a=='unit' else 30.) if a!='reference' else 0.
            if n==256 and a!='reference':
                reference=arr.copy(); reference[:,1]=0.
                fixture_terms[a]=view.v.fid_terms(arr,reference)
            np.savez_compressed(p,ids=ids,features=arr,provenance=json.dumps(dict(mode='clean',tf32=False,image_hashes=jpeg)))
            sha[a]=plot.digest(p); arrays[a]=view.matrix_sha(arr)
        ex=dict(ordinary=True,steps=50,selection_sha256=h,cohort=src,ordered_rows_sha256=view.v.row_hash(rows),
                capability=[12,0],gpu='RTX 5090',checkpoint_sha256='checkpoint',arms=arms,physical={k:scoped[a] for k,a in zip(arms,view.ROLES)})
        if n==5000:
            route=dict(unit=dict(path=plot.rel(paths['unit'])),reference=dict(path=plot.rel(paths['reference'])),fresh=['selected'],reused=['unit'],
                       unit_physical=scoped['unit'],checkpoint_sha256='checkpoint',reference_array_sha256=arrays['reference'])
            write('source_route.json',route);ex['source_route_sha256']=plot.digest(root/'source_route.json')
        ep=(folder if n==256 else root)/'execution.json';save(ep,ex)
        run=plot.digest(ep)
        unit_time=4.1 if kind=='V row' else 4.2
        sec={arms[0]:unit_time,arms[1]:unit_time-.01}
        clock=dict(samples={a:[dict(id=r['id'],seed=r['seed'],seconds=t) for r in timed[3:]] for a,t in sec.items()},
                   median_seconds=sec,warmup=3,timed=10,run=run,order=view.v.timing_order(timed,arms))
        save(folder/'latency.json',clock)
        scores=fixture_terms if n==256 else {arms[0]:dict(fid=31.),arms[1]:dict(fid=30.)}
        delta=scores[arms[1]]['fid']-scores[arms[0]]['fid']
        report=dict(n=n,selected=winner,run=run,median_seconds=sec,selection_sha256=h,scores=scores,advance=True,
                    feature_sha256=sha,latency_sha256=plot.digest(folder/'latency.json'),physical=physical if n==256 else scoped)
        if n==256:
            report.update(selected_minus_unit=dict(full=dict(difference=delta),approximate_t95=[-2.,0.],omitted_indices=[[1]],group_indices_sha256='groups'),
                          cost={})
        else:
            report.update(roles=list(view.ROLES),work={},group_sha256='groups',final_manifest_sha256=plot.digest(m),
                          fresh_proof=dict(feature=dict(path=plot.rel(paths['selected']))),source_route_sha256=ex['source_route_sha256'],
                          contrasts=dict(selected_minus_unit=dict(delta=-1.,approximate_t95=[-2.,0.])))
        save(score,report)
        write('completion.json',dict(done,status='measured',confirmation_sha256=plot.digest(score),latency_sha256=report['latency_sha256'],
                                     new_quality_images=n if n==5000 else 2*n,reused_quality_images=n if n==5000 else 0,new_timing_calls=26))
        return folder

    def test_no_marker_ignores_partial_data_and_closed_studies_fall_back(self):
        for kind in view.CASES:
            root,_=self.targets(kind,5000)
            save(root/'ordinary/execution.json',{})
            self.read(kind,5000)
            self.fixture(kind,256,True)
            self.read(kind,256)
        self.assertEqual(len(self.pending),2)
        self.assertEqual(len(self.rejected),2)
        self.assertEqual(self.verify.call_count,2)
        self.assertEqual(self.points,[])
        self.assertEqual(panel_rows(self.points,'flux_dev'),[])

    def test_measured_pairs_keep_separate_clocks_and_display_and_export_both(self):
        for kind in view.CASES:
            self.fixture(kind); self.read(kind,256)
        self.assertEqual(len(self.ds),2)
        self.assertEqual(panel_rows(self.points,'flux_dev'),self.points)
        self.assertEqual(len({p['timing_sha256'] for p in self.points}),2)
        self.assertEqual(panel_rows([*self.points[:-1]],'flux_dev'),self.points[:2])
        logging.getLogger('fontTools').setLevel(logging.ERROR)
        draw(self.points,self.tmp,plot.STYLE,paired=self.ds)
        plot.render(self.points,self.ds,self.tmp)
        for stem in ('fid_latency','fid_latency_main'):
            self.assertTrue(all((self.tmp/f'{stem}.{ext}').stat().st_size>5000 for ext in ('png','pdf')))
        with (self.tmp/'fid_latency_main.csv').open() as stream:
            out=list(csv.DictReader(stream))
        self.assertEqual(len(out),4)
        self.assertTrue(all(abs(float(r['selected_minus_unit_fid'])+1)<1e-5 for r in out if r['method']=='selected'))
        with self.assertRaises(ValueError):
            draw(self.points,self.tmp,plot.STYLE,paired=self.ds[:1])

    def test_rehashed_report_cannot_switch_timing_or_fid_delta(self):
        folder=self.fixture('V row'); root,_=self.targets('V row',256)
        clock=plot.read(folder/'latency.json');clock['samples']['plus'][3]['seed']=-1
        save(folder/'latency.json',clock)
        report=plot.read(root/'confirmation.json');report['latency_sha256']=plot.digest(folder/'latency.json')
        save(root/'confirmation.json',report)
        done=plot.read(root/'completion.json')
        save(root/'completion.json',dict(done,latency_sha256=report['latency_sha256'],confirmation_sha256=plot.digest(root/'confirmation.json')))
        with self.assertRaises(ValueError):
            self.read('V row',256)
        self.fixture('V row')
        report=plot.read(root/'confirmation.json');report['scores']['plus']['fid']=29
        save(root/'confirmation.json',report)
        save(root/'completion.json',dict(plot.read(root/'completion.json'),confirmation_sha256=plot.digest(root/'confirmation.json')))
        with self.assertRaises(ValueError):
            self.read('V row',256)
        self.assertEqual(self.points,[])

    def test_highest_completed_common_final_precedes_validation_or_unrelated_baseline(self):
        self.fixture('V row',256);self.read('V row',256)
        legacy=dict(self.points[0],protocol='unified_native5000',count=5000)
        self.assertEqual(panel_rows([legacy,*self.points],'flux_dev'),[legacy])
        for kind in view.CASES:
            self.fixture(kind,5000); self.read(kind,5000)
        chosen=panel_rows([legacy,*self.points],'flux_dev')
        self.assertEqual(len(chosen),4)
        self.assertEqual({r['count'] for r in chosen},{5000})
        self.assertEqual(len({r['feature_sha256'] for r in chosen if r['method']=='unit'}),1)
        self.assertEqual(len({r['timing_sha256'] for r in chosen}),2)
        with self.assertRaisesRegex(ValueError,'common official'):
            view.physical_panels([dict(r,feature_sha256='altered') if i==2 else r for i,r in enumerate(chosen)],5000)
        with self.assertRaisesRegex(ValueError,'JPEGs'):
            view.physical_panels([dict(r,ordered_reference_images_sha256='wrong') if i==2 else r for i,r in enumerate(chosen)],5000)
        src=chosen[0]['reference_array_sha256']
        d=view.common_contrasts(plot,self.metric,chosen,self.ds,[{}],None,src,None)
        self.assertEqual([r['reference'] for r in d],['same_array']*2)

    def test_common_fids_and_intervals_recomputed_when_reference_pixels_match_but_features_differ(self):
        self.fixture('V row',256);self.read('V row',256)
        rows=[dict(r,protocol='flux_dev_v_row5000') for r in self.points]
        intervals=[dict(self.ds[0],protocol='flux_dev_v_row5000')]
        value=[dict(id=str(i)) for i in range(10)]
        recomputed=dict(delta=-2.,approximate_t95=[-3.,-1.])
        rows[1]['fid']=rows[0]['fid']-2.
        with patch.object(view.final,'groups',return_value=np.arange(10)),patch.object(view.final,'estimates',
                return_value=dict(contrasts=dict(selected_minus_unit=recomputed))) as est:
            d=view.common_contrasts(plot,self.metric,rows,intervals,value,np.zeros((10,4)),'canonical',lambda *a:('h',np.zeros((10,4))))
            self.assertEqual(d[0]['difference'],-2.)
            self.assertEqual(d[0]['reference'],'common_array_recomputed')
            self.assertEqual(est.call_count,1)

    def test_changed_covariance_term_fails_even_when_score_and_interval_are_consistent(self):
        self.fixture('Text FF floor')
        root,_=self.targets('Text FF floor',256)
        score=root/'confirmation.json'; report=plot.read(score)
        report['scores']['p13']['covariance_distance']+=.03
        save(score,report)
        save(root/'completion.json',dict(plot.read(root/'completion.json'),confirmation_sha256=plot.digest(score)))
        with self.assertRaisesRegex(ValueError,'covariance'):
            self.read('Text FF floor',256)

    def test_changed_archive_fails_before_point_is_published(self):
        f=self.fixture('Text FF floor')
        (f/'features/unit.npz').write_bytes(b'invalid')
        with self.assertRaisesRegex(ValueError,'feature archive'):
            self.read('Text FF floor',256)
        self.assertFalse(self.points)


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
