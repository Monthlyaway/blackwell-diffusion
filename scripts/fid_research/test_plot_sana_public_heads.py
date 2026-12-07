"""Synthetic CPU checks for the two independently sealed SANA output-head image studies."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

import plot_fid_latency as plot
import plot_sana_public_heads as reader
from pixart_scope_baselines400 import timing_order


SCHEDULE = reader.SCHEDULE
STATIC = reader.STATIC
SCHEDULE_ARMS = ['stock','static','late']
STATIC_ARMS = ['stock','static','moment']


def scores(arms, first, second):
    return {'search-a':dict(zip(arms,first,strict=True)),
            'search-b':dict(zip(arms,second,strict=True)),
            'mean':{a:(x+y)/2 for a,x,y in zip(arms,first,second,strict=True)}}


def write_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))
    return plot.digest(path)


def seal(root):
    path=root/'completion.json'
    (root/'verified.sha256').write_text(f'{plot.digest(path)}  {plot.rel(path)}\n')


class TemporaryStudies(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        for key,value in [('ROOT',self.root),('RESULTS',self.root/'results')]:
            p=patch.object(plot,key,value)
            p.start()
            self.addCleanup(p.stop)
        self.paths={SCHEDULE:plot.RESULTS/'sana/public_velocity_fid_v1',
                    STATIC:plot.RESULTS/'sana/public_velocity_fd_fid_v1'}


class IndependentSealsTests(TemporaryStudies):
    def test_each_panel_can_publish_while_the_other_waits_for_its_seal(self):
        for sealed in (SCHEDULE,STATIC):
            with self.subTest(sealed=sealed):
                for panel,folder in self.paths.items():
                    write_json(folder/'completion.json',dict(panel=panel))
                    (folder/'verified.sha256').unlink(missing_ok=True)
                    if panel==sealed:
                        seal(folder)
                points,intervals,pending=[],[],[]
                item=dict(panel=sealed,clock=sealed+'/clock',clock_sha256='sha-'+sealed)
                with patch.object(reader,'read_study',return_value=(item,[{'panel':sealed}],[{'primary':True}])) as load:
                    evidence=reader.collect(plot,None,points,intervals,pending)
                load.assert_called_once_with(plot,None,sealed)
                self.assertEqual(evidence,{sealed:item})
                self.assertEqual((len(points),len(intervals),len(pending)),(1,1,1))
                unseen=next(v for k,v in self.paths.items() if k!=sealed)
                self.assertIn(plot.rel(unseen/'verified.sha256'),pending[0]['missing'])

    def test_modified_completion_fails_before_any_score_is_read(self):
        root=self.paths[SCHEDULE]
        write_json(root/'completion.json',{'generation':'complete'})
        seal(root)
        write_json(root/'completion.json',{'generation':'altered'})
        with patch.object(reader,'read_study') as load, self.assertRaises(ValueError):
            reader.collect(plot,None,[],[],[])
        load.assert_not_called()

    def test_two_sealed_studies_cannot_share_the_same_clock(self):
        for panel,root in self.paths.items():
            write_json(root/'completion.json',{'panel':panel})
            seal(root)
        for same_path,same_hash in [(True,False),(False,True)]:
            def stage(_plot,_metrics,panel):
                item=dict(panel=panel,clock='shared' if same_path else panel+'/clock',
                          clock_sha256='same-archive' if same_hash else 'sha-'+panel)
                return item,[],[]
            with patch.object(reader,'read_study',side_effect=stage),self.assertRaises(ValueError):
                reader.collect(plot,None,[],[],[])


class HeadSearchTests(unittest.TestCase):
    def test_ranking_uses_mean_of_image_sessions_with_registered_tie_order(self):
        for arms in (SCHEDULE_ARMS,STATIC_ARMS):
            with self.subTest(arms=arms):
                table=scores(arms,[10.,12.,14.],[14.,11.,10.])
                self.assertEqual(list(reader.schedule_choice(arms,table,'static')),['static','stock',arms[-1]])
                tied=scores(arms,[10.,11.,12.],[12.,11.,10.])
                self.assertEqual(list(reader.schedule_choice(arms,tied,'stock')),arms)
                with self.assertRaises(ValueError):
                    reader.schedule_choice(arms,tied,arms[-1])

    def test_calibration_proxy_and_inconsistent_search_means_are_rejected(self):
        arms=STATIC_ARMS
        good=scores(arms,[14.,15.,13.],[12.,11.,12.])
        self.assertEqual(reader.schedule_choice(arms,good,'moment')[0],'moment')
        wrong=[]
        proxy=copy.deepcopy(good)
        proxy['velocity_fd']=proxy.pop('search-b')
        wrong.append(proxy)
        surrogate=copy.deepcopy(good)
        surrogate['mean']['moment']=.001
        wrong.append(surrogate)
        swapped=copy.deepcopy(good)
        swapped['search-b']['late']=swapped['search-b'].pop('moment')
        wrong.append(swapped)
        nan=copy.deepcopy(good)
        nan['search-b']['moment']=float('nan')
        wrong.append(nan)
        for table in wrong:
            with self.subTest(table=table), self.assertRaises(ValueError):
                reader.schedule_choice(arms,table,'moment')
        with self.assertRaises(ValueError):
            reader.schedule_choice(arms,good,'stock')


class ClockTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.rows=[dict(id=f'c-{i}',filename=f'f-{i}',category='synthetic',seed=100+i) for i in range(400)]
        self.arms=STATIC_ARMS
        self.run='synthetic-execution-a'
        self.timing=dict(run=self.run,warmup=3,timed=10,order=timing_order(self.rows,self.arms),
                         median_seconds={},samples={})
        for idx,a in enumerate(self.arms):
            seconds=1.+idx*.25
            self.timing['median_seconds'][a]=seconds
            self.timing['samples'][a]=[dict(id=r['id'],seed=r['seed'],seconds=seconds) for r in self.rows[3:13]]

    def clock(self,timing,run=None,expected=None):
        path=self.folder/'latency.json'
        path.write_text(json.dumps(timing))
        binding={'latency_sha256':plot.digest(path),'median_seconds':self.timing['median_seconds']}
        return reader.chart_session(plot,self.folder,self.rows,self.arms,run or self.run,binding if expected is None else expected)

    def test_clock_binds_raw_samples_hash_and_measured_session(self):
        path,observed=self.clock(self.timing)
        self.assertEqual(path,self.folder/'latency.json')
        self.assertEqual(observed,self.timing)
        with self.assertRaises(ValueError):
            self.clock(self.timing,run='other-study-same-prompt-ids')
        for k,v in [('latency_sha256','different'),('median_seconds',dict(self.timing['median_seconds'],stock=.9))]:
            expected=dict(latency_sha256=plot.digest(path),median_seconds=self.timing['median_seconds'])
            expected[k]=v
            with self.subTest(binding=k),self.assertRaises(ValueError):
                self.clock(self.timing,expected=expected)

    def test_wrong_seed_reordered_clock_and_fake_median_are_rejected(self):
        wrong=copy.deepcopy(self.timing)
        wrong['samples']['stock'][0]['seed']+=1
        reversed_order=copy.deepcopy(self.timing)
        first=self.rows[0]['id']
        reversed_order['order'][first]=list(reversed(reversed_order['order'][first]))
        median=copy.deepcopy(self.timing)
        median['samples']['static'][2:]=[dict(r,seconds=9.) for r in median['samples']['static'][2:]]
        for name,timing in [('seed',wrong),('order',reversed_order),('median',median)]:
            with self.subTest(changed=name),self.assertRaises(ValueError):
                self.clock(timing)


class IdentityStudyTests(TemporaryStudies):
    def cohort(self,name):
        rows=[dict(id=f'{name}-{i}',filename=f'{name}-{i}',seed=17+i,category=str(i%10)) for i in range(400)]
        path=self.root/(name+'.json')
        hashes=['reference-'+r['id'] for r in rows]
        info=dict(manifest=plot.rel(path),manifest_sha256=write_json(path,rows),
                  ordered_rows_sha256=reader.ls.objhash(rows),n=400,reference_jpeg_count=400,
                  groups_sha256=reader.ls.objhash(reader.ls.study.groups(rows).tolist()),
                  references_sha256=reader.ls.objhash(hashes))
        return rows,info

    def phase(self,spec,rows,info,stage,shifts,process,selection=None):
        """Each synthetic population is a constant vector, so its exact FID is the squared shift."""
        root=self.paths[SCHEDULE]
        folder=root/stage
        arms=list(shifts)
        order=reader.ls.objhash(reader.ls.orders(rows,arms,'masked-kv/'+stage))
        run=write_json(folder/'execution.json',dict(stage=stage,protocol_sha256=plot.digest(root/'protocol.json'),
                       arms=arms,physical={a:spec['physical'][a] for a in arms},scorer=spec['scorer'],cohort=info,
                       order_sha256=order,selection=selection,embeddings_sha256=info['ordered_rows_sha256']))
        ids=np.array([r['id'] for r in rows])
        features={}
        (folder/'features').mkdir()
        for role,shift in {'reference':0,**shifts}.items():
            fp=folder/'features'/(role+'.npz')
            matrix=np.zeros((len(rows),2048),dtype=np.float32)
            matrix[:,0]=shift
            prov=dict(run=run,source=role,ordered_receipts_sha256='raw-'+stage,
                      image_hashes=[f'{role}-{r["id"]}' for r in rows],**spec['scorer'])
            np.savez_compressed(fp,ids=ids,features=matrix,provenance=json.dumps(prov))
            features[role]=plot.digest(fp)
        ordinary=dict(run=run,n=len(rows),order_sha256=order,scores={a:{'fid':float(s*s)} for a,s in shifts.items()},
                      feature_sha256=features,ordered_receipts_sha256='raw-'+stage)
        timing=None
        if stage=='confirm':
            raw=dict(run=run,order=timing_order(rows,arms),timed=10,warmup=3,median_seconds={'stock':1.5},
                     samples={'stock':[dict(id=r['id'],seed=r['seed'],seconds=1.5) for r in rows[3:13]]})
            timing=dict(median_seconds=raw['median_seconds'],latency_sha256=write_json(folder/'latency.json',raw))
        report=dict(ordinary=ordinary,timing=timing,run=run,resident_after_restore=spec['weights'],
                    calls=dict(observed_schedule={a:reader.ls.SCHEDULE[a] for a in arms},
                               unique_images=len(rows)*len(arms),processes=[['boot',process,132]]))
        return write_json(folder/'completion.json',report),report

    def test_overlapping_calibration_and_confirmation_ids_rejected_even_with_valid_checksums(self):
        _,info=self.cohort('search')
        with self.assertRaisesRegex(ValueError,'Repeated prompt'):
            reader.cohorts(plot,{'panels':{'search':info,'confirm':info}})

    def test_sealed_schedule_identity_yields_one_stock_point_and_no_self_interval(self):
        sched,static=self.paths[SCHEDULE],self.paths[STATIC]
        search,sinfo=self.cohort('search')
        confirm,cinfo=self.cohort('held-out')
        spec=dict(arms=SCHEDULE_ARMS,native_logical_projections=160,
                  settings=dict(resolution=1024,steps=20,guidance=4.5,batch_size=1),
                  panels=dict(search=sinfo,confirm=cinfo),scorer={'mode':'clean'},weights={'stock':'bf16-a','diagonal':'bf16-b'},
                  physical={a:'hash-'+a for a in SCHEDULE_ARMS})
        spec_sha=write_json(sched/'protocol.json',spec)
        head=sched/'selected_head.safetensors'
        head.write_bytes(b'synthetic-identity')
        search_arms=[dict(stock=1,static=2,late=3),dict(stock=2,static=4,late=3)]
        sessions=[self.phase(spec,search,sinfo,stage,shifts,i+1)[0]
                  for i,(stage,shifts) in enumerate(zip(reader.PASSES,search_arms,strict=True))]
        fids=scores(SCHEDULE_ARMS,*[[v*v for v in s.values()] for s in search_arms])
        selected=write_json(sched/'selection.json',dict(selected='stock',fids=fids,protocol=spec_sha,
                            physical=spec['physical']['stock'],schedule=reader.ls.SCHEDULE['stock'],
                            selected_head_sha256=plot.digest(head),sessions=sessions))
        lock=write_json(static/'selection.json',dict(selected='moment'))
        write_json(static/'both_selections.json',dict(static_study=lock,sibling=selected,static_winner='moment',sibling_winner='stock'))
        _,hold=self.phase(spec,confirm,cinfo,'confirm',{'stock':5},3,selection=selected)
        delta=dict(full={'delta':{'fid':0.}},leave_group_out=[{'delta':{'fid':0.}}]*10,
                   intervals={'fid':dict(delete_group_se=0.,approximate_t95=[0.,0.])})
        report=dict(n=400,selected='stock',ordinary=hold['ordinary'],timing=hold['timing'],
                    selected_minus_stock=delta,selection=selected,speed_ratio=1.,promote=False)
        checksum=write_json(sched/'confirmation.json',report)
        write_json(sched/'completion.json',dict(status='measured',protocol=spec_sha,selection=selected,
                   confirmation=checksum,selected='stock',physical=spec['physical']['stock'],promote=False,
                   search_images=2400,new_confirmation_images=400))
        seal(sched)
        # Constant synthetic features have exactly zero within-population covariance, including every leave-out.
        metrics=SimpleNamespace(fid=lambda a,b:float(np.square(a[1][0]-b[1][0]).sum()))
        points,intervals,pending=[],[],[]
        with patch.dict(reader.PROTOCOLS,{SCHEDULE:spec_sha}):
            result=reader.collect(plot,metrics,points,intervals,pending)
        self.assertEqual(set(result),{SCHEDULE})
        self.assertTrue(result[SCHEDULE]['identity'])
        self.assertEqual(result[SCHEDULE]['heldout'],{'stock':25.})
        self.assertEqual(result[SCHEDULE]['search_rank'],['stock','late','static'])
        self.assertEqual([(p['method'],p['fid'],p['count']) for p in points],[('stock',25.,400)])
        self.assertEqual((points[0]['calls'],points[0]['seconds']),(10,1.5))
        self.assertEqual(points[0]['timing_sha256'],hold['timing']['latency_sha256'])
        self.assertEqual(intervals,[])
        self.assertEqual(len(pending),1)
        table=[line for line in reader.markdown(result) if line.startswith('| ')][1:]
        self.assertEqual(len(table),3)
        self.assertIn('25.0000',table[0])
        self.assertTrue(all('— | —' in line for line in table[1:]))
        self.assertIn(reader.LABEL['late'],table[1])
        png,pdf=reader.render(result,self.root/'figures')
        self.assertEqual(png.read_bytes()[:8],b'\x89PNG\r\n\x1a\n')
        self.assertEqual(pdf.read_bytes()[:5],b'%PDF-')


    def test_static_confirmation_retains_primary_when_search_selects_stock(self):
        sched,static=self.paths[SCHEDULE],self.paths[STATIC]
        search,si=self.cohort('query')
        held,hi=self.cohort('held')
        common=dict(panels=dict(search=si,confirm=hi),native_logical_projections=160,scorer={'mode':'clean'},
                    settings=dict(resolution=1024,steps=20,guidance=4.5,batch_size=1))
        base=dict(common,arms=SCHEDULE_ARMS,weights={'stock':'original','diagonal':'fit'},
                  physical={a:'weight-'+a for a in SCHEDULE_ARMS})
        spec=dict(common,arms=STATIC_ARMS,physical={a:'weight-'+a for a in STATIC_ARMS})
        base_sha=write_json(sched/'protocol.json',base)
        spec_sha=write_json(static/'protocol.json',spec)
        def static_phase(stage,rows,info,shifts,process,gate=None):
            attempt=f'{process:032x}'
            folder=static/stage/'attempts'/attempt/stage
            arms=list(shifts)
            order=reader.ls.objhash(reader.ls.orders(rows,arms,'masked-kv/'+stage))
            ex=dict(stage=stage,protocol=spec_sha,arms=arms,scorer=spec['scorer'],cohort=info,
                    physical={a:spec['physical'][a] for a in arms},order_sha256=order,
                    embeddings=info['ordered_rows_sha256'],process=['boot',process,100],gate=gate)
            run=write_json(folder/'execution.json',ex)
            ids=np.array([r['id'] for r in rows])
            hashes={}
            trace=[]
            for a,shift in {'reference':0,**shifts}.items():
                mat=np.zeros((len(rows),2048),dtype=np.float32)
                mat[:,0]=shift
                fp=folder/'features'/(a+'.npz')
                fp.parent.mkdir(exist_ok=True)
                meta=dict(run=run,source=a,ordered_receipts_sha256='raw-'+stage,
                          image_hashes=[f'{a}-{r["id"]}' for r in rows],**spec['scorer'])
                np.savez_compressed(fp,ids=ids,features=mat,provenance=json.dumps(meta))
                hashes[a]=plot.digest(fp)
                if stage=='confirm' and a!='reference':
                    for r in rows:
                        trace.append(write_json(folder/'observed'/a/(r['filename']+'.json'),
                                              dict(run=run,id=r['id'],seed=r['seed'],arm=a,heads=[a]*20)))
            timings=None
            if stage=='confirm':
                path=folder/'latency.json'
                sec=dict(stock=1.1,static=1.05,moment=1.)
                clock=dict(run=run,warmup=3,timed=10,order=timing_order(rows,arms),median_seconds=sec,
                           samples={a:[dict(id=r['id'],seed=r['seed'],seconds=sec[a]) for r in rows[3:13]] for a in arms})
                timings=dict(seconds=sec,clock=plot.rel(path),sha256=write_json(path,clock))
            ordinary=dict(run=run,n=400,feature_sha256=hashes,scores={a:{'fid':float(x*x)} for a,x in shifts.items()},
                          order_sha256=order,ordered_receipts_sha256='raw-'+stage)
            report=dict(attempt=attempt,folder=plot.rel(folder),run=run,process=ex['process'],observed=dict(
                count=len(arms)*400,ordered_sha256=reader.ls.objhash(trace)),ordinary=ordinary,timing=timings,
                embeddings=ex['embeddings'])
            return write_json(static/stage/'completion.json',report),report

        proofs={}
        for i,stage in enumerate(reader.PASSES):
            oldsha,old=self.phase(base,search,si,stage,dict(stock=1,static=3,late=4),10+i)
            newsha,new=static_phase(stage,search,si,{'moment':2},20+i)
            proofs[stage]=dict(donor_completion=oldsha,moment_completion=newsha,donor_run=old['run'],moment_run=new['run'],
                              embeddings=new['embeddings'],feature_sha256={a:(new if a=='moment' else old)['ordinary']['feature_sha256'][a]
                                                                         for a in STATIC_ARMS})
        sel0=write_json(sched/'selection.json',dict(selected='stock'))
        head=static/'selected_head.safetensors'
        head.write_bytes(b'mocked-selected')
        choice=dict(selected='stock',physical=spec['physical']['stock'],protocol=spec_sha,selected_head_sha256=plot.digest(head),
                    fids=scores(STATIC_ARMS,[1.,9.,4.],[1.,9.,4.]),sessions=proofs)
        sel1=write_json(static/'selection.json',choice)
        gate=write_json(static/'both_selections.json',dict(static_study=sel1,sibling=sel0,static_winner='stock',sibling_winner='stock'))
        holdsha,hold=static_phase('confirm',held,hi,dict(stock=5,static=4,moment=3),22,gate)
        fc={a:v['fid'] for a,v in hold['ordinary']['scores'].items()}
        term={}
        for a,b in [('moment','static'),('moment','stock'),('static','stock')]:
            val=fc[a]-fc[b]
            term[a+'_minus_'+b]=reader.ls.confidence(val,[val]*10)
        sec=hold['timing']['seconds']
        report=dict(n=400,both_selections_sha256=gate,protocol=spec_sha,process=hold['process'],primary='moment_minus_static',
                    secondary='selected_minus_stock',holdout_completion_sha256=holdsha,groups_sha256=hi['groups_sha256'],
                    physical=spec['physical'],features=hold['ordinary']['feature_sha256'],latency=hold['timing'],
                    seconds=sec,selected_over_stock=1.,moment_over_static=sec['moment']/sec['static'],fids=fc,
                    selected='stock',contrasts=term,selected_minus_stock=reader.ls.confidence(0.,[0.]*10))
        proof=write_json(static/'confirmation.json',report)
        write_json(static/'completion.json',dict(status='measured',both_selections=gate,confirmation_sha256=proof,
                   new_search_images=800,reused_search_images=1600,new_confirmation_images=1200))
        seal(static)
        metrics=SimpleNamespace(fid=lambda x,y:float((x[1][0,0]-y[1][0,0])**2))
        with patch.dict(reader.PROTOCOLS,{STATIC:spec_sha,SCHEDULE:base_sha}):
            points,intervals,pending=[],[],[]
            result=reader.collect(plot,metrics,points,intervals,pending)
            self.assertEqual(result[STATIC]['search_rank'],['stock','moment','static'])
            self.assertEqual([(x['method'],x['fid']) for x in points],[('stock',25.),('moment',9.),('static',16.)])
            self.assertEqual([(i['contrast'],i['difference']) for i in intervals if i['primary']],[('moment_minus_static',-7.)])
            self.assertEqual(len(pending),1)
            self.assertTrue(any('preregistered primary' in line for line in reader.markdown(result)))
            # Release archives cannot silently swap out a single traced denoiser role.
            t=self.root/hold['folder']/'observed/moment'/(held[0]['filename']+'.json')
            obs=plot.read(t)
            obs['heads'][0]='static'
            write_json(t,obs)
            with self.assertRaisesRegex(ValueError,'physical output-head trace'):
                reader.collect(plot,metrics,[],[],[])


if __name__=='__main__':
    unittest.main()
