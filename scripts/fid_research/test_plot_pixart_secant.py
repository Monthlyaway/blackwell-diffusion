"""Check physical FID secant provenance, shared checkpoints and ordinary deployment timing."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import plot_fid_latency as plot
import plot_pixart_secant as chart
from plot_deployment_summary import panel_rows
from test_plot_pixart_masked_kv import flat_fid, save

fd = chart.fd


class TestSecantReport(unittest.TestCase):
    def test_pending_has_no_costs_or_measurements(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            protocol = save(root/'protocol.json', {})
            with patch.object(fd,'OUT',root), patch.object(plot,'rel',str):
                rows, intervals, pending = [], [], []
                self.assertIsNone(chart.collect(plot,None,rows,intervals,pending))
                self.assertEqual((rows,intervals),([],[]))
                self.assertEqual(pending,[dict(model='pixart',study=root.name,missing=[str(root/'confirm/completion.json')],
                                               protocol_sha256=protocol)])

    def test_costs_need_a_complete_closed_ledger(self):
        with TemporaryDirectory() as d, patch.object(plot,'rel',str):
            root = Path(d)
            folder = root/'attempts'
            started = '2026-12-07T00:00:00+00:00'
            closed = dict(open=False,started=started,finished='2026-12-07T00:00:03+00:00',elapsed_seconds=3.)
            save(folder/'fit-0000.json',dict(closed,result_exists=False))
            self.assertIsNone(chart.stage_costs(plot,root)['fit']['seconds'])
            p = folder/'fit-0001.json'
            save(p,dict(closed,result_exists=True))
            c = chart.stage_costs(plot,root)['fit']
            self.assertEqual(c['seconds'],6.)
            self.assertEqual(c['attempts'][-1]['sha256'],plot.digest(p))
            p.rename(folder/'fit-0002.json')
            self.assertIsNone(chart.stage_costs(plot,root)['fit']['seconds'])
            save(p,dict(open=True,started=started))
            self.assertIsNone(chart.stage_costs(plot,root)['fit']['seconds'])
            self.assertIsNone(chart.stage_costs(plot,root)['search']['seconds'])

    def test_routing_and_cotiming(self):
        for distinct in (1,2,3):
            with self.subTest(distinct=distinct), TemporaryDirectory(dir=fd.parent.ROOT) as d:
                self.exercise(Path(d),distinct)

    def test_training_direction_from_physical_feature_archives(self):
        with TemporaryDirectory() as d:
            root,peer=Path(d)/'secant',Path(d)/'ste'
            folder=root/'fit'
            center=[.5,.5]
            rows=[dict(id=f'r{i}',filename=f'r{i}',category=str(i%10),seed=i) for i in range(40)]
            ids=[r['id'] for r in rows]
            scorer=dict(clean=True)
            spec=dict(center=center,panels=dict(fit=dict(manifest='40')),scorer=scorer)
            points={fd.BASE:[0.,0.],fd.CENTER:center,**fd.probes(center)}
            aliases={a:a for a in points}
            physical={a:'packed_'+a for a in points}
            arms=[*fd.PROBES,fd.CENTER]
            parent_impl=save(peer/'implementation.json',{})
            parent_protocol=save(peer/'protocol.json',{})
            run=save(folder/'execution.json',dict(stage='fit',impl='impl',fixed_down=True,scorer=scorer,
                parent_impl=parent_impl,arms=arms,aliases=aliases,physical=physical,reuse_parent_center=False,manifest='40'))
            schedule=fd.grid.orders(rows,arms,'supplement/physical-secants/fit')
            signatures=[]
            image_hashes={k:[] for k in arms}
            for r in rows:
                images={}
                for k in arms:
                    images[k]=save(folder/'images'/k/(r['filename']+'.png'),dict(id=r['id'],arm=k))
                    image_hashes[k].append(images[k])
                signatures.append(save(folder/'rows'/(r['filename']+'.json'),dict(id=r['id'],order=schedule[r['id']],
                    run=run,seed=r['seed'],images=images)))
            receipt=fd.objhash(signatures)
            rng=np.random.default_rng(192)
            def fixture(n):
                x=np.zeros((n,2048),np.float32)
                x[:,:4]=rng.normal(size=(n,4))
                return x
            def archive(path,x,meta):
                path.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(path,features=x,ids=ids,provenance=json.dumps(meta))
                return plot.digest(path)
            def matrix_sha(x):
                return fd.sha_tensor(torch.from_numpy(x))
            x,real=fixture(40),fixture(2500)
            meta=dict(scorer,source='fixed-order native PixArt center',protocol=parent_protocol,gains=center,
                      image_hashes=image_hashes[fd.CENTER])
            center_path=peer/'fit_center_features.npz'
            save(peer/'fit_center_features.json',dict(source=meta,archive_sha256=archive(center_path,x,meta),
                                                      features_sha256=matrix_sha(x)))
            mats={a:fixture(40) for a in fd.PROBES}
            ars={}
            for a,v in mats.items():
                path=folder/'features'/(a+'.npz')
                meta=dict(scorer,source=a,run=run,physical_sha256=physical[a],ordered_receipts_sha256=receipt,
                          image_hashes=image_hashes[a])
                ars[a]=archive(path,v,meta)
            center_fid,cot=fd.objective(x,real)
            scores={a:fd.fid_terms(v,real)['fid'] for a,v in mats.items()}
            g,p=fd.secants(scores,mats,cot)
            lock=dict(run=run,physical=physical,fit_manifest='40',reused_parent_center=False,physical_probe_images=160,
                      center_features=matrix_sha(x),real_features=matrix_sha(real),native_validation={'layers':280},
                      center_fid=center_fid,ordered_receipts_sha256=receipt,endpoint_fids=scores,endpoint_archives=ars,
                      endpoint_features={a:matrix_sha(v) for a,v in mats.items()},
                      fid_secant=fd.vector_stats(g),projected_feature_secant=fd.vector_stats(p),two_secants_cosine=fd.cosine(g,p),
                      points=fd.candidate_points(center,g),synthesis_seconds_this_attempt=1.,feature_and_solver_seconds_this_attempt=.5,
                      fit_wall_seconds_this_attempt=2.)
            full,terminal=[0.,1.],[.75,-.125]
            peer_hash=save(peer/'fit/completion.json',dict(features=matrix_sha(x),fid=center_fid,full_gradient=full,
                terminal_gradient=terminal,session_wall_seconds=3.))
            vec=dict(full=full,terminal=terminal,fid_secant=g,feature_secant=p)
            comparisons={f'{l}_vs_{r}':dict(cosine=fd.cosine(vec[l],vec[r]),
                sign_agreement=(np.sign(vec[l])==np.sign(vec[r])).tolist())
                for l in ('fid_secant','feature_secant') for r in fd.parent.FAMILIES}
            def seal(data):
                sha=save(folder/'completion.json',data)
                save(folder/'ste_comparison.json',dict(parent_fit=peer_hash,secant_fit=sha,vectors={k:fd.vector_stats(v) for k,v in vec.items()},
                     comparisons=comparisons,secant_fit_wall_seconds_this_attempt=2.,parent_fit_reported_seconds=3.))
            with patch.object(fd,'OUT',root),patch.object(fd.parent,'OUT',peer),patch.object(fd,'training_reference',return_value=real), \
                    patch.object(fd.parent,'packed_weights',return_value=(None,aliases,physical)):
                seal(lock)
                result,budget=chart.gradient_evidence(plot,spec,rows,'impl')
                self.assertEqual((result,budget['endpoint_fids'],budget['components']), (lock['points'],scores,vec))
                for change,message in ((dict(endpoint_fids=dict(scores,k_minus=scores['k_minus']+.5)),'endpoint training FID'),
                        (dict(projected_feature_secant=fd.vector_stats([0.,0.])), 'Secant components'),
                        (dict(endpoint_archives=dict(ars,k_minus='corrupt')),'probe feature archive')):
                    seal(dict(lock,**change))
                    with self.assertRaisesRegex(ValueError,message):
                        chart.gradient_evidence(plot,spec,rows,'impl')

    def exercise(self,tmp,distinct):
        root,peer = tmp/'secant',tmp/'ste'
        c = fd.CENTER
        center = [.5,.5]
        other = [.125,.25]
        fit = {fd.BASE:[0.,0.],c:center,'secant_0':[.75,.5],'secant_1':other}
        full_parameters = center if distinct==1 else other
        best = {1:c,2:'secant_1',3:'secant_0'}[distinct]
        params = dict(fit,secant=fit[best],full=full_parameters)
        def hashes(points):
            return {k:json.dumps(v) for k,v in points.items()}
        ids = {stage:[dict(id=f'{stage}{i}',seed=i,category=str(i%10)) for i in range(n)]
               for stage,n in [('fit',40),('search',100),('confirm',400)]}
        panels = {k:dict(manifest='manifest_'+k) for k in ids}
        spec = dict(center=center,panels=panels,calibration='cal',scorer={'policy':'test'},real2500='real',grid_selection='grid')
        parent_impl = save(peer/'implementation.json',{})
        parent_protocol = save(peer/'protocol.json',{})
        plan = dict(parent_impl=parent_impl,parent_protocol=parent_protocol,panels=panels,center=center,scorer=spec['scorer'],
                    calibration='cal',probe_step=fd.H,radii=fd.RADII,physical_probes=fd.probes(center),
                    real_fit2500_sha256='real',center_physical_search='grid')
        protocol = save(root/'protocol.json',dict(design=plan))
        relative_source = str((peer/'implementation.json').relative_to(fd.parent.ROOT))
        impl = save(root/'implementation.json',dict(protocol=protocol,sources={relative_source:parent_impl}))
        fit_hash = save(root/'fit/completion.json',{})
        peer_search = dict(winners={'full':'ste_chosen'},aliases={'ste_chosen':'ste_chosen'},
                           points={'ste_chosen':full_parameters},scores={'ste_chosen':{'fid':4.}})
        save(peer/'search/selection.json',peer_search)
        save(peer/'confirm/completion.json',{})
        stage_data = {}
        for stage in ('search','confirm'):
            folder = root/stage
            search = stage=='search'
            old = peer/stage/('selection.json' if search else 'completion.json')
            selected = None if search else plot.digest(root/'search/selection.json')
            old_run = save(old.parent/'execution.json',{})
            labels = list(fd.OPTIONS) if search else chart.LABELS
            physical = hashes(fit if search else params)
            known = {json.dumps(center):'parent_center'}
            if full_parameters!=center:
                known[json.dumps(full_parameters)]='ste_chosen'
            mapping,needed = fd.routing(labels,physical,known)
            run = save(folder/'execution.json',dict(impl=impl,fit=fit_hash,selection=selected,manifest=panels[stage]['manifest'],
                   embeddings='emb',physical=physical,parent_result=plot.digest(old),parent_execution=old_run,
                   mapping={k:list(v) for k,v in mapping.items()},generated=needed,fixed_down=search))
            def matrix(x):
                return np.full((len(ids[stage]),1),x,dtype=np.float32)
            prior = {'reference':matrix(1.)}
            new = {'reference':matrix(1.125)}
            for k,(source,a) in mapping.items():
                bank = prior if source=='parent' else new
                if search:
                    bank[a] = matrix(2. if physical[k]==physical[best] else 4.)
                else:
                    bank[a] = matrix({'secant':2.,'parent_center':4.,'ste_chosen':3.}[a])
            sigs = [{'feature_sha256':{a:f'{stage}/{i}/{a}' for a in bank}} for i,bank in enumerate((prior,new))]
            stage_data[stage] = ((prior,sigs[0],known,old),(new,sigs[1]))
            sources, scores = {}, {}
            for k,(source,a) in mapping.items():
                bank,source_hash,p = (prior,sigs[0],old.parent) if source=='parent' else (new,sigs[1],folder)
                sources[k] = dict(dataset=source,arm=a,physical=physical[k],feature_sha256=source_hash['feature_sha256'][a],
                                  relative_features=str((p/'features'/(a+'.npz')).relative_to(fd.parent.ROOT)))
                scores[k] = flat_fid(bank[a],prior['reference'])
            repeated = dict(new_reference_sha256=sigs[1]['feature_sha256']['reference'],
                            canonical_reference_sha256=sigs[0]['feature_sha256']['reference'],max_abs=.125,max_row_relative_l2=.125)
            report = dict(run=run,fit=fit_hash,points=fit if search else params,physical=physical,parent_result=plot.digest(old),
                          n=len(ids[stage]),new_images=len(needed)*len(ids[stage]),reference_repeat=repeated if needed else None,
                          reference_sha256=sigs[0]['feature_sha256']['reference'],scores=scores,sources=sources)
            if search:
                self.assertEqual(fd.winner(scores),best)
                save(folder/'selection.json',dict(report,winner=best,gains=fit[best],secant_minus_full=scores[best]['fid']-4.))
                continue
            by_hash = {}
            for k in labels:
                by_hash.setdefault(physical[k],k)
            arms = list(by_hash.values())
            self.assertEqual(len(arms),distinct)
            times = {k:2.+i for i,k in enumerate(arms)}
            cohort = ids[stage]
            samples = {k:[dict(id=r['id'],seed=r['seed'],seconds=v) for r in cohort[3:13]] for k,v in times.items()}
            timing = dict(run=run,samples=samples,warmup=3,timed=10,median_seconds=times,order=fd.grid.timing_order(cohort,arms))
            clock_hash = save(folder/'latency.json',timing)
            contrasts = {}
            for k in (c,'full'):
                delta = scores['secant']['fid']-scores[k]['fid']
                contrasts[k] = dict(full=dict(delta=dict(fid=delta)),leave_group_out=[dict(delta=dict(fid=delta))]*10,
                                    intervals=dict(fid=dict(delete_group_se=0.,approximate_t95=[delta,delta])))
            end = dict(report,status='measured',selection=selected,latency=clock_hash,contrasts=contrasts,
                       seconds={k:times[by_hash[physical[k]]] for k in labels})
            done = folder/'completion.json'
            save(done,end)
            parents = [dict(model='pixart',method=a,protocol=chart.PARENT,fid=flat_fid(prior[a],prior['reference'])['fid'])
                       for a in known.values()]
        with ExitStack() as stack:
            def mock(obj,name,**kwargs):
                return stack.enter_context(patch.object(obj,name,**kwargs))
            mock(fd,'OUT',new=root)
            mock(fd.parent,'OUT',new=peer)
            mock(fd,'load',return_value=(spec,ids))
            mock(chart,'gradient_evidence',return_value=(fit,{}))
            mock(fd.parent,'packed_weights',side_effect=lambda p:(None,None,hashes(p)))
            mock(fd,'verified_peer',side_effect=lambda stage,s,r,e:stage_data[stage][0])
            measure = mock(fd.grid,'measure',side_effect=lambda folder,*args,**kw:stage_data[folder.name][1])
            mock(fd,'fid_terms',new=flat_fid)
            mock(plot,'fid_terms',new=flat_fid)
            metrics = plot.FeatureMetrics(tmp)
            def collect():
                points,intervals,pending = list(parents),[],[]
                costs = chart.collect(plot,metrics,points,intervals,pending)
                self.assertFalse(pending)
                return points[len(parents):],intervals,costs
            points,contrasts,costs = collect()
            self.assertTrue(all(c.kwargs.get('deployment') is None for c in measure.call_args_list))
            self.assertEqual(len(points),distinct)
            self.assertEqual({r['timing_sha256'] for r in points},{clock_hash})
            self.assertEqual({r['calls'] for r in points},{10})
            self.assertEqual({r['contrast'] for r in contrasts},{'secant_minus_'+c,'secant_minus_full'})
            self.assertFalse(any(r['primary'] for r in contrasts))
            if distinct==1:
                self.assertEqual(set(json.loads(points[0]['parameters_json'])['roles']),set(labels))
                self.assertEqual({r['difference'] for r in contrasts},{0.})
            self.assertEqual(costs['unique_confirm_images'],400 if distinct==3 else 0)
            dummy = dict(points[0],protocol=chart.PARENT)
            self.assertEqual(panel_rows([dummy,*points],'pixart'),points)
            if distinct==3:
                # Both FID400 protocols must remain visible in the full figure.
                with patch.object(plot.plt.Figure,'text',autospec=True,side_effect=plot.plt.Figure.text) as text:
                    plot.render([dummy,*points],contrasts,tmp)
                annotations=[str(c.args[3]) for c in text.call_args_list]
                self.assertIn(chart.TITLE,annotations)
                self.assertTrue(any('full-trajectory' in s.lower() and s!=chart.TITLE for s in annotations))
                self.assertTrue(any('FID secant − full STE' in s for s in annotations))
            for protocol in ('fresh_final5000','pixart_masked_kv5000','pixart_trajectory5000'):
                final = dict(dummy,protocol=protocol,count=5000)
                self.assertEqual(panel_rows([dummy,*points,final],'pixart'),[final])
            for change,error in (
                (dict(seconds=dict(end['seconds'],secant=20.)), 'co-timed'),
                (dict(sources=dict(end['sources'],secant=dict(end['sources']['secant'],feature_sha256='changed'))),'feature path'),
                (dict(reference_sha256='changed'),'physical routing'),
                (dict(reference_repeat={}), 'reported drift'),
            ):
                save(done,dict(end,**change))
                with self.assertRaisesRegex(ValueError,error):
                    collect()
                save(done,end)


if __name__=='__main__':
    unittest.main()
