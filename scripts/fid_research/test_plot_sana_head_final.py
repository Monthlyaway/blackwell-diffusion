"""Synthetic CPU coverage for the gated 5000-image released SANA head publication."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.torch import save_file
import torch

import plot_fid_latency as plot
import plot_sana_head_final as reader

src=reader.source


def put(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(value))
    return plot.digest(path)


def seal(root):
    path=root/'completion.json'
    (root/'verified.sha256').write_text(f'{plot.digest(path)}  {plot.rel(path)}\n')


class SealedHeadFinal(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home=Path(tmp.name)
        self.out,self.parent,self.donor,self.common=[self.home/k for k in ('final','parent','donor','common')]
        for obj,k,v in [(plot,'ROOT',self.home),(src,'OUT',self.out),(src.head,'OUT',self.parent),
                        (src.archived.public,'OUT',self.donor),(src.archived.public,'COMMON',self.common)]:
            ctx=patch.object(obj,k,v)
            ctx.start()
            self.addCleanup(ctx.stop)
        self.points,self.pairs,self.pending,self.reject=[],[],[],[]
        self.metrics=SimpleNamespace(values={})
        self.rows=[dict(id=f'row-{i}',filename=f'f-{i}',seed=i+1700,category=str(i%10)) for i in range(5000)]
        self.labels=src.study.groups(self.rows)
        self.arm='late'

    def collect(self):
        return reader.collect(plot,self.metrics,self.points,self.pairs,self.pending,self.reject)

    def gates(self,advance=True):
        for folder in (self.out,self.parent,self.donor,self.common):
            folder.mkdir(exist_ok=True)
        self.weights={r:{'weight':torch.full((32,2240),float(i),dtype=torch.bfloat16),
                         'bias':torch.full((32,),float(i),dtype=torch.bfloat16)} for i,r in enumerate(('stock','diagonal'))}
        headwords={r:src.head.word_ids(v) for r,v in self.weights.items()}
        physical={a:src.objhash(dict(release='release',heads=[headwords[k] for k in s])) for a,s in src.head.SCHEDULE.items()}
        spec=dict(weights=headwords,schedule=src.head.SCHEDULE,physical=physical,release='release')
        psha=put(self.parent/'protocol.json',spec)
        path=self.home/'cohort.json'
        msha=put(path,self.rows)
        refs=src.objhash(['reference-'+r['id'] for r in self.rows])
        common=put(self.common/'protocol.json',{'files':{'final_manifest':dict(path=plot.rel(path),sha256=msha)}})
        put(self.common/'reference_inputs.json',dict(n=5000,manifest=msha,ordered_ids_sha256=src.objhash([r['id'] for r in self.rows]),ordered_jpeg_sha256=refs))
        donor_spec=put(self.donor/'protocol.json',{'arm':'stock'})
        donor_dec=put(self.donor/'decision.json',dict(arms=['stock'],physical={'stock':'release'},protocol_sha256=donor_spec))
        self.plan=dict(parent_protocol_sha256=psha,eligibility=src.ELIGIBLE,head_schedules=src.head.SCHEDULE,head_words=headwords,
                       schedule_physical=physical,physical={'released':'release'},gpu='NVIDIA GeForce RTX 5090',scorer={'mode':'clean'},
                       reference_sha256=refs,common_protocol_sha256=common,stock_protocol_sha256=donor_spec,stock_decision_sha256=donor_dec,
                       group_assignments_sha256=src.objhash(self.labels.tolist()),release_repo='fixture',release_revision='abc',
                       panel=dict(n=5000,reference_jpeg_count=5000,manifest=plot.rel(path),manifest_sha256=msha,
                                  references_sha256=refs,ordered_rows_sha256=src.objhash(self.rows)))
        sig=put(self.out/'protocol.json',self.plan)
        for obj,k,sha in [(reader,'PROTOCOL_SHA',sig),(src,'PARENT',psha)]:
            ctx=patch.object(obj,k,sha);ctx.start();self.addCleanup(ctx.stop)
        a=self.arm if advance else 'stock'
        fids={a:8. if a==self.arm and advance else (9. if a=='stock' else 12.) for a in src.head.ARMS}
        phases={p:fids for p in src.head.PASSES}
        search=[put(self.parent/p/'completion.json',{'phase':p}) for p in src.head.PASSES]
        selected=self.parent/'selected_head.safetensors'
        save_file(self.weights['diagonal' if advance else 'stock'],str(selected))
        sel=dict(fids=dict(phases,mean=fids),selected=a,schedule=src.head.SCHEDULE[a],physical=physical[a],distinct_prompts=400,
                 protocol=psha,sessions=search,selected_head_sha256=plot.digest(selected))
        ts={r:1. for r in ('stock',a)}
        f400={'stock':10.,**({a:9.5} if advance else {})}
        delta=f400[a]-f400['stock']
        conf=dict(selected=a,n=400,speed_ratio=1.,promote=advance,ordinary={'scores':{r:{'fid':v} for r,v in f400.items()}},
                  timing=dict(median_seconds=ts,latency_sha256=put(self.parent/'confirm/latency.json',{})),
                  selected_minus_stock={'full':dict(candidate={'fid':f400[a]},original={'fid':10.},delta={'fid':delta})},
                  selection=put(self.parent/'selection.json',sel))
        done=dict(protocol=psha,selection=conf['selection'],confirmation=put(self.parent/'confirmation.json',conf),
                  selected=a,physical=physical[a],status='measured',search_images=2400,
                  new_confirmation_images=800 if advance else 400,promote=advance)
        h=put(self.parent/'completion.json',done)
        seal(self.parent)
        proof=dict(verified_completion=h,selection_sha256=done['selection'],confirmation_sha256=done['confirmation'],
                   parent_sessions_sha256=search,confirm_session_sha256=put(self.parent/'confirm/completion.json',{}),
                   selected_weights_sha256=plot.digest(selected))
        self.decision=src.checked_gate(spec,sel,conf,done)|dict(parent=proof,protocol_sha256=sig,new_final_images=5000 if advance else 0)
        self.decision_sha=put(self.out/'decision.json',self.decision)

    def clock(self,folder,roles,run,seconds):
        return put(folder/'latency.json',dict(run=run,warmup=3,timed=10,order=reader.timing_order(self.rows,roles),
                   median_seconds=seconds,samples={a:[dict(id=r['id'],seed=r['seed'],seconds=t) for r in self.rows[3:13]] for a,t in seconds.items()}))

    def finals(self):
        plan=self.plan
        a=self.arm
        self.secs={'stock':.74,a:.81}
        self.banks={'reference':np.zeros((5000,1),np.float32),'stock':np.ones((5000,1),np.float32)*3,
                    a:np.where(self.labels<4,1.,2.)[:,None].astype(np.float32)}
        def univariate(m):
            mu=m.mean(dtype=np.float64)
            cov=m.var(ddof=1,dtype=np.float64)
            return dict(fid=float(mu**2+cov),mean_squared_distance=float(mu**2),covariance_distance=float(cov))
        full={r:univariate(self.banks[r]) for r in ('stock',a)}
        deleted=[{r:univariate(self.banks[r][self.labels!=i]) for r in ('stock',a)} for i in range(10)]
        diff=full[a]['fid']-full['stock']['fid']
        pair=src.head.confidence(diff,[v[a]['fid']-v['stock']['fid'] for v in deleted])
        self.stats=dict(scores=full,deleted=deleted,selected_minus_stock=pair)
        decision=plan['stock_decision_sha256']
        oldex=dict(arms=['stock'],physical={'stock':'release'},protocol_sha256=plan['stock_protocol_sha256'],decision_sha256=decision,
                   gpu=plan['gpu'],references_sha256=plan['reference_sha256'],embeddings_sha256='embeds')
        oldrun=put(self.donor/'execution.json',oldex)
        oldclock=self.clock(self.donor,['stock'],oldrun,{'stock':1.5})
        dh={'stock':'stock-features','reference':'stock-reference'}
        oldscore=dict(n=5000,arms=['stock'],run=oldrun,physical=oldex['physical'],decision_sha256=decision,latency_sha256=oldclock,
                      order_sha256=src.objhash(src.head.orders(self.rows,['stock'],'masked-kv/ordinary')),
                      feature_sha256=dh,statistics={'scores':{'stock':full['stock']}},rows_sha256='donor-rows',median_seconds={'stock':1.5})
        oldend=put(self.donor/'completion.json',dict(status='measured',n=5000,unique_arms=1,run=oldrun,
                   confirmation_sha256=put(self.donor/'confirmation.json',oldscore),latency_sha256=oldclock))
        seal(self.donor)
        donor=dict(stock_completion_sha256=oldend,run=oldrun,embeddings_sha256='embeds',feature_sha256=dh,score=full['stock'],
                   seconds=1.5,clock=plot.rel(self.donor/'latency.json'),latency_sha256=oldclock)
        export=self.out/'deployment';export.mkdir()
        weights=export/'heads.safetensors'
        save_file({r+'.'+k:v for r,data in self.weights.items() for k,v in data.items()},str(weights))
        physical=self.plan['schedule_physical'][a]
        deploy=put(export/'deployment.json',dict(selected=a,schedule=src.head.SCHEDULE[a],physical=physical,
                   base_release='release',release_repo=plan['release_repo'],release_revision=plan['release_revision'],
                   head_words=plan['head_words'],weights_sha256=plot.digest(weights),decision_sha256=self.decision_sha))
        ex=dict(decision_sha256=self.decision_sha,protocol_sha256=reader.PROTOCOL_SHA,donor_completion_sha256=oldend,donor_execution_sha256=oldrun,
                deployment_sha256=deploy,candidate=a,candidate_physical=physical,stock_physical='release',gpu=plan['gpu'],
                references_sha256=plan['reference_sha256'],embeddings_sha256='embeds')
        run=put(self.out/'execution.json',ex)
        roles=['stock',a]
        self.clockfile=self.out/'timing/attempt/latency.json'
        tsha=self.clock(self.clockfile.parent,roles,run,self.secs)
        tm=dict(run=run,physical={r:plan['schedule_physical'][r] for r in roles},process=['boot',7,42],
                clock=str(self.clockfile.relative_to(self.out)),sha256=tsha,median_seconds=self.secs,
                observed=src.head.SCHEDULE[a],stock_observed=src.head.SCHEDULE['stock'])
        ordinary=dict(n=5000,run=run,feature_sha256={a:'head-features','reference':'head-reference'},
                      order_sha256=src.objhash(src.head.orders(self.rows,[a],'masked-kv/ordinary')),scores={a:full[a]},
                      ordered_receipts_sha256='head-rows')
        calls=dict(unique_images=5000,sessions=1,processes=[['boot',6,41]],observed_schedule={a:src.head.SCHEDULE[a]})
        report=dict(n=5000,new_quality_images=5000,reused_stock_images=5000,stage='final5000',run=run,selected=a,
                    physical=physical,schedule=src.head.SCHEDULE[a],stock_donor=donor,selection_sha256=self.decision['parent']['selection_sha256'],
                    decision_sha256=self.decision_sha,deployment_sha256=deploy,groups_sha256=plan['group_assignments_sha256'],
                    ordinary=ordinary,calls=calls,paired_timing=tm,timing_sha256=put(self.out/'timing.json',tm),
                    median_seconds=self.secs,statistics=self.stats)
        put(self.out/'completion.json',dict(status='measured',n=5000,selected=a,run=run,confirmation_sha256=put(self.out/'confirmation.json',report),
            deployment_sha256=deploy,latency_sha256=tsha,stock_completion_sha256=oldend))
        seal(self.out)
        self.oldrun,self.run=oldrun,run
        def bank(_plot,folder,rows,hashes,key,policy,run,receipts):
            return self.banks[key],{'image_hashes':['reference-'+r['id'] for r in rows]},folder/'ordinary/features'/(key+'.npz')
        # Reuse the full feature-space implementation on its exact 1D nonzero subspace.
        ap=patch.object(reader,'read_bank',side_effect=bank)
        ap.start();self.addCleanup(ap.stop)
        trace=patch.object(reader,'check_trace')
        trace.start();self.addCleanup(trace.stop)

    def test_unsealed_parent_and_gate_do_not_open_partial_scores(self):
        self.out.mkdir();put(self.out/'confirmation.json',{'incomplete':True})
        with patch.object(plot,'read',side_effect=AssertionError('unsealed scores read')):
            self.assertIsNone(self.collect())
        self.assertEqual((self.points,self.pairs,self.reject),([],[],[]))
        self.assertEqual(len(self.pending),1)

    def test_closed_gate_records_zero_and_never_opens_final_measurements(self):
        self.gates(False)
        with patch.object(reader,'measured',side_effect=AssertionError('opened final')):
            self.assertIsNone(self.collect())
        self.assertEqual(self.reject[0]['n'],0)
        self.assertEqual(self.reject[0]['status'],'not_advanced')
        self.assertEqual((self.pending,self.points,self.pairs),([],[],[]))

    def test_forged_promotion_fails_before_final_reads(self):
        self.gates(False)
        put(self.out/'decision.json',dict(self.decision,promote=True,new_final_images=5000))
        with patch.object(reader,'measured',side_effect=AssertionError('opened final')), self.assertRaisesRegex(ValueError,'allocation'):
            self.collect()

    def test_promoted_waits_for_both_final_and_donor_seals(self):
        self.gates()
        put(self.out/'completion.json',{'partial':True})
        with patch.object(reader,'measured',side_effect=AssertionError('opened final')):
            self.assertIsNone(self.collect())
        self.assertEqual(len(self.pending[0]['missing']),2)
        self.assertEqual(self.points,[])

    def test_changed_common_reference_is_rejected(self):
        self.gates();self.finals()
        stamp=self.common/'reference_inputs.json'
        put(stamp,dict(plot.read(stamp),ordered_jpeg_sha256='another-reference-cohort'))
        with self.assertRaisesRegex(ValueError,'common MJHQ'):
            self.collect()
        self.assertEqual((self.points,self.pairs),([],[]))

    def test_native_trace_checks_prompt_and_every_step_for_each_session(self):
        rows=self.rows[:2]
        plan=dict(head_words={'stock':'unmodified','diagonal':'fitted'},head_schedules=src.head.SCHEDULE)
        folder=self.out/'ordinary'
        session=folder/'sessions/attempt'
        hashes={}
        file=session/'session.json'
        hashes[str(file.relative_to(folder))]=put(file,dict(resident=plan['head_words'],run='quality',process=['boot',12,369]))
        for row in rows:
            file=session/self.arm/(row['filename']+'.json')
            hashes[str(file.relative_to(folder))]=put(file,dict(arm=self.arm,id=row['id'],seed=row['seed'],run='quality',
                                                     heads=src.head.SCHEDULE[self.arm],rgb_sha256='pixels'))
        receipt=dict(sessions=1,processes=[['boot',12,369]],root_sha256=src.objhash(hashes))
        reader.check_trace(plot,self.out,receipt,rows,plan,self.arm,'quality')
        changed=plot.read(file)
        changed['heads'][7]='diagonal'
        hashes[str(file.relative_to(folder))]=put(file,changed)
        receipt['root_sha256']=src.objhash(hashes)
        with self.assertRaisesRegex(ValueError,'head sequence'):
            reader.check_trace(plot,self.out,receipt,rows,plan,self.arm,'quality')

    def test_measured_separate_stock_source_fresh_clock_absolute_and_paired_intervals(self):
        self.gates();self.finals()
        prior=dict(model='sana',protocol='sana_public5000',method='stock',timing_source=plot.rel(self.donor/'latency.json'),seconds=1.5)
        self.points.append(prior)
        evidence=self.collect()
        self.assertEqual((self.reject,self.pending),([],[]))
        self.assertEqual(self.points[0],prior)
        self.assertEqual([(r['method'],r['seconds']) for r in self.points[1:]],[('stock',.74),(self.arm,.81)])
        self.assertEqual({r['timing_source'] for r in self.points[1:]},{plot.rel(self.clockfile)})
        params=[json.loads(r['parameters_json']) for r in self.points[1:]]
        self.assertEqual([p['generation_run'] for p in params],[self.oldrun,self.run])
        self.assertEqual([p['timing_run'] for p in params],[self.run,self.run])
        self.assertEqual(params[0]['generation_score_source'],plot.rel(self.donor/'confirmation.json'))
        self.assertEqual(params[1]['generation_score_source'],plot.rel(self.out/'confirmation.json'))
        self.assertEqual(params[0]['reference_array_sha256'],params[1]['reference_array_sha256'])
        pair=evidence['paired']
        self.assertLess(pair['difference'],0.)
        self.assertEqual(self.pairs,[pair])
        np.testing.assert_allclose(pair['approximate_t95'],self.stats['selected_minus_stock']['t95'])
        self.assertEqual(pair['source_sha256'],plot.digest(self.out/'confirmation.json'))
        self.assertEqual(pair['group_hash'],self.plan['group_assignments_sha256'])
        for row in self.points[1:]:
            a=row['method']; x=evidence['absolute'][a]
            self.assertEqual([row['fid_t95_lo'],row['fid_t95_hi']],x['approximate_t95'])
            self.assertLessEqual(row['fid_t95_lo'],row['fid']);self.assertGreaterEqual(row['fid_t95_hi'],row['fid'])
        self.assertGreater(evidence['absolute'][self.arm]['se'],0.)
        self.assertIn('paired 95%','\n'.join(reader.markdown(evidence)))
        json.dumps(evidence,allow_nan=False)

    def test_mixed_donor_clock_and_corrupt_head_fail_before_publication(self):
        self.gates();self.finals()
        clock=self.out/'timing.json'
        original=plot.read(clock)
        put(clock,dict(original,clock='../donor/latency.json'))
        with self.assertRaisesRegex(ValueError,'timing'):
            self.collect()
        put(clock,original)
        with (self.out/'deployment/heads.safetensors').open('ab') as file:
            file.write(b'changed')
        with self.assertRaisesRegex(ValueError,'checkpoint'):
            self.collect()
        self.assertEqual((self.points,self.pairs),([],[]))


if __name__=='__main__':
    unittest.main()
