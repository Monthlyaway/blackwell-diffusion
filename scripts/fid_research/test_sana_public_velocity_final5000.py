"""CPU checks for the registered velocity-head final allocation and its paired final receipt."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import Mock,patch

import numpy as np
import torch

import sana_public_velocity_final5000 as final
from test_sana_public_velocity_fid import fixture


def parent_inputs(winner='late',delta=-.2,ratio=1.05):
    ids={a:a+'-id' for a in final.head.ARMS}
    fids={p:{a:1.+float(a!=winner) for a in ids} for p in final.head.PASSES}
    fids['mean']=final.head.select(fids)[1]
    spec=dict(schedule=final.head.SCHEDULE,physical=ids)
    sel=dict(selected=winner,fids=fids,physical=ids[winner],distinct_prompts=400,schedule=final.head.SCHEDULE[winner])
    cs,ct={a:{'fid':5.} for a in ('stock',winner)},{a:1. for a in ('stock',winner)}
    if winner!='stock':
        cs[winner]={'fid':5.+delta}
        ct[winner]=ratio
    else:
        delta,ratio=0.,1.
    promote=winner!='stock' and delta<0 and ratio<=1.05
    conf=dict(selected=winner,n=400,speed_ratio=ratio,promote=promote,ordinary=dict(scores=cs),timing=dict(median_seconds=ct),
              selected_minus_stock={'full':dict(original=cs['stock'],candidate=cs[winner],delta={'fid':delta})})
    end=dict(status='measured',selected=winner,physical=ids[winner],search_images=2400,new_confirmation_images=400*len(cs),promote=promote)
    return spec,sel,conf,end


class ConditionalFinal(TestCase):
    def test_gate_boundary_ties_and_tampering(self):
        for winner,d,r,expected in [('static',-.1,1.05,True),('late',-.2,1.05001,False),
                                    ('stock',0,1,False),('late',0,1,False),('late',.2,.99,False)]:
            inputs=parent_inputs(winner,d,r)
            self.assertEqual(final.checked_gate(*inputs)['promote'],expected)
        for field in ('search','schedule','physical','ratio','parent','heldout','counts'):
            args=deepcopy(parent_inputs())
            spec,sel,confirm,done=args
            if field=='search':
                sel['fids']['search-b']['late']=10.
            if field=='schedule':
                sel['schedule']=sel['schedule'][::-1]
            if field=='physical':
                done['physical']=spec['physical']['static']
            if field=='ratio':
                confirm['timing']['median_seconds']['late']=1.06
            if field=='parent':
                done['promote']=False
            if field=='heldout':
                confirm['selected_minus_stock']['full']['delta']['fid']=.1
            if field=='counts':
                done['search_images']=800
            with self.assertRaises(ValueError):
                final.checked_gate(*args)

    def test_failed_gate_never_accesses_final_donor_or_allocates_artifact(self):
        with TemporaryDirectory() as temp, patch.object(final,'OUT',Path(temp)), \
                patch.object(final,'prepare',return_value=([],{},{})),patch.object(final,'gate',return_value={'promote':False}), \
                patch.object(final,'measure') as measure:
            for stage in ('gate','run','verify'):
                final.execute(stage)
            measure.assert_not_called()
            self.assertEqual(list(Path(temp).iterdir()),[])

    def test_export_roundtrip_bound_to_20_real_head_calls_and_release(self):
        pipe,heads=fixture()
        spec={'weights':{a:final.head.word_ids(v) for a,v in heads.items()},'release':'original'}
        arm='late'
        s=final.head.SCHEDULE[arm]
        ident=final.objhash(dict(release='original',heads=[spec['weights'][k] for k in s]))
        with TemporaryDirectory() as temp,patch.object(final,'OUT',Path(temp)/'final'),patch.object(final.head,'OUT',Path(temp)/'development'), \
                patch.object(final.head,'head_sources',return_value=heads),patch.object(final.stock,'release_identity',return_value='original'):
            final.freeze(final.OUT/'decision.json',{'fixture':True})
            sha=final.head.fit.save_exact(final.head.OUT/'selected_head.safetensors',heads['diagonal'])
            choice=dict(promote=True,selected=arm,physical=ident,schedule=s,parent={'selected_weights_sha256':sha})
            folder=final.export_head(spec,choice,replay=False)
            self.assertEqual(folder,final.export_head(spec,choice,replay=True))
            d=final.load_export(folder,pipe=pipe)
            def generate(*_):
                for _ in range(20):
                    pipe.transformer.proj_out(torch.ones(2,dtype=torch.bfloat16))
            with patch.object(final.study,'generate_one',side_effect=generate):
                d.image(arm,{})
                self.assertEqual(d.order,s)
            d.restore()
            p=folder/'heads.safetensors'
            p.write_bytes(p.read_bytes()+b'wrong')
            with self.assertRaisesRegex(ValueError,'export'):
                final.load_export(folder,pipe=pipe)

    def test_dedicated_two_arm_timing_replay_rejects_donor_or_malformed_samples(self):
        import statistics
        rows=[dict(id=str(i),seed=i,category='test') for i in range(13)]
        roles=['stock','static']
        schedule=final.timing_order(rows,roles)
        def clock(folder,deploy,actual,arms,run):
            self.assertEqual(arms,roles)
            samples={a:[dict(id=r['id'],seed=r['seed'],seconds=1.+r['seed']*.01) for r in actual[3:13]] for a in arms}
            times={a:statistics.median(v['seconds'] for v in s) for a,s in samples.items()}
            final.freeze(folder/'latency.json',dict(warmup=3,timed=10,order=schedule,samples=samples,median_seconds=times,run=run))
            return times
        with TemporaryDirectory() as temp,patch.object(final,'OUT',Path(temp)),patch.object(final.study,'benchmark',side_effect=clock) as live:
            plan=dict(head_schedules=final.head.SCHEDULE,schedule_physical={a:a for a in roles})
            with self.assertRaisesRegex(ValueError,'dedicated'):
                final.timing(None,rows,'static','run',plan,replay=True)
            new=final.timing(Mock(),rows,'static','run',plan,replay=False)
            self.assertEqual(final.timing(None,rows,'static','run',plan,replay=True),new)
            self.assertEqual(live.call_count,1)
            p=final.OUT/new['clock']
            p.write_bytes(p.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'bound'):
                final.timing(None,rows,'static','run',plan,replay=True)

    def test_final_exactly_one_new_bank_ten_paired_deletes_and_cpu_verification(self):
        rng=np.random.default_rng(725)
        real=rng.normal(size=(5000,5)).astype(np.float32)
        e=np.eye(5,dtype=np.float32)[0]
        orig,improved=real+e,real+.5*e
        labels=np.tile(np.arange(10),500)
        rows=[dict(id=str(i),seed=i) for i in range(5000)]
        arm='late'
        scores=final.gaussian_scores({'stock':orig,arm:improved},real,slice(None))
        plan=dict(reference_sha256='ref',gpu='5090',scorer={},group_assignments_sha256=final.objhash(labels.tolist()),physical={'released':'release'})
        proof=dict(score=scores['stock'],stock_completion_sha256='donor',run='prior',embeddings_sha256='text')
        choice=dict(selected=arm,physical='winner',schedule=final.head.SCHEDULE[arm],parent={'selection_sha256':'selection'})
        with TemporaryDirectory() as tmp, ExitStack() as contexts:
            root=Path(tmp)
            contexts.enter_context(patch.object(final,'ROOT',root))
            contexts.enter_context(patch.object(final,'OUT',root/'final'))
            for path in ['protocol.json','decision.json','deployment/deployment.json','timing.json']:
                final.freeze(final.OUT/path,{'fixture':path})
            for ns,name,val in [(final.archived,'released',(orig,real,proof)),(final.head.panels,'embeddings','text'),
                (final,'export_head',final.OUT/'deployment'),(final,'load_export',Mock()),(final.stock.joint.shared,'device_binding',{}),
                (final.head,'Traced',Mock()),(final.head,'call_audit',{'unique_images':5000}),(final.study,'groups',labels),
                (final,'timing',{'median_seconds':{'stock':.5,arm:.51},'sha256':'new-clock'})]:
                contexts.enter_context(patch.object(ns,name,return_value=val))
            feat={'reference':real.copy(),arm:improved}
            measure=contexts.enter_context(patch.object(final.study,'measure',return_value=(feat,dict(scores={arm:scores[arm]}))))
            final.measure('run',rows,{},plan,choice)
            self.assertEqual(measure.call_args.args[2],[arm])
            final.measure('verify',rows,{},plan,choice)
            self.assertIsNone(measure.call_args.args[-1])
            result=final.read(final.OUT/'confirmation.json')
            self.assertEqual((result['new_quality_images'],result['reused_stock_images'],result['n']),(5000,5000,5000))
            cmp=result['statistics']['selected_minus_stock']
            self.assertAlmostEqual(cmp['value'],-.75,places=6)
            np.testing.assert_allclose(cmp['deleted'],[-.75]*10,atol=1e-6)
            self.assertTrue((final.OUT/'verified.sha256').exists())
            feat['reference']+=.01
            with self.assertRaisesRegex(ValueError,'reference'):
                final.measure('verify',rows,{},plan,choice)


if __name__=='__main__':
    main()
