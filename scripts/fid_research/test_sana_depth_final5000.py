"""CPU tests for the ordinary SANA depth FID5000 lineage and paired comparisons."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import sana_depth_final5000 as f
from search_fid_features import fid_terms


class DepthFinalTests(unittest.TestCase):
    def test_paired_fid_and_two_controls_with_and_without_alias(self):
        rng = np.random.default_rng(91)
        real = rng.normal(size=(40,5))
        labels = np.tile(np.arange(10),4)
        arrays = {n:rng.normal(size=real.shape) for n in f.ROLES}
        for tied in (False,True):
            ids = dict(baseline='b',anchor='b' if tied else 'a',selected='s')
            roles,arms = f.physical_arms(ids)
            banks = {a:arrays[a] for a in arms}
            self.assertEqual(arms,['baseline','selected'] if tied else list(f.ROLES))
            result = f.estimates(banks,real,labels,roles)
            full = {a:fid_terms(x,real) for a,x in banks.items()}
            omitted = [{a:fid_terms(x[labels!=j],real[labels!=j]) for a,x in banks.items()} for j in range(10)]
            for expected,computed in zip([full,*omitted],[result['scores'],*result['deleted_scores']],strict=True):
                for a in arms:
                    f.confirm.verify_numbers(computed[a],{k:expected[a][k] for k in computed[a]})
            for control in ('baseline','anchor'):
                d = [s[roles['selected']]['fid']-s[roles[control]]['fid'] for s in [full,*omitted]]
                se = float(np.sqrt(9)*np.std(d[1:]))
                width = f.masked.t.ppf(.975,9)*se
                f.confirm.verify_numbers(result['contrasts']['selected_minus_'+control],
                    dict(delta=d[0],se=se,delete_group_deltas=d[1:],approximate_t95=[d[0]-width,d[0]+width]))
            if tied:
                self.assertEqual(*result['contrasts'].values())

    def test_final_gate_replays_fid400_before_using_any_final_rows(self):
        with TemporaryDirectory() as tmp, ExitStack() as ctx:
            root=Path(tmp)
            final_dir,validation=root/'final',root/'validation'
            ctx.enter_context(patch.object(f,'OUT',final_dir))
            ctx.enter_context(patch.object(f.panel,'OUT',validation))
            verify=ctx.enter_context(patch.object(f.confirm,'execute'))
            aliases=dict(baseline='baseline',anchor='baseline',uniform='uniform',grouped='grouped',selected='grouped')
            sha=dict(baseline='b',anchor='b',uniform='u',grouped='g',selected='g')
            scores={k:dict(fid=x) for k,x in [('baseline',100.),('uniform',92.),('grouped',97.)]}
            times=dict(baseline=1.,uniform=.98,grouped=.99)
            points={r:[float(i)]*5 for i,r in enumerate(aliases)}
            winners=dict(anchor='anchor',uniform='uniform_small',grouped='grouped_small',selected='grouped_small')
            for file in ('line_selection.json','confirmation_protocol.json','confirm400/execution.json','confirm400/latency.json'):
                f.record(validation/file,dict(file=file))
            f.record(final_dir/'implementation.json',{})
            assignment=dict(roles=aliases,physical=sha,points=points,logical_winners=winners,
                            confirmation_protocol_sha256=f.digest(validation/'confirmation_protocol.json'),
                            line_selection_sha256=f.digest(validation/'line_selection.json'))
            f.record(validation/'confirmation_assignment.json',assignment)
            result=dict(roles=aliases,physical=sha,points=points,selected='grouped_small',scores=scores,median_seconds=times,advance=True)
            f.record(validation/'confirmation.json',result)
            end=dict(status='measured',n=400,advance=True)
            for key,file in [('selection_sha256','line_selection.json'),('confirmation_sha256','confirmation.json'),
                             ('assignment_sha256','confirmation_assignment.json'),('run','confirm400/execution.json'),
                             ('latency_sha256','confirm400/latency.json')]:
                end[key]=f.digest(validation/file)
            f.record(validation/'completion.json',end)
            decision=f.freeze()
            verify.assert_called_once_with('verify')
            self.assertTrue(decision['advance'])
            self.assertEqual(decision['logical_winner'],'grouped_small')
            self.assertEqual(decision['physical_arms'],['baseline','selected'])
            self.assertEqual(decision['validation_fid']['selected'],97.)
            f.record(validation/'confirmation.json',dict(result,advance=False))
            with self.assertRaisesRegex(ValueError,'gate'):
                f.freeze()

    def test_registered_donor_rejects_incompatible_device_asset_or_weight_receipts(self):
        with TemporaryDirectory() as tmp, ExitStack() as ctx:
            root=Path(tmp)
            source,parent=root/'source',root/'parent'
            ctx.enter_context(patch.object(f.masked,'OUT',source))
            ctx.enter_context(patch.object(f.masked,'PARENT',parent))
            ctx.enter_context(patch.object(f.donor.centered,'PARENT',parent))
            roles=dict(baseline=f.masked.BASE,selected='k4_v0')
            physical={f.masked.BASE:'b','k4_v0':'k'}
            f.record(parent/'fid_implementation.json',dict(physical_sha256=physical))
            f.record(parent/'selection.json',dict(winner='k4_v0',gains=[1.,0.]))
            f.record(parent/'confirmation.json',{})
            f.record(parent/'completion.json',{})
            f.record(source/'protocol.json',{})
            f.record(source/'implementation.json',{})
            req=lambda key:f.digest(source/key)
            init=dict(advance=True,roles=roles,packed_sha256=physical,gains=[1.,0.],
                      parent_receipts=dict(selection_sha256=f.digest(parent/'selection.json'),confirmation_sha256=f.digest(parent/'confirmation.json')),
                      parent_completion_sha256=f.digest(parent/'completion.json'),implementation_sha256=req('implementation.json'))
            f.record(source/'selection.json',init)
            evidence=dict(gpu='RTX 5090',embeddings_sha256='emb',references_sha256='real')
            ex=dict(protocol_sha256=req('protocol.json'),selection_sha256=req('selection.json'),implementation_sha256=req('implementation.json'),
                    roles=roles,packed_sha256=physical,matmul_tf32=False,cudnn_tf32=True,**evidence)
            f.record(source/'execution.json',ex)
            proof=dict(ordered_receipts_sha256='receipts',order_sha256='order',feature_sha256={'reference':'r',f.masked.BASE:'b','k4_v0':'k'})
            report=dict(n=5000,run=req('execution.json'),roles=roles,gains=[1.,0.],packed_sha256=physical,selection_sha256=req('selection.json'),**proof)
            f.record(source/'confirmation.json',report)
            f.record(source/'latency.json',{})
            end=dict(status='measured',n=5000,run=req('execution.json'),protocol_sha256=req('protocol.json'),selection_sha256=req('selection.json'),
                     confirmation_sha256=req('confirmation.json'),latency_sha256=req('latency.json'))
            f.record(source/'completion.json',end)
            # Other tests re-read genuine row and NPZ files. This fixture exercises the 5000-row cross-run identity and execution checks.
            x=np.broadcast_to(np.float32(0),(5000,2048))
            banks={'reference':x,f.masked.BASE:x,'k4_v0':x}
            ctx.enter_context(patch.object(f.masked,'timing_order',return_value={}))
            ctx.enter_context(patch.object(f.masked,'validate_timing'))
            ctx.enter_context(patch.object(f.masked,'final_banks',return_value=(banks,proof)))
            spec=dict(masked_final_protocol_sha256=req('protocol.json'),scorer={})
            rows=[{}]*5000
            _,valid=f.donor_data(rows,spec,evidence)
            self.assertEqual(valid['physical'],dict(baseline='b',parent='k'))
            for changed in [dict(evidence,gpu='other-card'),dict(evidence,embeddings_sha256='other-model'),dict(evidence,references_sha256='other-refs')]:
                with self.assertRaisesRegex(ValueError,'provenance mismatch'):
                    f.donor_data(rows,spec,changed)
            with self.assertRaisesRegex(ValueError,'incomplete'):
                f.donor_data(rows,dict(spec,masked_final_protocol_sha256='wrong-ordinary-scorer'),evidence)
            f.record(parent/'fid_implementation.json',dict(physical_sha256={f.masked.BASE:'b','k4_v0':'changed'}))
            with self.assertRaisesRegex(ValueError,'provenance mismatch'):
                f.donor_data(rows,spec,evidence)

    def test_initial_routing_reuses_only_exact_physical_arms_and_seals_fallback(self):
        physical = dict(baseline='baseline-bytes',anchor='a',selected='s')
        donor = {'baseline':'baseline-bytes','parent':'other'}
        self.assertEqual(f.routes(list(f.ROLES),physical,donor),({'baseline':'baseline'},['anchor','selected']))
        with TemporaryDirectory() as tmp, ExitStack() as ctx:
            root = Path(tmp)
            out, old = root/'final',root/'masked'
            ctx.enter_context(patch.object(f,'OUT',out))
            ctx.enter_context(patch.object(f.masked,'OUT',old))
            f.record(out/'selection.json',{})
            f.record(old/'completion.json',{})
            mock = ctx.enter_context(patch.object(f,'donor_data',side_effect=ValueError('different GPU, model or seeds')))
            decision = dict(physical_arms=list(f.ROLES),physical=physical)
            banks,first = f.source_route([],{},decision,{},False)
            self.assertEqual(first['fresh'],list(f.ROLES))
            self.assertFalse(banks)
            mock.side_effect = AssertionError('A later donor must never replace a sealed fresh assignment')
            self.assertEqual(f.source_route([],{},decision,{},True),({},first))

    def test_bound_donor_is_rechecked_and_may_not_change(self):
        physical = dict(baseline='b',anchor='p',selected='s')
        with TemporaryDirectory() as tmp, ExitStack() as ctx:
            root = Path(tmp)
            ctx.enter_context(patch.object(f,'OUT',root/'depth'))
            ctx.enter_context(patch.object(f.masked,'OUT',root/'masked'))
            f.record(f.OUT/'selection.json',{})
            f.record(f.masked.OUT/'completion.json',{})
            proof = dict(physical={'baseline':'b','parent':'p'},completion_sha256='first')
            available = dict(reference='real',baseline='basefeat',parent='parentfeat')
            fetch = ctx.enter_context(patch.object(f,'donor_data',return_value=(available,proof)))
            decision = dict(physical_arms=list(f.ROLES),physical=physical)
            banks,assigned = f.source_route([],{},decision,{},False)
            self.assertEqual(banks,dict(baseline='basefeat',anchor='parentfeat',reference='real'))
            self.assertEqual(assigned['fresh'],['selected'])
            self.assertEqual(f.source_route([],{},decision,{},True),(banks,assigned))
            fetch.return_value = available,dict(proof,completion_sha256='changed')
            with self.assertRaisesRegex(ValueError,'Different experiment'):
                f.source_route([],{},decision,{},True)
            fetch.side_effect = ValueError('PNG checksum')
            with self.assertRaisesRegex(ValueError,'PNG checksum'):
                f.source_route([],{},decision,{},True)

    def test_real_file_receipts_reject_seed_scorer_and_png_changes(self):
        from json import dumps
        with TemporaryDirectory() as tmp, patch.object(f,'OUT',Path(tmp)):
            folder = f.OUT/'ordinary'
            wanted = 'selected'
            example = dict(id='id0',category='pets',seed=78212,filename='fixture',reference_image=str(f.OUT/'ref.jpg'))
            rows = [example]
            render = folder/'images'/wanted/'fixture.png'
            render.parent.mkdir(parents=True)
            Image.new('RGB',(32,32),(10,20,30)).save(render)
            Image.new('RGB',(32,32)).save(example['reference_image'])
            run, scorer = 'ordinary-depth',dict(mode='clean',weights='weights-one')
            receipt = folder/'rows'/'fixture.json'
            f.record(receipt,dict(run=run,id='id0',seed=78212,order=[wanted],images={wanted:f.digest(render)}))
            receipt_sha = f.study.objhash([f.digest(receipt)])
            for src,image in [('reference',Path(example['reference_image'])),(wanted,render)]:
                path = folder/'features'/(src+'.npz')
                path.parent.mkdir(exist_ok=True)
                meta = dict(**scorer,run=run,source=src,ordered_receipts_sha256=receipt_sha,image_hashes=[f.digest(image)])
                np.savez(path,ids=['id0'],features=np.ones((1,2048),dtype=np.float32),provenance=dumps(meta))
            banks,proof = f.fresh_banks(rows,[wanted],scorer,run,None)
            self.assertEqual(set(banks),{'reference',wanted})
            self.assertEqual(proof['ordered_receipts_sha256'],receipt_sha)
            for bad_rows,bad_scorer in [([dict(example,seed=99)],scorer),(rows,dict(scorer,weights='other'))]:
                with self.assertRaises(ValueError):
                    f.fresh_banks(bad_rows,[wanted],bad_scorer,run,None)
            render.write_bytes(b'tampered PNG')
            with self.assertRaises(ValueError):
                f.fresh_banks(rows,[wanted],scorer,run,None)

    def test_closed_gate_makes_no_images_or_timing(self):
        with TemporaryDirectory() as tmp, ExitStack() as ctx:
            out = Path(tmp)
            ctx.enter_context(patch.object(f,'OUT',out))
            f.record(out/'protocol.json',{})
            ctx.enter_context(patch.object(f,'register',return_value=([],{})))
            ctx.enter_context(patch.object(f,'bind'))
            ctx.enter_context(patch.object(f,'freeze',return_value=dict(advance=False)))
            measure = ctx.enter_context(patch.object(f,'measure'))
            f.run('run')
            f.run('verify')
            self.assertEqual(f.read(out/'completion.json')['n'],0)
            self.assertEqual(f.read(out/'completion.json')['status'],'not_advanced')
            measure.assert_not_called()
            self.assertFalse((out/'ordinary').exists())
            self.assertFalse((out/'latency.json').exists())
            f.record(out/'source_route.json',{})
            with self.assertRaisesRegex(ValueError,'conflict'):
                f.run('verify')

    def test_reused_baseline_and_anchor_are_retimed_with_fresh_selected(self):
        with TemporaryDirectory() as tmp, ExitStack() as ctx:
            out=Path(tmp)
            ctx.enter_context(patch.object(f,'OUT',out))
            for name in ('protocol','selection','implementation','source_route'):
                f.record(out/(name+'.json'),{})
            ctx.enter_context(patch.object(f.masked,'complete_references',return_value='ref'))
            ctx.enter_context(patch.object(f.torch.cuda,'get_device_capability',return_value=(12,0)))
            ctx.enter_context(patch.object(f.torch.cuda,'get_device_name',return_value='RTX 5090'))
            ctx.enter_context(patch.object(f.study,'exclusive'))
            ctx.enter_context(patch.object(f.study,'encode_manifest'))
            ctx.enter_context(patch.object(f.masked,'embedding_hash',return_value='e'))
            rows=[dict(reference_image=str(out/'protocol.json')) for _ in range(40)]
            labels=np.tile(np.arange(10),4)
            ctx.enter_context(patch.object(f.study,'groups',return_value=labels))
            identities=dict(baseline='b',anchor='a',selected='s')
            roles,arms=f.physical_arms(identities)
            points={a:[0]*5 for a in arms}
            decision=dict(physical=identities,roles=roles,physical_arms=arms,points=points,logical_winner='grouped_large')
            class Deployment:
                stable=False
                physical=identities
            constructor=ctx.enter_context(patch.object(f.weights,'DepthDeployment',return_value=Deployment()))
            rng=np.random.default_rng(11)
            bank={a:rng.normal(size=(40,6)) for a in ('reference',*arms)}
            route=dict(reused=dict(baseline='baseline',anchor='parent'),fresh=['selected'],
                       donor=dict(feature_sha256={'baseline':'base','parent':'parent','reference':'donor-ref'}))
            ctx.enter_context(patch.object(f,'source_route',return_value=({k:bank[k] for k in ('baseline','anchor','reference')},route)))
            fresh=ctx.enter_context(patch.object(f,'fresh_banks',return_value=({k:bank[k] for k in ('selected','reference')},
                     dict(feature_sha256=dict(selected='selected',reference='new-ref')))))
            def mock_clock(folder,deployment,rows,arms,run):
                f.record(folder/'latency.json',dict(run=run))
                return {a:1.+.01*i for i,a in enumerate(arms)}
            timing=ctx.enter_context(patch.object(f.ordinary,'benchmark',side_effect=mock_clock))
            spec=dict(archive_sha256='ref',scorer={},final_manifest_sha256='manifest')
            f.measure(rows,spec,decision,False)
            f.measure(rows,spec,decision,True)
            self.assertEqual(constructor.call_count,1)
            self.assertEqual([a.args[1] for a in fresh.call_args_list],[['selected']]*2)
            self.assertEqual([a.args[3] for a in timing.call_args_list],[arms,arms])
            self.assertIsNone(timing.call_args.args[1])
            result=f.read(out/'confirmation.json')
            self.assertEqual(result['feature_sha256'],{'baseline':'base','anchor':'parent','selected':'selected','reference':'new-ref'})
            self.assertIn('selected_minus_anchor',result['contrasts'])
            (out/'latency.json').unlink()
            with self.assertRaisesRegex(ValueError,'Missing ordinary final evidence'):
                f.measure(rows,spec,decision,True)


if __name__=='__main__':
    unittest.main()
