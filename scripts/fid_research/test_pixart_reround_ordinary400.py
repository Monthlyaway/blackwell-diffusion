"""CPU verification of the ordinary PixArt physical policy, independent gate and provenance."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import pixart_reround_ordinary400 as f


class OrdinaryReroundTests(unittest.TestCase):
    def test_all_twenty_calls_and_restoration_on_success_and_fault(self):
        ctrl=f.LastFF.__new__(f.LastFF)
        ctrl.pipe=object(); ctrl.ff=torch.nn.Identity()
        ctrl.q=torch.tensor([0],dtype=torch.int8); ctrl.s=torch.tensor([1],dtype=torch.int8)
        ctrl.original=(ctrl.q.clone(),ctrl.s.clone())
        ctrl.banks={k:(torch.tensor([q],dtype=torch.int8),torch.tensor([s],dtype=torch.int8)) for k,(q,s) in
                    [('baseline',(0,1)),('fixed',(0,2)),('joint',(4,2))]}
        ctrl.baseline_checked=False; ctrl.current=None
        for n,fault in [(20,False),(20,True),(19,False),(21,False)]:
            for arm in f.ARMS:
                ctrl.baseline_checked=False
                key=f.MAP[arm]
                expected=tuple(int(t.item()) for t in ctrl.banks[key])
                seen=[]
                def observe(layer,args,out):
                    seen.append((ctrl.q.item(),ctrl.s.item()))
                    if fault and len(seen)==20:
                        raise RuntimeError('injected final FF failure')
                def generate(pipe,model,row,size,steps):
                    self.assertEqual((pipe,model,row,size,steps),(ctrl.pipe,'pixart',{'seed':11},1024,20))
                    for _ in range(n):
                        ctrl.ff(torch.tensor(1.))
                    return 'image'
                ctrl.activate(arm)
                with self.subTest(n=n,arm=arm,fault=fault),patch.object(f,'generate_one',side_effect=generate),ctrl.ff.register_forward_hook(observe):
                    if n==20 and not fault:
                        self.assertEqual(ctrl.image(arm,{'seed':11}),'image')
                    else:
                        with self.assertRaises((ValueError,RuntimeError)):
                            ctrl.image(arm,{'seed':11})
                self.assertEqual(seen[:19],[(0,1)]*19)
                if n>=20:
                    self.assertEqual(seen[19],expected)
                ctrl.assert_original()
                self.assertFalse(ctrl.ff._forward_pre_hooks)
        ctrl.activate('baseline')
        with self.assertRaises(ValueError):
            ctrl.image('joint_1pct',{})

    def test_fit_and_development_gates_are_role_specific(self):
        fit={k:{'fid':v} for k,v in [('baseline',10.),('fixed',9.),('joint',8.)]}
        dev={k:{'fid':v} for k,v in [('baseline',20.),('fixed',18.),('joint',17.)]}
        self.assertTrue(f.gate('joint',fit,dev))
        self.assertFalse(f.gate('fixed',dict(fit,fixed={'fid':7.}),dev))
        self.assertFalse(f.gate('joint',fit,dict(dev,joint={'fid':18.})))
        self.assertFalse(f.gate('joint',fit,dict(dev,baseline={'fid':16.})))
        with self.assertRaises(ValueError):
            f.gate('fixed',fit,dev)

    def test_final_gate_uses_fresh_ordinary_fid_and_inclusive_latency_cap(self):
        scores={a:{'fid':v} for a,v in zip(f.ARMS,[100.,99.,98.],strict=True)}
        times=dict(zip(f.ARMS,[.8,.82,.84],strict=True))
        self.assertTrue(f.final_gate(scores,times))
        self.assertFalse(f.final_gate(scores,dict(times,joint_1pct=.8400001)))
        self.assertFalse(f.final_gate(dict(scores,joint_1pct={'fid':99.}),times))
        self.assertFalse(f.final_gate(dict(scores,baseline={'fid':98.}),times))
        with self.assertRaises(ValueError):
            f.final_gate(scores,dict(times,baseline=0.))
        with self.assertRaises(ValueError):
            f.final_gate(dict(scores,joint_1pct={'fid':float('nan')}),times)

    def test_disjoint_checks_filename_prompt_and_ids(self):
        one=[dict(filename='abc',id='id0',prompt='Green Light')]
        two=[dict(filename='xyz',id='id1',prompt='Green house')]
        f.disjoint([one,two])
        for k,val in [('filename','abc'),('id','id0'),('prompt','green light')]:
            with self.subTest(field=k),self.assertRaises(ValueError):
                f.disjoint([one,[dict(two[0],**{k:val})]])

    def test_closed_gate_writes_only_zero_sample_decision(self):
        with TemporaryDirectory() as tmp,ExitStack() as ctx:
            out=Path(tmp)
            ctx.enter_context(patch.object(f,'OUT',out))
            f.record(out/'implementation.json',{})
            ctx.enter_context(patch.object(f,'prepare',return_value=([],None,{},{})))
            ctx.enter_context(patch.object(f,'parent_decision',return_value=dict(eligible=False)))
            measure=ctx.enter_context(patch.object(f,'measure'))
            f.run('run'); f.run('verify')
            measure.assert_not_called()
            end=f.read(out/'completion.json')
            self.assertEqual((end['status'],end['n'],end['advance']),('not_advanced',0,False))
            self.assertEqual(sorted(p.name for p in out.iterdir()),['completion.json','implementation.json','selection.json'])

    def test_recompute_measured_parent_and_reject_corrupt_receipt(self):
        # Two tiny-dimensional matrices exercise the exact fit/line math; the separate source code validates actual 2048-D banks.
        with TemporaryDirectory() as tmp, ExitStack() as ctx:
            root=Path(tmp); old=root/'parent'; fitdir=root/'scale'; prefixes=root/'prefixes'; bankdir=root/'bank'
            ctx.enter_context(patch.object(f.fit,'OUT',old))
            ctx.enter_context(patch.object(f.fit.prior,'OUT',fitdir))
            ctx.enter_context(patch.object(f.fit.prior,'PREFIXES',prefixes))
            ctx.enter_context(patch.object(f,'ANCHOR',root/'anchor.json'))
            ctx.enter_context(patch.object(f,'BANK',bankdir))
            ctx.enter_context(patch.object(f,'OUT',root/'confirm'))
            f.record(f.OUT/'implementation.json',{})
            first=[dict(id='train'+str(j),category='one',reference_image='a') for j in range(100)]
            second=[dict(id='dev'+str(j),category=str(j//16),reference_image='b') for j in range(160)]
            allrows=first+second
            f.record(f.ANCHOR,allrows)
            f.record(fitdir/'fit_manifest.json',first); f.record(prefixes/'rerank_manifest.json',second)
            data=bankdir/'anchor/real.npz'; data.parent.mkdir(parents=True); data.write_bytes(b'fixture')
            f.record(prefixes/'design.json',{'design':dict(anchor_manifest_sha256=f.digest(f.ANCHOR),original_real_bank_sha256=f.digest(data))})
            rng=np.random.default_rng(81); real=rng.normal(size=(260,4)).astype(np.float32)
            ctx.enter_context(patch.object(f,'read_bank',return_value=real))
            panels=dict(fit100=first,development160=second)
            matrices=dict(fit100=real[:100],development160=real[100:])
            by_id={r['id']:tuple(real[i]) for i,r in enumerate(allrows)}
            def source(rows,h,fit):
                return {r['id']:{'row':r['id']} for r in rows}
            source_all={k:source(rows,{},True) for k,rows in panels.items()}
            ctx.enter_context(patch.object(f.fit,'sources',side_effect=source))
            def row_features(name,row,src,spec,run,engine):
                assert engine is None
                x=np.asarray(by_id[row['id']])
                return dict(baseline=x+2.,fixed=x+1.,joint=x+.1),'receipt'+row['id']
            ctx.enter_context(patch.object(f.fit,'row_features',side_effect=row_features))
            spec=dict(archive_stage_sha256={k:f.objhash(v) for k,v in source_all.items()},ordered_rows={k:f.objhash(v) for k,v in panels.items()},
                      ordered_real_features={k:f.fit.sha(torch.from_numpy(x)) for k,x in matrices.items()},physical={'qweight':'fixture'})
            f.record(old/'protocol.json',spec); f.record(old/'prefixes.json',source_all)
            for name,rows in panels.items():
                ref=matrices[name]
                fit_hash=None if name=='fit100' else f.digest(old/'fit.json')
                f.record(old/name/'execution.json',dict(stage=name,protocol_sha256=f.digest(old/'protocol.json'),source_sha256=spec['archive_stage_sha256'][name],
                        prefixes_sha256=f.digest(old/'prefixes.json'),n=len(rows),selection_sha256=fit_hash,physical=spec['physical'],
                        gpu='RTX 5090',matmul_tf32=False,cudnn_tf32=True,stable_down=False))
                run=f.digest(old/name/'execution.json')
                b={a:[] for a in f.fit.ORDER}; receipts=[]
                for row in rows:
                    new,receipt=row_features(name,row,None,None,run,None); receipts.append(receipt)
                    for a in b:
                        b[a].append(new[a])
                banks={a:np.stack(v) for a,v in b.items()}
                summary=dict(stage=name,n=len(rows),run=run,ordered_rows_sha256=f.objhash(rows),real_features_sha256=spec['ordered_real_features'][name],
                             row_receipts_sha256=f.objhash(receipts),feature_bank_sha256={a:f.fit.sha(torch.from_numpy(v)) for a,v in banks.items()})
                if name=='fit100':
                    scores={a:f.fit.fid_terms(v,ref) for a,v in banks.items()}
                    f.record(old/'fit.json',dict(**summary,scores=scores,selected=f.fit.choose(scores),selection_metric='matched_FID100'))
                else:
                    f.record(old/'development160.json',dict(**summary,selected='joint',fit_sha256=fit_hash,group_count=8,
                             **f.fit.development(banks,ref,f.fit.balanced_groups(rows,8),'joint')))
            f.record(old/'completion.json',dict(status='measured_development',n_fit=100,n_development=160,selected='joint',
                     fit_sha256=f.digest(old/'fit.json'),development_sha256=f.digest(old/'development160.json'),protocol_sha256=f.digest(old/'protocol.json')))
            self.assertTrue(f.parent_decision()['eligible'])
            out=f.read(old/'fit.json'); out['scores']['joint']['fid']+=.25; f.record(old/'fit.json',out)
            with self.assertRaises(ValueError):
                f.parent_decision()


if __name__=='__main__':
    unittest.main()
