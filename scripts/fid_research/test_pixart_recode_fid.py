"""Exercise FID-based decisions, alias handling, encoder observations and frozen row verification on CPU."""
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.stats import t
import torch

import pixart_recode_fid as study


def layer_names():
    types=('attn1.to_q','attn1.to_k','attn1.to_v','attn1.to_out.0','attn2.to_q','attn2.to_out.0','ff.net.0.proj','ff.net.2')
    return [f'transformer_blocks.{i}.{kind}' for i in range(28) for kind in types]


class StoredScaleFID(unittest.TestCase):
    def test_two_fids_and_physical_aliases(self):
        wheel,q,all_=study.ORDER
        self.assertEqual(study.select({wheel:2.,q:0.,all_:1.},{wheel:1.,q:4.,all_:2.})['winner'],wheel)
        self.assertEqual(study.select({wheel:3.,q:2.,all_:2.},{wheel:4.,q:2.,all_:2.})['winner'],q)
        self.assertEqual(study.select({wheel:3.,q:4.,all_:2.},{wheel:4.,q:4.,all_:2.})['winner'],all_)
        with self.assertRaises(ValueError):
            study.select({wheel:0.,q:np.nan,all_:1.},dict.fromkeys(study.ORDER,1.))
        for x in [wheel,all_]:
            self.assertEqual(study.confirm_arms(x),[wheel,all_,'plain_all'])
        self.assertEqual(study.confirm_arms(q),[wheel,q,all_,'plain_all','plain_q'])

    def test_sitewise_route_and_all_fp4_calls(self):
        for arm,n,mode in [('wheel',0,'wheel'),('plain_q',28,'plain'),('recode_all',224,'recode')]:
            expected=study.expected_calls(arm,layer_names())
            counts={k:Counter(v) for k,v in expected.items()}
            r=study.trace_receipt(counts,20,expected)
            self.assertEqual(r['counts']['fp4'],5600)
            self.assertEqual(r['counts']['wheel'],20*(280-n))
            if arm!='wheel':
                self.assertEqual(r['counts'][mode],20*n)
                moved=next(iter(counts[mode]))
                counts[mode]['transformer_blocks.0.attn2.to_k']=counts[mode].pop(moved)
                with self.assertRaises(ValueError):
                    study.trace_receipt(counts,20,expected)

    def test_patch_live_dispatch_without_changing_timing_path(self):
        from blackwell_quant.research import stored_scale
        from nunchaku.models import linear
        dep=study.Deployment.__new__(study.Deployment)
        dep.pipe=SimpleNamespace(transformer=torch.nn.Identity())
        q, text='transformer_blocks.0.attn2.to_q','transformer_blocks.0.attn2.to_k'
        core, down, wq, wt=object(),object(),object(),object()
        dep.modules={id(core):q}
        dep.downs={id(down):text}
        dep.weights={id(wq):q,id(wt):text}
        real_counts={'wheel':{text:20},'recode':{q:20},'fp4':{q:20,text:20},'plain':{}}
        dep.expected={study.Q:real_counts}
        ref=object()
        def invoke(arm,row):
            for i in range(20):
                dep.pipe.transformer(torch.tensor([i]))
                stored_scale.quantize(None,core,recode=True)
                linear.svdq_quantize_w4a4_act_fuse_lora_cuda(None,lora_down=down,fp4=True)
                for weight in (wq,wt):
                    linear.svdq_gemm_w4a4_cuda(wgt=weight,fp4=True)
            return ref
        dep.image=invoke
        with ExitStack() as stack:
            funcs=[]
            for mod,name in ((stored_scale,'quantize'),(linear,'svdq_gemm_w4a4_cuda'),(linear,'svdq_quantize_w4a4_act_fuse_lora_cuda')):
                fn=stack.enter_context(patch.object(mod,name,return_value=None))
                funcs.append((mod,name,fn))
            im,observed=dep.observed_image(study.Q,{})
            self.assertIs(im,ref)
            self.assertEqual(observed['site_counts_sha256'],study.kv.objhash(real_counts))
            self.assertEqual(observed['counts'],dict(wheel=20,plain=0,recode=20,fp4=40))
            for mod,name,fn in funcs:
                self.assertIs(getattr(mod,name),fn)
            self.assertFalse(dep.pipe.transformer._forward_pre_hooks)

    def test_paired_deletions_against_scalar_closed_form(self):
        labels=np.tile(np.arange(10),4)
        rng=np.random.default_rng(100124)
        banks={a:rng.normal(size=(40,1)) for a in ['reference',*study.confirm_arms(study.Q)]}
        def scalar(a,idx):
            x,y=banks[a][idx,0],banks['reference'][idx,0]
            return (np.mean(x)-np.mean(y))**2+(np.std(x,ddof=1)-np.std(y,ddof=1))**2
        for winner in study.ORDER:
            arms=study.confirm_arms(winner)
            out=study.estimates({a:banks[a] for a in ['reference',*arms]},labels,winner)
            for name,stat in out['contrasts'].items():
                a,b=stat['candidate'],stat['control']
                d=scalar(a,slice(None))-scalar(b,slice(None))
                drops=np.array([scalar(a,labels!=g)-scalar(b,labels!=g) for g in range(10)])
                se=np.sqrt(.9*np.sum((drops-drops.mean())**2))
                self.assertAlmostEqual(stat['estimate'],d)
                np.testing.assert_allclose(stat['leave_group_out'],drops,atol=1e-10)
                np.testing.assert_allclose(stat['approximate_t95'],d+np.asarray([-1,1])*t.ppf(.975,9)*se,atol=1e-10)
            self.assertEqual(out['contrasts']['selected_minus_local']['candidate'],winner)
            if winner==study.ALL:
                self.assertEqual(out['contrasts']['selected_minus_local']['approximate_t95'],[0.,0.])

    def test_both_processes_required_before_sealing_winner(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'protocol.json').write_text('{}')
            A={a:{'fid':x} for a,x in zip(study.ORDER,[3.,.5,2.5],strict=True)}
            B={a:{'fid':x} for a,x in zip(study.ORDER,[3.,7.,1.5],strict=True)}
            records={}
            for i,(stage,scores) in enumerate(zip(('search-a','search-b'),(A,B),strict=True)):
                d=dict(scores=scores,process=dict(boot='boot',pid=i+1,start_ticks='1'),attempt=str(i),
                       order_sha256=str(i),feature_sha256={'reference':str(i)})
                records[stage]=d
                (root/stage).mkdir()
                (root/stage/'completion.json').write_text(json.dumps(d))
            def stage_data(stage,ctx):
                return records[stage],{'reference':np.zeros((3,2),dtype=np.float32)}
            ctx=(None,None,'implementation-signature')
            with patch.object(study,'OUT',root),patch.object(study,'run_session',side_effect=stage_data):
                original=records['search-b']['process']
                records['search-b']['process']=records['search-a']['process']
                with self.assertRaisesRegex(ValueError,'distinct processes'):
                    study.freeze_choice(ctx,True)
                self.assertFalse((root/'selection.json').exists())
                records['search-b']['process']=original
                result=study.freeze_choice(ctx,True)
                self.assertEqual(result['winner'],study.ALL)
                self.assertEqual(result['mean_fids'][study.ALL],2.)
                self.assertEqual(result,study.freeze_choice(ctx,False))

    def test_frozen_row_scorer_checks_image_bytes_and_actual_calls(self):
        arms=list(study.ORDER)
        layers=layer_names()
        rng=np.random.default_rng(81)
        class Fixture:
            def activate(self,arm):
                self.mode=arm
            def observed_image(self,arm,row):
                if arm!=self.mode:
                    raise ValueError('Wrong fixture arm')
                counts=study.expected_calls(arm,layers)
                return Image.new('RGB',(1024,1024),(0,row['seed'],arms.index(arm))),study.trace_receipt(counts,20,counts)
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)/'search-a'
            rows=[dict(id='row'+str(i),filename=str(i),category='test',seed=i,reference_image=str(Path(tmp)/f'{i}.jpg')) for i in range(4)]
            for row in rows:
                Image.new('RGB',(8,8),(row['seed'],0,0)).save(row['reference_image'])
            study.write_rows(folder,rows,arms,'run',Fixture())
            group=study.kv.objhash([study.sha(folder/'rows'/(r['filename']+'.json')) for r in rows])
            (folder/'features').mkdir()
            for k in ['reference',*arms]:
                paths=[Path(r['reference_image']) if k=='reference' else folder/'images'/k/(r['filename']+'.png') for r in rows]
                meta=dict(run='run',source=k,ordered_receipts_sha256=group,image_hashes=[study.sha(p) for p in paths])
                np.savez(folder/'features'/(k+'.npz'),ids=[r['id'] for r in rows],features=rng.normal(size=(4,2048)).astype('float32'),
                         provenance=json.dumps(meta,sort_keys=True))
            args=(folder,rows,arms,'run',dict(layer_names=layers,scorer={}),False)
            _,report=study.score(*args)
            self.assertEqual(report['new_generated_images'],12)
            path=folder/'rows/0.json'
            data=study.read(path)
            data['observed'][study.Q]['counts']['plain']+=1
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'per-site quality'):
                study.score(*args)
            data['observed'][study.Q]['counts']['plain']-=1
            path.write_text(json.dumps(data))
            (folder/'images'/study.Q/'0.png').write_bytes(b'changed bytes')
            with self.assertRaises(ValueError):
                study.score(*args)


if __name__=='__main__':
    unittest.main()
