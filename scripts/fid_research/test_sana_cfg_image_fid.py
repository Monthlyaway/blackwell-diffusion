"""CPU checks of the real SANA solver loop, fresh cohort, image-FID selection and paired interaction."""
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from diffusers import DPMSolverMultistepScheduler, SanaPipeline

import sana_cfg_image_fid as q


class Denoiser(torch.nn.Module):
    dtype=torch.bfloat16
    config=SimpleNamespace(in_channels=32,out_channels=32,timestep_scale=1.)
    def __init__(self):
        super().__init__()
        self.fields=[]

    def forward(self,latent,encoder_hidden_states,**kwargs):
        value=latent*.25+encoder_hidden_states.reshape(2,1,1,1)
        self.fields.append(value)
        return (value,)


class SmallPipe:
    """Exercise the installed unmodified pipeline __call__ and production scheduler on small CPU tensors."""
    __call__=SanaPipeline.__call__
    guidance_scale=SanaPipeline.guidance_scale
    do_classifier_free_guidance=SanaPipeline.do_classifier_free_guidance
    attention_kwargs=SanaPipeline.attention_kwargs
    interrupt=SanaPipeline.interrupt
    _execution_device=torch.device('cpu')
    def __init__(self):
        self.transformer=Denoiser()
        config=json.loads((q.model_path('sana')/'scheduler/scheduler_config.json').read_text())
        self.scheduler=DPMSolverMultistepScheduler.from_config(config)
        self.pred=[]
        step=self.scheduler.step
        def observe(pred,t,sample,**kwargs):
            self.pred.append(pred)
            return step(pred,t,sample,**kwargs)
        self.scheduler.step=observe

    def check_inputs(self,*args):
        pass

    def encode_prompt(self,*args,**kwargs):
        return tuple(kwargs[k] for k in ('prompt_embeds','prompt_attention_mask','negative_prompt_embeds','negative_prompt_attention_mask'))

    def prepare_latents(self,b,c,h,w,dtype,device,generator,latents):
        return torch.linspace(-1,1,c*4).reshape(b,c,2,2)

    def prepare_extra_step_kwargs(self,*args):
        return {}

    @contextmanager
    def progress_bar(self,total):
        yield SimpleNamespace(update=lambda:None)

    def maybe_free_model_hooks(self):
        pass


def run_solver(scale):
    pipe=SmallPipe()
    ops=[]
    class Dispatch(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            ops.append(str(func))
            return func(*args,**(kwargs or {}))
    texts=torch.tensor([[[.1875]]])
    mask=torch.ones(1,1,dtype=torch.long)
    with Dispatch():
        output=pipe(prompt_embeds=texts,negative_prompt_embeds=-texts,prompt_attention_mask=mask,negative_prompt_attention_mask=mask,
                    guidance_scale=scale,height=16,width=16,num_inference_steps=20,use_resolution_binning=False,output_type='latent',
                    return_dict=False)[0]
    return output,pipe,ops


class ImageCFG(unittest.TestCase):
    def test_real_twenty_step_solver_constant_equivalence_and_no_extra_tensor_operations(self):
        base,stock,ops=run_solver(4.5)
        control=q.GuidedScale([4.5]*20)
        same,observed,wrapped=run_solver(control)
        self.assertEqual(control.index,20)
        self.assertTrue(torch.equal(base,same))
        self.assertEqual(ops,wrapped)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(stock.pred,observed.pred,strict=True)))
        values=np.linspace(4.62,2.31,20).tolist()
        scale=q.GuidedScale(values)
        out,probe,varying=run_solver(scale)
        self.assertEqual(scale.index,20)
        self.assertEqual(ops,varying)
        self.assertFalse(torch.equal(base,out))
        for i,(raw,used) in enumerate(zip(probe.transformer.fields,probe.pred,strict=True)):
            u,c=raw.float().chunk(2)
            self.assertTrue(torch.equal(used,u+values[i]*(c-u)))
        with self.assertRaisesRegex(ValueError,'Extra CFG'):
            _=scale*torch.zeros(1,32,2,2)

    def test_mean_not_pooled_fids_and_both_ties(self):
        labels=np.arange(40)%10
        real=np.random.default_rng(73).normal(size=(40,3))
        direction=np.array([1.,0.,0.])
        phases={p:{'reference':real,'stock':real+.1*direction,'mse_step':real+(0. if i==0 else 2.)*direction,
                   'fd_step':real+1.1*direction} for i,p in enumerate(q.PASSES)}
        stats=q.search_stats(phases,labels)
        self.assertEqual((stats['winner'],stats['nonstock']),('stock','fd_step'))
        self.assertAlmostEqual(stats['fids']['mean']['mse_step'],2.)
        self.assertAlmostEqual(stats['contrasts']['mean']['fd_step_minus_mse_step']['value'],1.21-2.)
        for p in q.PASSES:
            phases[p].update({a:phases[p]['stock'] for a in q.CANDIDATES})
        tied=q.search_stats(phases,labels)
        self.assertEqual((tied['winner'],tied['nonstock']),('stock','mse_step'))
        self.assertEqual(set(q.roles_for('confirm',tied['nonstock'])),set(q.CONFIRM))
        self.assertEqual(q.roles_for('confirm',tied['nonstock'])['bf16_selected'],('bf16','mse_step'))

    def test_four_arm_interaction_always_recomputes_all_banks_per_delete(self):
        rng=np.random.default_rng(61)
        group=np.arange(40)%10
        r=rng.normal(size=(40,3))
        b={'reference':r}
        for i,a in enumerate(q.CONFIRM):
            b[a]=r+(i+1)*.1+(.01*i+.02)*group[:,None]
        stats=q.confirm_stats(b,group)
        vals=stats['contrasts']['quantization_interaction']
        def calc(mask):
            x={a:q.study.fid_terms(b[a][mask],r[mask])['fid'] for a in q.CONFIRM}
            return (x['native_selected']-x['native_stock'])-(x['bf16_selected']-x['bf16_stock'])
        drops=[calc(group!=i) for i in range(10)]
        ci=q.donor.confidence(calc(slice(None)),drops)
        self.assertTrue(np.allclose(vals['deleted'],drops))
        self.assertTrue(np.allclose(vals['t95'],ci['t95']))
        self.assertEqual(set(stats['fid_sensitivity']),set(q.CONFIRM))
        self.assertEqual(stats['primary'],'quantization_interaction')
        b['native_selected']=b['native_stock'].copy()
        b['bf16_selected']=b['bf16_stock'].copy()
        self.assertEqual(q.confirm_stats(b,group)['contrasts']['quantization_interaction']['t95'],[0.,0.])

    def test_new_panel_excludes_ids_normalized_text_and_duplicate_archive_bytes(self):
        meta={}
        excluded=[]
        archive=BytesIO()
        with ZipFile(archive,'w') as z:
            for i in range(10):
                cat=f'cat{i}'
                for j in range(8):
                    name=f'{i}-{j}'
                    prompt=f'prompt category {i} number {j}'
                    if j==2:
                        prompt=f'PROMPT   Category {i}: Number 0!'
                    meta[name]=dict(category=cat,prompt=prompt)
                    z.writestr(f'{cat}/{name}.jpg',f'{i}-{0 if j==3 else j}'.encode())
                excluded.append(dict(id=f'mjhq:{i}-0',filename=f'{i}-0',prompt=meta[f'{i}-0']['prompt']))
        with ZipFile(archive) as z:
            rows=q.panels.reserve(meta,z,excluded,[f'{i}-1' for i in range(10)],4)
        self.assertEqual(Counter(r['category'] for r in rows),{f'cat{i}':4 for i in range(10)})
        self.assertTrue(all(int(r['filename'].split('-')[-1])>=4 for r in rows))
        self.assertEqual(len(set(r['seed'] for r in rows)),40)

    def test_quality_and_resumed_rows_require_one_matching_two_branch_session(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            schedules={'mse_step':[3.]*20,'fd_step':[4.]*20}
            roles=q.roles_for('search-a')
            model=torch.nn.Identity()
            small=SimpleNamespace(transformer=model)
            active=q.Deployment({'schedules':schedules},roles,pipes={'native':small})
            row=dict(id='one',filename='img',seed=12)
            def generate(unused,model_name,r,size,n):
                for _ in range(n):
                    model(torch.zeros(2,32,32,32,dtype=torch.bfloat16))
                active.scale=SimpleNamespace(index=20)
                return Image.new('RGB',(1024,1024),(int(active.values[0]),1,2))
            with patch.object(q.study,'generate_one',side_effect=generate),q.quality(active,folder,'run') as tracer:
                for a in roles:
                    tracer.activate(a)
                    p=folder/'images'/a/'img.png'
                    p.parent.mkdir(parents=True)
                    tracer.image(a,row).save(p)
            self.assertFalse(model._forward_pre_hooks)
            audit=q.audit_calls(folder,[row],roles,'run',schedules)
            self.assertEqual((audit['n'],audit['sessions']),(2,1))
            current=next((folder/'sessions').iterdir())
            other=current.with_name('another')
            other.mkdir()
            (other/'session.json').write_bytes((current/'session.json').read_bytes())
            (current/'mse_step').rename(other/'mse_step')
            with self.assertRaisesRegex(ValueError,'matching live session'):
                q.audit_calls(folder,[row],roles,'run',schedules)

    def test_select_rejects_reused_process_and_preserves_independent_two_decisions(self):
        real=np.random.default_rng(11).normal(size=(40,3))
        rows=[dict(id=str(i),category='a') for i in range(40)]
        phases={}
        olds={}
        with TemporaryDirectory() as tmp,patch.object(q,'OUT',Path(tmp)):
            q.freeze(q.OUT/'protocol.json',dict(fixture=True))
            spec=dict(schedules={a:[i+2.5]*20 for i,a in enumerate(q.CANDIDATES)},search=dict(groups_sha256='groups'))
            for i,p in enumerate(q.PASSES):
                stock=real+.15
                fresh={'reference':real.copy(),q.MSE:real+.3,q.FD:real+.25}
                values={a:{'fid':q.study.fid_terms(b,real)['fid']} for a,b in fresh.items() if a!='reference'}
                report=dict(run=p,ordinary=dict(scores=values,feature_sha256='sources'),calls={'processes':[['b',2+i]]},embeddings='e')
                phases[p]=(fresh,report)
                olds[p]=({'stock':stock,'reference':real},dict(run=p,processes=[['a',i]],fid=q.study.fid_terms(stock,real)['fid'],embeddings='e'))
                q.freeze(q.OUT/p/'completion.json',report)
            with patch.object(q,'stock_bank',side_effect=lambda p,*args:olds[p]),\
                 patch.object(q,'measure',side_effect=lambda p,*a,**kw:phases[p]):
                phases[q.PASSES[1]][1]['calls']['processes']=[['b',2]]
                with self.assertRaisesRegex(ValueError,'same process'):
                    q.choose(rows,spec,verify=False)
                phases[q.PASSES[1]][1]['calls']['processes']=[['b',3]]
                value=q.choose(rows,spec,verify=False)
                self.assertEqual((value['winner'],value['nonstock']),(q.STOCK,q.FD))
                self.assertEqual(value['nonstock_schedule'],spec['schedules'][q.FD])
                self.assertEqual(value,q.choose(rows,spec,verify=True))
                (q.OUT/'selection.json').write_text(json.dumps(value|{'nonstock':q.MSE}))
                with self.assertRaisesRegex(ValueError,'disagree'):
                    q.choose(rows,spec,verify=True)

    def test_donor_reads_only_authenticated_stock_and_real_files(self):
        # The other two donor arm directories deliberately do not exist.
        with TemporaryDirectory() as tmp,patch.object(q.donor,'OUT',Path(tmp)):
            root=q.donor.OUT
            phase=q.PASSES[0]
            folder=root/phase
            rows=[dict(id=str(i),filename=str(i),category='a',seed=i) for i in range(400)]
            order=q.donor.orders(rows,list(q.donor.ARMS),'masked-kv/'+phase)
            oh=q.objhash(order)
            fingerprint={'stock':'unchanged-head'}
            physical={a:a for a in q.donor.ARMS}
            old=dict(physical=physical,weights=fingerprint,search_orders={phase:oh})
            q.freeze(root/'protocol.json',old)
            real_images=['sha-'+r['id'] for r in rows]
            search={'references_sha256':q.objhash(real_images)}
            q.freeze(folder/'execution.json',dict(protocol_sha256=q.digest(root/'protocol.json'),stage=phase,arms=list(q.donor.ARMS),
                    physical=physical,cohort=search,order_sha256=oh,scorer={},selection=None,embeddings_sha256='emb'))
            run=q.digest(folder/'execution.json')
            sess=folder/'sessions/s1'
            q.freeze(sess/'session.json',dict(run=run,process=['boot',9],resident=fingerprint))
            png=folder/'images/stock/0.png'
            png.parent.mkdir(parents=True)
            # Separate raw image validation is covered by audit_calls. Use one constant decoded synthetic image here.
            im=Image.new('RGB',(1024,1024),(1,2,3))
            im.save(png)
            rgb=sha256(im.tobytes()).hexdigest()
            png_sha=q.digest(png)
            receipts=[]
            for r in rows:
                name=r['filename']
                path=folder/'images/stock'/(name+'.png')
                if path!=png:
                    path.hardlink_to(png)
                q.freeze(sess/'stock'/(name+'.json'),dict(run=run,id=r['id'],seed=r['seed'],arm='stock',heads=['stock']*20,rgb_sha256=rgb))
                record=folder/'rows'/(name+'.json')
                q.freeze(record,dict(run=run,id=r['id'],seed=r['seed'],order=order[r['id']],images={'stock':png_sha}))
                receipts.append(q.digest(record))
            sha=q.objhash(receipts)
            hashes={}
            for a,images in [('stock',[png_sha]*400),('reference',real_images)]:
                path=folder/'features'/(a+'.npz')
                path.parent.mkdir(exist_ok=True)
                np.savez_compressed(path,ids=[r['id'] for r in rows],features=np.zeros((400,2048),np.float32),provenance=json.dumps(
                    dict(run=run,source=a,ordered_receipts_sha256=sha,image_hashes=images)))
                hashes[a]=q.digest(path)
            done=dict(run=run,ordinary=dict(run=run,n=400,feature_sha256=hashes,order_sha256=oh,ordered_receipts_sha256=sha,
                      scores={'stock':{'fid':0.}}),calls=dict(processes=[['boot',9]],observed_schedule={'stock':['stock']*20}),
                      resident_after_restore=fingerprint,timing=None)
            q.freeze(folder/'completion.json',done)
            spec=dict(donor_protocol=q.digest(root/'protocol.json'),search=search,scorer={},donor_stock_physical='stock',stock_head_words='unchanged-head')
            banks,p=q.stock_bank(phase,rows,spec)
            self.assertEqual(set(banks),{'stock','reference'})
            self.assertEqual((p['fid'],p['feature_sha256']),(0.,hashes))
            png.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Wrong ordinary stock'):
                q.stock_bank(phase,rows,spec)

    def test_confirmation_uses_the_frozen_nonstock_even_if_global_stock_wins(self):
        with TemporaryDirectory() as tmp,patch.object(q,'OUT',Path(tmp)/'cfg'),patch.object(q.donor,'OUT',Path(tmp)/'donor'):
            rows=[dict(id=str(i),category='a') for i in range(40)]
            spec=dict(schedules={q.STOCK:[4.5]*20,q.MSE:[3.]*20,q.FD:[4.]*20},confirm={'groups_sha256':'groups'})
            q.freeze(q.OUT/'protocol.json',spec)
            fids={a:i+1. for i,a in enumerate(q.CANDIDATES)}
            proofs={}
            for p in q.PASSES:
                q.freeze(q.OUT/p/'completion.json',dict(ordinary={'scores':{a:{'fid':fids[a]} for a in (q.MSE,q.FD)}}))
                q.freeze(q.donor.OUT/p/'completion.json',dict(ordinary={'scores':{q.STOCK:{'fid':fids[q.STOCK]}}}))
                proofs[p]=dict(fresh=q.digest(q.OUT/p/'completion.json'),fresh_processes=[['fresh',p]],donor=dict(
                    completion=q.digest(q.donor.OUT/p/'completion.json'),processes=[['old',p]]))
            selection=dict(winner=q.STOCK,nonstock=q.MSE,fids={p:fids for p in (*q.PASSES,'mean')},winner_schedule=spec['schedules'][q.STOCK],
                           nonstock_schedule=spec['schedules'][q.MSE],protocol=q.digest(q.OUT/'protocol.json'),sessions=proofs)
            q.freeze(q.OUT/'selection.json',selection)
            ref=np.random.default_rng(90).normal(size=(40,2))
            bank={'reference':ref}|{a:ref+i+.1 for i,a in enumerate(q.CONFIRM)}
            report=dict(ordinary=dict(scores={a:q.study.fid_terms(bank[a],ref) for a in q.CONFIRM},feature_sha256='features'),embeddings='emb',
                        calls=dict(processes=[['heldout','1']]),timing=dict(median_seconds={a:i+1. for i,a in enumerate(q.CONFIRM)},latency_sha256='clock'))
            q.freeze(q.OUT/'confirm/completion.json',report)
            with patch.object(q,'register',return_value=(rows,rows,spec)),patch.object(q,'measure',return_value=(bank,report)) as measure:
                q.execute('confirm')
                self.assertEqual(measure.call_args.args[3],q.roles_for('confirm',q.MSE))
                r=q.read(q.OUT/'confirmation.json')
                self.assertEqual((r['global_winner'],r['confirmed_nonstock']),(q.STOCK,q.MSE))
                self.assertEqual(r['primary'],'quantization_interaction')
                self.assertEqual(q.read(q.OUT/'completion.json')['new_confirmation_images'],4*len(rows))
                (q.OUT/'selection.json').write_text(json.dumps(selection|{'nonstock':q.FD}))
                with self.assertRaisesRegex(ValueError,'frozen image-FID'):
                    q.execute('confirm')
