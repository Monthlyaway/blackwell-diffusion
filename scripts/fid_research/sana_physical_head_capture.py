"""Fresh stock native trajectories with the full final physical head input and an exact scheduler replay."""
import argparse
from contextlib import ExitStack, contextmanager
from copy import copy,deepcopy
import fcntl
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
from torch.nn.functional import linear

from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import generate_one
from pixart_bias_search import score_precision
from pixart_clean_vjp import decoded_rgb_uint8
from pixart_poll_winner import store_result
import sana_mjhq_channel_capture as cap
import sana_mjhq_channel_optimizer as old
import sana_physical_head_math as geom
from sana_public_velocity_fit import round_bf16
from single_image_io import atomic_save_png
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import read, digest, require


ROOT=cap.ROOT
OUT=ROOT/'results/sana/physical_head_fid_v1'
LOCAL=ROOT/'artifacts/calibration/sana_physical_head_fid_v1'
STOCK=ROOT/'results/sana/public_velocity_v1/stock_head.safetensors'
TEACHER=ROOT/'results/sana/terminal_image_response_v1'
GUARDS=dict(cpu_png_vs_gpu_abs=1e-3,cpu_png_vs_gpu_rel=2e-4,vjp_vs_cpu_abs=1e-5,vjp_vs_cpu_rel=2e-6)


def tensor_sha(t):
    return cap.tensor_hash(t.detach())


def saved_head():
    head=load_file(str(STOCK),device='cpu')
    require(set(head)=={'weight','bias'} and head['weight'].shape==(32,2240) and head['bias'].shape==(32,)
            and all(t.dtype==torch.bfloat16 for t in head.values()),'Wrong stock physical BF16 head')
    return head


def training_radius():
    bank=TEACHER/'features.npz'
    require(read(TEACHER/'render.json')['features_sha256']==digest(bank),'Invalid measured terminal trajectories')
    with np.load(bank,allow_pickle=False) as src:
        x,r,y=[src['flow_'+a][:8].astype(float) for a in ('stock','repeat','teacher')]
        ids=src['ids'][:8].tolist()
    require(ids==read(TEACHER/'design.json')['fit'] and x.shape==r.shape==y.shape==(8,32,32,32),'Different historical fit rows')
    cross=float(np.mean((y-x)*(y-r)))
    require(cross>0,'No positive historical full-field cross scale')
    return dict(ids=ids,cross_mse=cross,rms_velocity=float(np.sqrt(cross)),features_sha256=digest(bank))


def register():
    rows,spec=cap.register()
    raw=read(cap.PARENT)
    weight=saved_head()
    require(cap.head.word_ids(weight)==raw['stock_head_words'],'Different physical output head words')
    files=[Path(__file__),Path(geom.__file__),cap.PARENT,cap.OUT/'capture_protocol.json',cap.OUT/'train120.json',
           cap.OUT/'holdout_protocol.json',STOCK,TEACHER/'render.json',TEACHER/'design.json',
           ROOT/'results/sana/hidden_rank_fid_v1/diagnostics.json',Path(old.__file__),Path(cap.__file__),
           Path(__file__).with_name('sana_mjhq_vjp_replay.py'),Path(__file__).with_name('sana_physical_head_optimize.py'),
           Path(__file__).with_name('sana_physical_head_confirm.py'),Path(__file__).with_name('pixart_terminal_cpu_scorer.py'),
           Path(__file__).with_name('pixart_fid_cotangent.py'),Path(round_bf16.__code__.co_filename)]
    halves={}
    for cat in sorted({r['category'] for r in rows}):
        from hashlib import sha256
        group=sorted((r for r in rows if r['category']==cat),key=lambda r:sha256(('sana-physical-head-halves-v1/'+r['id']).encode()).digest())
        require(len(group)==12,'Wrong stratified training input')
        halves.update({r['id']:i//6 for i,r in enumerate(group)})
    plan=dict(sources={str(p.resolve().relative_to(ROOT)):digest(p) for p in files},n=120,settings=raw['settings'],
              native_projections=raw['native_projections'],halves=[halves[r['id']] for r in rows],
              radius=training_radius(),stock_head_words=raw['stock_head_words'],guards=GUARDS,
              surface='Fresh public native ordinary 20-step generation for each MJHQ120 prompt. Save the full BF16 last '
                      'proj_out input, actual BF16 head output, guided FP32 velocity, final scheduler input/history, '
                      'resulting latent and PNG in the same run. Smoke uses first training prompt once, including one '
                      'shadow alternative head matmul and a probe adjoint, without changing the actual stock trajectory.',
              loss='Official FID120 of THESE fresh stock images vs their matched JPEGs. Compute the full per-image feature '
                   'cotangent; check identical RGB and same-device Inception forward; backpropagate through the actual '
                   'scheduler, BF16 decoder and clean Inception surrogate. The derivative of BF16 head rounding uses STE. '
                   'Accumulate the raw physical 32x2240 weight gradient by contracting FP64 guided native hidden states '
                   'with the FP32 guided velocity adjoint. The physical bias stays stock.',
              update='Basis B is the 32-dimensional QR row space of the stock physical weight, fixed independent of pixel '
                     'scores. C is the uncentered second moment of guided hidden states projected onto B across all '
                     '120x1024 fresh tokens. A rank-one steepest-descent update in the C metric has predicted guided-flow '
                     'RMS equal to the fixed historical eight-prompt repeat cross RMS. No fits to teacher directions, '
                     'mean offsets, tunable ranks or line searches. Directly round W+delta from FP64 to BF16.',
              diagnosis='Before candidate pixels save per-half physical and whitened spectra, dot/cosines, alignment of both '
                        'halves to the selected rank-one step and gradient mass in the stock row space. Halves use a '
                        'prespecified 6 vs 6 prompts per category. These are coherence diagnostics, not an independent '
                        'validation or a search. Both halves share the same dataset-level FID cotangent.',
              decision='Compare fresh stock with one actual rounded head on the saved final prefix for every train row. '
                       'FID120 strictly lower selects the candidate; ties retain stock. For a nonzero selection, '
                       'generate two fresh full 20-step native images per prompt on the pre-existing disjoint MJHQ400 '
                       'confirmation panel. Only call 20 uses the selected physical BF16 head. Report 10 balanced '
                       'deletion groups and interleaved median latency with three warmups and ten calls/arm. '
                       'Lower actual FID400 and latency ratio <=1.05 qualify for future final5000. No new FID5000 is implied.')
    OUT.mkdir(parents=True,exist_ok=True)
    store_result(OUT/'protocol.json',plan)
    return rows,spec,plan


def local(row,name):
    return LOCAL/name/(row['filename']+('.png' if name=='stock_png' else '.safetensors'))


def marker(row):
    return OUT/'rows'/(row['filename']+'.json')


def replay(flow,state,spec):
    device=flow.device
    solver=copy(cap._solver(device))
    require(solver.sigmas.tolist()==spec['sigmas'] and solver.timesteps.tolist()==spec['timesteps'],'Different solver grid')
    solver._step_index=19
    solver.lower_order_nums=2
    solver.model_outputs=[state['history0'],state['history1']]
    return solver.step(flow,solver.timesteps[-1],state['sample'],return_dict=False)[0]


def head_input(state,stride):
    x=state['hidden']
    if list(x.stride())==stride:
        return x
    live=torch.empty_strided(x.shape,stride,dtype=x.dtype,device=x.device)
    live.copy_(x)
    return live


def state_files(row,device,protocol):
    rec=read(marker(row))
    require(rec['protocol']==protocol and rec['row']==cap.objhash(row) and rec['tensors']==digest(local(row,'states'))
            and rec['png']==digest(local(row,'stock_png')),'Different captured same-realization state')
    s=load_file(str(local(row,'states')),device=str(device))
    require(s['hidden'].shape==(2,1024,2240) and s['branch_output'].shape==(2,1024,32) and
            s['hidden'].dtype==s['branch_output'].dtype==torch.bfloat16 and
            all(s[k].dtype==torch.float32 and s[k].shape==(1,32,32,32)
                for k in ('sample','history0','history1','velocity','stock_latent')),'Wrong terminal capture dimensions')
    return s,rec


def replay_from_head(state,stride,head,spec):
    y=linear(head_input(state,stride),head['weight'],head['bias'])
    flow=geom.guided_head(y)
    return replay(flow,state,spec),y,flow


def capture_row(pipe,row,spec,protocol,embedding,smoke):
    p=marker(row)
    if p.exists():
        _,rec=state_files(row,'cpu',protocol)
        require(rec['embedding_sha256']==embedding and rec['smoke']==smoke,'Changed recovered capture row')
        return rec
    original=pipe.transformer.proj_out
    require(type(original) is torch.nn.Linear and cap.head.word_ids(original.state_dict())==read(cap.PARENT)['stock_head_words'],
            'Public head is not the registered physical BF16 layer')
    probe=None
    if smoke:
        probe=deepcopy(original)
        with torch.no_grad():
            probe.weight.copy_(round_bf16(original.weight.double()*1.03125))
    scheduler=pipe.scheduler
    require(type(scheduler) is cap.DPMSolverMultistepScheduler,'Unexpected scheduler type')
    orig=scheduler.step
    calls=[]; ticks=[]; state={}; hidden_stride=None
    def observe(layer,args,result):
        nonlocal hidden_stride
        calls.append(len(calls)+1)
        require(len(calls)<=20 and layer is original,'Unexpected native head execution')
        if len(calls)==20:
            x=args[0]
            require(x.shape==(2,1024,2240) and result.shape==(2,1024,32) and x.dtype==result.dtype==torch.bfloat16,
                    'Public physical output head layout changed')
            hidden_stride=list(x.stride())
            state.update(hidden=x.detach().contiguous().clone(),branch_output=result.detach().contiguous().clone())
            if probe is not None:
                state['live_probe_output']=probe(x).detach().contiguous().clone()
    @wraps(orig)
    def traced(v,t,sample,*args,**kwargs):
        i=len(ticks)
        ticks.append(t.detach())
        require(len(calls)==i+1 and v.dtype==sample.dtype==torch.float32,'Head and scheduler call order differs')
        if i==19:
            require(scheduler.step_index==19 and scheduler.lower_order_nums==2,'Wrong terminal solver order')
            state.update(velocity=v.detach().clone(),sample=sample.detach().clone(),
                         history0=scheduler.model_outputs[0].detach().clone(),history1=scheduler.model_outputs[1].detach().clone())
        out=orig(v,t,sample,*args,**kwargs)
        if i==19:
            state['stock_latent']=out[0].detach().clone()
        return out
    with torch.inference_mode(),ExitStack() as stack:
        stack.enter_context(original.register_forward_hook(observe))
        stack.enter_context(patch.object(scheduler,'step',traced))
        im=generate_one(pipe,'sana',row,1024,20)
    require(calls==list(range(1,21)) and torch.stack(ticks).tolist()==spec['timesteps'] and
            scheduler.sigmas.tolist()==spec['sigmas'] and pipe.guidance_scale==4.5 and int(pipe.transformer.config.patch_size)==1,
            'Different sampler or unpatchification')
    png=local(row,'stock_png')
    png.parent.mkdir(parents=True,exist_ok=True)
    atomic_save_png(im,png)
    cap._save_tensors(local(row,'states'),state)
    saved=load_file(str(local(row,'states')),device='cuda')
    with torch.no_grad():
        z,y,v=replay_from_head(saved,hidden_stride,original.state_dict(),spec)
        require(torch.equal(y,saved['branch_output']) and torch.equal(v,saved['velocity']) and
                torch.equal(z,saved['stock_latent']) and cap.rgb_hash(cap.decode(pipe,z))==cap.rgb_hash(im),
                'Native BF16 head, CFG, stock solver or decoder replay differs at '+row['id'])
        note=None
        if smoke:
            z2,y2,_=replay_from_head(saved,hidden_stride,probe.state_dict(),spec)
            image2=cap.decode(pipe,z2)
            require(torch.equal(y2,saved['live_probe_output']) and not torch.equal(z2,z) and
                    cap.rgb_hash(image2)!=cap.rgb_hash(im),'Smoke alternate head failed to reproduce a different terminal image')
            note=dict(real_probe_head_words=cap.head.word_ids(probe.state_dict()),changed_output_words=int((y2!=y).sum()),
                      probe_latent=tensor_sha(z2),probe_rgb=cap.rgb_hash(image2))
    # Use a scalar probe only to exercise the decoder/solver backward before capture proceeds.
    if smoke:
        flow=saved['velocity'].detach().requires_grad_()
        rgb=old.decoded(pipe.vae,replay(flow,saved,spec))
        g,=torch.autograd.grad(rgb.float().mean(),flow)
        dw=geom.weight_vjp(g,head_input(saved,hidden_stride))
        require(np.isfinite(dw).all() and np.linalg.norm(dw)>0,'Degenerate terminal physical-weight smoke VJP')
        note['probe_gradient_frobenius']=float(np.linalg.norm(dw))
        note['probe_gradient_shape']=list(dw.shape)
    p.parent.mkdir(parents=True,exist_ok=True)
    rec=dict(protocol=protocol,row=cap.objhash(row),id=row['id'],seed=row['seed'],embedding_sha256=embedding,
             calls=20,smoke=smoke,smoke_check=note,hidden_shape=list(saved['hidden'].shape),hidden_stride=hidden_stride,
             tensors=digest(local(row,'states')),png=digest(png),stock_rgb=cap.rgb_hash(im),stock_latent=tensor_sha(z))
    store_result(p,rec)
    return rec


def stage(action):
    rows,spec,plan=register()
    if action=='register':
        print('Registered',digest(OUT/'protocol.json'),flush=True)
        return
    protocol=digest(OUT/'protocol.json')
    cap.midpoint.prepare_device()
    if action=='capture':
        require(read(OUT/'smoke.json')['protocol']==protocol,'Run witnessed smoke first')
    panel=rows[:1] if action=='smoke' else rows
    verified_embeddings=cap.head.panels.embeddings(panel,encode=False)
    embeddings=[digest(cap.head.panels.CACHE/(cap.encoder_cache_key(r)+'.pt')) for r in panel]
    require(cap.objhash(embeddings)==verified_embeddings,'Different real encoder inputs')
    env=read(cap.PARENT)
    require(env['stock_transformer']==cap.head.stock.release_identity() and env['wheel']==cap.head.fit.cap.repeat.wheel(),
            'Different public native checkpoint or wheel')
    pipe=cap.baseline.native_pipe(env)
    for i,(r,e) in enumerate(zip(panel,embeddings,strict=True)):
        capture_row(pipe,r,spec,protocol,e,i==0)
        if (i+1)%20==0:
            print('Fresh ordinary stock',i+1,'/',len(panel),flush=True)
    if action=='smoke':
        rec=read(marker(rows[0]))
        store_result(OUT/'smoke.json',dict(protocol=protocol,id=rows[0]['id'],row=digest(marker(rows[0])),
                    shape=rec['hidden_shape'],hidden_stride=rec['hidden_stride'],native_calls=20,probe=rec['smoke_check']))
        print(read(OUT/'smoke.json'),flush=True)
        return
    del pipe
    torch.cuda.empty_cache()
    ims=[local(r,'stock_png') for r in rows]
    x,y,score=cap.score_paths(rows,ims)
    ev=ImageEvaluator(device='cpu',batch_size=1)
    with torch.jit.optimized_execution(False):
        cpu=ev.fid_features(ims)
    diff=cpu.astype(float)-x
    pa=np.abs(diff).max(1);pr=np.linalg.norm(diff,axis=1)/np.linalg.norm(x,axis=1)
    require(pa.max()<GUARDS['cpu_png_vs_gpu_abs'] and pr.max()<GUARDS['cpu_png_vs_gpu_rel'] and
            abs(gaussian_fid(x,y)-score)<1e-7,'Fresh official/CPU PNG feature mismatch')
    archive=OUT/'stock_features.npz'
    old.save_bank(archive,ids=np.asarray([r['id'] for r in rows]),generated=x,reference=y,cpu_png=cpu)
    store_result(OUT/'capture.json',dict(protocol=protocol,smoke=digest(OUT/'smoke.json'),n=len(rows),
        rows=[digest(marker(r)) for r in rows],pngs=[digest(p) for p in ims],features=digest(archive),
        fid=score,cpu_gpu_max_absolute=pa.tolist(),cpu_gpu_relative_l2=pr.tolist()))
    print('Fresh FID120',score,flush=True)


@contextmanager
def lock():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        yield


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('register','smoke','capture'))
    with lock():
        stage(cli.parse_args().stage)
