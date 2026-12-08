"""Measure native and BF16 velocities on identical states from ordinary stock FLUX trajectories."""
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from diffusers import FluxPipeline

import flux_quadrature_driver as loader
import flux_quadrature_native as trajectory
import flux_error_grid_math as geometry
from flux_error_grid_protocol import OUT, LOCAL, ROOT, read, digest, register, require, seal
from flux_lite_public_native import cached_path, image
from pixart_terminal_gradient import save_tensors

CONSTANT = ('pooled_projections', 'encoder_hidden_states', 'txt_ids', 'img_ids')
DYNAMIC = ('hidden_states', 'timestep')
FLAGS = ('guidance', 'joint_attention_kwargs', 'return_dict')


def cpu(t):
    return t.detach().to('cpu', copy=True)


def capture(pipe, row):
    packed = {'steps': [], 'velocity': []}
    flags = {}
    pending = []
    post = []
    def before(_module, args, kw):
        require(not args and set(kw) == set(CONSTANT+DYNAMIC+FLAGS), 'Unexpected denoiser inputs')
        require(kw['guidance'] is None and kw['joint_attention_kwargs'] in (None, {}) and kw['return_dict'] is False,
                'Unexpected guidance, attention settings or return type')
        if not packed['steps']:
            flags.update({k:kw[k] for k in FLAGS})
            packed['constant'] = {k:cpu(kw[k]) for k in CONSTANT}
        else:
            require(all(torch.equal(kw[k].detach().cpu(), packed['constant'][k]) for k in CONSTANT)
                    and flags == {k:kw[k] for k in FLAGS}, 'Conditioning changed across the trajectory')
        packed['steps'].append({k:cpu(kw[k]) for k in DYNAMIC})
    def after(_module, _args, out):
        require(not pending and isinstance(out, tuple) and len(out) == 1 and len(packed['steps']) == 1+len(packed['velocity']),
                'Invalid native forward order')
        packed['velocity'].append(cpu(out[0]))
        pending.append(out[0])
    original_step = pipe.scheduler.step
    @wraps(original_step)
    def checked_step(v,t,sample,*args,**kwargs):
        require(len(pending)==1 and v.is_set_to(pending.pop()) and
                torch.equal(sample.detach().cpu(),packed['steps'][-1]['hidden_states']),
                'The scheduler used a different state or velocity')
        out=original_step(v,t,sample,*args,**kwargs)
        post.append(trajectory.tensor_sha(out[0]))
        return out
    with ExitStack() as scope:
        scope.callback(pipe.transformer.register_forward_pre_hook(before, with_kwargs=True).remove)
        scope.callback(pipe.transformer.register_forward_hook(after).remove)
        scope.enter_context(patch.object(pipe.scheduler,'step',checked_step))
        rendered = image(pipe, row)
    trajectory.schedule_check(pipe.scheduler)
    packed['flags'] = flags
    packed['velocity'] = torch.stack(packed['velocity'])
    packed['post_sha256']=post
    require(rendered.size == (1024,1024) and rendered.mode == 'RGB' and pipe.scheduler.step_index == 4
            and not pending and len(post)==4,
            'Incomplete calibration generation')
    return packed


def validate(packet, row, scheduler_config):
    from diffusers import FlowMatchEulerDiscreteScheduler
    steps = packet['steps']
    v = packet['velocity']
    require(len(steps) == 4 and tuple(v.shape) == (4,1,4096,64) and v.dtype == torch.bfloat16,
            'Wrong velocity shape or dtype')
    c = packet['constant']
    embed = torch.load(cached_path(row), map_location='cpu', weights_only=True)
    require(embed['model']=='flux' and embed['prompt']==row['prompt'] and
            torch.equal(c['encoder_hidden_states'],embed['kwargs']['prompt_embeds']) and
            torch.equal(c['pooled_projections'],embed['kwargs']['pooled_prompt_embeds']), 'Changed actual conditioning')
    require(c['txt_ids'].shape == (256,3) and torch.count_nonzero(c['txt_ids']) == 0 and
            packet['flags']['guidance'] is None and packet['flags']['joint_attention_kwargs'] in (None,{})
            and packet['flags']['return_dict'] is False, 'Unexpected text position IDs or controls')
    # prepare_latents uses the pipeline's actual noise packing and deterministic CPU seed.
    from types import SimpleNamespace
    methods = SimpleNamespace(vae_scale_factor=8, _prepare_latent_image_ids=FluxPipeline._prepare_latent_image_ids,
                              _pack_latents=FluxPipeline._pack_latents)
    x, ids = FluxPipeline.prepare_latents(methods,1,16,1024,1024,torch.bfloat16,torch.device('cpu'),
                                         torch.Generator('cpu').manual_seed(row['seed']))
    require(torch.equal(c['img_ids'],ids), 'Wrong spatial position IDs')
    sch = FlowMatchEulerDiscreteScheduler.from_config(scheduler_config)
    sch.set_timesteps(sigmas=[1.,.75,.5,.25],device='cpu')
    for step, velocity, t, post in zip(steps,v,sch.timesteps,packet['post_sha256'],strict=True):
        expected_condition = t.expand(1).to(x.dtype) / 1000
        require(torch.equal(step['hidden_states'],x) and step['hidden_states'].dtype == torch.bfloat16
                and step['timestep'].dtype==expected_condition.dtype and torch.equal(step['timestep'],expected_condition)
                and torch.isfinite(velocity).all().item(), 'Stock Euler history or denoiser timestep mismatch')
        x = sch.step(velocity,t,x,return_dict=False)[0]
        require(trajectory.tensor_sha(x)==post,'CPU stock Euler replay differs from the observed update')


@torch.inference_mode()
def replay(pipe, packet):
    device = next(pipe.transformer.parameters()).device
    fixed = {k:v.to(device) for k,v in packet['constant'].items()}
    result = []
    for step in packet['steps']:
        args = {k:v.to(device) for k,v in step.items()}
        returned = pipe.transformer(**args,**fixed,**packet['flags'])
        require(isinstance(returned,tuple) and len(returned)==1 and returned[0].shape==step['hidden_states'].shape
                and returned[0].dtype==torch.bfloat16 and torch.isfinite(returned[0]).all().item(),
                'Incompatible same-state velocity')
        result.append(cpu(returned[0]))
    return torch.stack(result)


def identity():
    from inspect import getfile
    from diffusers import FlowMatchEulerDiscreteScheduler
    scripts = [Path(__file__), Path(geometry.__file__), Path(loader.__file__), Path(trajectory.__file__),
               Path(getfile(register)), Path(getfile(image)), Path(getfile(save_tensors))]
    return dict(protocol=register(), sources={str(p.relative_to(ROOT)):digest(p) for p in scripts},
                diffusers_pipeline=digest(Path(getfile(FluxPipeline))),
                diffusers_scheduler=digest(Path(getfile(FlowMatchEulerDiscreteScheduler))))


def artifact(stage, row):
    return LOCAL/stage/(row['filename']+'.pt')


def ticket(stage, row):
    return OUT/'calibration'/stage/'rows'/(row['filename']+'.json')


def validated_tensor(stage,row,run):
    rec=read(ticket(stage,row))
    src=artifact(stage,row)
    require(rec['run']==run and rec['id']==row['id'] and rec['seed']==row['seed'] and
            rec['tensor']==str(src.relative_to(ROOT)) and rec['sha256']==digest(src), 'Changed calibration row')
    return torch.load(src,map_location='cpu',weights_only=True)


def stage_receipt(stage):
    folder=OUT/'calibration'/stage
    rows=read(OUT/'calibration.json')
    run=digest(folder/'execution.json')
    files=[ticket(stage,r) for r in rows]
    require(set(files)==set((folder/'rows').glob('*.json')), 'Unexpected calibration row inventory')
    for row in rows:
        validated_tensor(stage,row,run)
    seal(folder/'complete.json',dict(run=run,ordered_rows=[digest(p) for p in files]))


def measure(stage):
    protocol=identity()
    rows=read(OUT/'calibration.json')
    base=OUT/'calibration'
    inputs={}
    if stage!='native':
        stage_receipt('native')
        inputs['native']=digest(base/'native/complete.json')
    pipe, runtime=loader.pipeline('bf16' if stage=='bf16' else 'native')
    folder=base/stage
    seal(folder/'execution.json',dict(**protocol,stage=stage,inputs=inputs,runtime=runtime))
    run=digest(folder/'execution.json')
    for i,row in enumerate(rows):
        p=ticket(stage,row)
        src=artifact(stage,row)
        if p.exists():
            validated_tensor(stage,row,run)
            continue
        if stage=='native':
            obj=capture(pipe,row)
            validate(obj,row,pipe.scheduler.config)
        else:
            native=validated_tensor('native',row,digest(base/'native/execution.json'))
            validate(native,row,pipe.scheduler.config)
            obj=replay(pipe,native)
        save_tensors(src,obj)
        seal(p,dict(run=run,id=row['id'],seed=row['seed'],tensor=str(src.relative_to(ROOT)),sha256=digest(src)))
        print(f'{stage} {i+1}/{len(rows)}',flush=True)
    stage_receipt(stage)


def grid_summary(grams):
    avg=np.mean(grams,axis=0)
    h=geometry.fit_widths(avg)
    rms=np.sqrt(np.maximum(np.diag(avg),0))
    denom=np.outer(rms,rms)
    correlation=np.divide(avg,denom,out=np.zeros_like(avg),where=denom>0)
    return dict(gram=avg.tolist(),rms=rms.tolist(),correlation=correlation.tolist(),valid_correlations=(denom>0).tolist(),
                widths=h.tolist(), sigmas=geometry.physical_sigmas(h).tolist(),
                residual_at_stock=float(geometry.STOCK@avg@geometry.STOCK), residual_at_fit=float(h@avg@h))


def aggregate():
    protocol=identity()
    base=OUT/'calibration'
    stages=('native','repeat','bf16')
    for s in stages:
        stage_receipt(s)
        exe=read(base/s/'execution.json')
        require(all(exe[k]==v for k,v in protocol.items()) and exe['stage']==s and
                exe['inputs']==({} if s=='native' else {'native':digest(base/'native/complete.json')}),
                'Calibration source does not match frozen design')
    rows=read(OUT/'calibration.json')
    groups=Counter()
    records=[]
    for row in rows:
        v={s:validated_tensor(s,row,digest(base/s/'execution.json')) for s in stages}
        orig=v['native']['velocity'].float().numpy()
        repeat=v['repeat'].float().numpy()
        teacher=v['bf16'].float().numpy()
        records.append(dict(id=row['id'],category=row['category'],half=groups[row['category']],
                            native=geometry.velocity_gram(orig,teacher).tolist(),
                            repeat=geometry.velocity_gram(repeat,teacher).tolist(),
                            noise=geometry.velocity_gram(orig,repeat).tolist()))
        groups[row['category']]+=1
    stats={k:grid_summary([r[k] for r in records]) for k in ('native','repeat','noise')}
    halves=[grid_summary([r['native'] for r in records if r['half']==i]) for i in range(2)]
    for i,report in enumerate(halves):
        other=np.asarray(halves[1-i]['gram'])
        widths=np.asarray(report['widths'])
        report['opposite_half_residual_at_fit']=float(widths@other@widths)
        report['opposite_half_residual_at_stock']=float(geometry.STOCK@other@geometry.STOCK)
    cross=(np.asarray(stats['native']['gram'])+np.asarray(stats['repeat']['gram'])-np.asarray(stats['noise']['gram']))/2
    h=np.array(stats['native']['widths'])
    grids={k:geometry.physical_sigmas(geometry.STOCK + a*(h-geometry.STOCK)).tolist()
           for k,a in [('stock',0.),('half',.5),('full',1.)]}
    seal(OUT/'geometry.json',dict(**protocol,complete={s:digest(base/s/'complete.json') for s in stages},
                                  calibration_grams=records,summary=stats,halves=halves,
                                  symmetrized_cross_repeat_residual_gram=cross.tolist(),grids=grids))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['native','repeat','bf16','geometry'])
    stage=p.parse_args().stage
    with (OUT/'.capture.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if stage=='geometry':
            aggregate()
        else:
            measure(stage)
