"""Trace the block-1 native text FF across four full dev trajectories and replay it on fixed inputs."""
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.flux.pipeline_flux import calculate_shift, retrieve_timesteps
import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

import flux_dev_floor_fid as floor
from blackwell_quant.research import flux_dev
from search_fid_features import digest
from single_image_io import atomic_save_png

common=floor.common
ROOT=common.ROOT
OUT=floor.OUT.parent/'text_ff_floor_trajectory_v1'
FF='transformer_blocks.1.ff_context'
ARMS=('unit','repeat','p13','p7')
PHYSICAL={'unit':'unit','repeat':'unit','p13':'p13','p7':'p7'}
TEACHER=[FF+'.'+k for k in ('net.0.proj.weight','net.0.proj.bias','net.2.weight','net.2.bias')]
SHAPE=(50,512,3072)
PERIODS={'early':(0,17),'middle':(17,34),'late':(34,50),'all':(0,50)}
require,immutable,read=common.require,common.immutable,common.read


def schedule():
    sch=FlowMatchEulerDiscreteScheduler.from_pretrained(flux_dev.BASE/'scheduler',local_files_only=True)
    cfg=sch.config
    mu=calculate_shift(4096,cfg.base_image_seq_len,cfg.max_image_seq_len,cfg.base_shift,cfg.max_shift)
    ts,n=retrieve_timesteps(sch,50,'cpu',sigmas=np.linspace(1.,1/50,50),mu=mu)
    require(n==50 and len(ts)==50 and (ts[:-1]>ts[1:]).all(),'Unexpected dev trajectory schedule')
    return ts.float().tolist(),(ts.to(torch.bfloat16)/1000).float().tolist()


def teacher_weights(device):
    folder=flux_dev.BASE/'transformer'
    index=read(folder/'diffusion_pytorch_model.safetensors.index.json')['weight_map']
    base=read(flux_dev.BASE_RECEIPT)['files']
    files={index[k] for k in TEACHER}
    sources={n:digest(folder/n) for n in [*sorted(files),'diffusion_pytorch_model.safetensors.index.json']}
    require(all(base['transformer/'+n]['sha256']==h for n,h in sources.items()),'Different pinned dev BF16 teacher shard or index')
    with ExitStack() as stack:
        handles={n:stack.enter_context(safe_open(str(folder/n),framework='pt',device='cpu')) for n in files}
        weights=[handles[index[k]].get_tensor(k).to(device) for k in TEACHER]
    dims=[(12288,3072),(12288,),(3072,12288),(3072,)]
    require(all(tuple(v.shape)==shape and v.dtype==torch.bfloat16 for v,shape in zip(weights,dims,strict=True)),'Wrong dev BF16 FF')
    return weights,dict(shards=sources,tensors={k:floor.tensor_digest(v) for k,v in zip(TEACHER,weights,strict=True)})


def register(strict=False):
    source,cohorts=floor.register(strict=True)
    banks=floor.bind(source,strict=True)
    cap=floor.diagnosis.capture
    rows=cohorts['search'][:4]
    prior=read(cap.OUT/'capture.json')
    previous=read(cap.OUT/'capture_protocol.json')
    kernel=read(floor.diagnosis.OUT/'protocol.json')['kernel']
    require(floor.diagnosis.kernel_evidence()==kernel,'Different installed fused Nunchaku text FF implementation')
    require(previous['rows']==[r['id'] for r in rows] and prior['layers']==cap.LAYERS and len(prior['rows'])==4
            and all((r['id'],r['seed'])==(p['id'],p['seed']) and p['capture_protocol']==digest(cap.OUT/'capture_protocol.json')
                    and p['sha256']==digest(cap.OUT/f'input_{i}.pt') for i,(r,p) in enumerate(zip(rows,prior['rows'],strict=True))),
            'Different four-prompt CPU FF study')
    noise=read(cap.NOISE)
    require([r['id'] for r in noise['rows']]==previous['rows'] and all(r['noise_equal'] for r in noise['rows']),'Changed initial noise audit')
    inputs=[dict(id=r['id'],seed=r['seed'],initial_latent_sha256=p['packed_bf16_sha256_by_cpu_threads']['4'],
                 embeddings_sha256=digest(flux_dev.embedding_path(r))) for r,p in zip(rows,noise['rows'],strict=True)]
    require(all(p['embedding_sha256']==i['embeddings_sha256'] for i,p in zip(inputs,noise['rows'],strict=True)), 'Changed embeddings')
    _,teacher=teacher_weights('cpu')
    ts,model_ts=schedule()
    spec=dict(model='FLUX.1-dev',target=FF,resolution=1024,steps=50,guidance=3.5,positive_only=True,tokens=512,width=3072,
              shape=list(SHAPE),arms=list(ARMS),states=PHYSICAL,checkpoint_sha256=source['checkpoint_sha256'],
              physical_sha256=source['active_packed_sha256'],floor_input_sha256=digest(floor.OUT/'protocol.json'),
              floor_implementation_sha256=digest(floor.OUT/'implementation.json'),local_capture_sha256=digest(cap.OUT/'capture.json'),
              fixed_layer_sha256=source['fixed_layer_tensor_sha256'],rows=inputs,ordered_rows_sha256=common.row_hash(rows),
              kernel_sha256=kernel['binary_sha256'],
              generation_tf32=source['generation_tf32'],timesteps=ts,model_timesteps=model_ts,teacher=teacher,
              periods_zero_based_half_open={k:list(v) for k,v in PERIODS.items()},
              ordinary='Record one complete ordinary unit trajectory first, then the three other trajectories on the same seed in a fixed rotated order. A new unit repeat measures free-running variation. Observe before and after the entire block-1 text FF on every positive transformer call.',
              fixed_input='On each captured native unit FF input run the pinned BF16 teacher including biases and tanh GELU, and the installed native two-linear fused module with each of the three factors. Compare all output elements to teacher and compare unit replay to captured native output. These are local teacher responses on native inputs, not a free-running BF16 model.',
              endpoint=dict(mode='clean',device='cpu',batch_size=8,dtype='float32',tf32=False,
                            extractor_sha256=source['scorer']['extractor_sha256'],features=2048),
              statistics='Exact FP64 sums of squared differences over 512 tokens and 3072 channels by step, phase and prompt. Descriptive rank correlations with endpoint L2 across four original prompts per nonbaseline arm. No four-image FID or model-wide inference.',
              code_sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in
                (Path(__file__),Path(floor.__file__),Path(common.__file__),Path(cap.__file__),Path(floor.diagnosis.__file__),
                 ROOT/'src/blackwell_quant/evaluation.py',ROOT/'scripts/single_image_io.py')})
    require(not (OUT/'execution.json').exists() or (OUT/'protocol.json').is_file(),'Missing preregistration')
    immutable(OUT/'protocol.json',spec,strict)
    return spec,source,rows,banks


def save_tensors(path, tensors):
    path.parent.mkdir(exist_ok=True,parents=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        name=Path(tmp.name)
    try:
        save_file(tensors,str(name))
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def take_step(tensor,shape):
    require(isinstance(tensor,torch.Tensor) and tensor.dtype==torch.bfloat16 and tuple(tensor.shape)==(1,*shape),
            'Unexpected native text FF shape or precision')
    return tensor[0].detach()


@torch.inference_mode()
def observe(pipe,ff,image,spec,noise_sha):
    n,t,w=spec['shape']
    observed={k:torch.empty((n,t,w),dtype=torch.bfloat16,device='cpu') for k in ('input','output')}
    ticks=[]
    state='model'
    def model_hook(_module,args,kw):
        nonlocal state
        j=len(ticks)
        require(j<n and state=='model' and not args and kw['timestep'].dtype==torch.bfloat16
                and tuple(kw['timestep'].shape)==(1,) and tuple(kw['guidance'].shape)==(1,) and float(kw['guidance'][0])==spec['guidance']
                and pipe.scheduler.step_index==(None if j==0 else j) and len(pipe.scheduler.timesteps)==n,
                'Expected a single positive transformer call at the next native step')
        actual=float(pipe.scheduler.timesteps[j])
        normalized=float(kw['timestep'][0])
        require(actual==spec['timesteps'][j] and normalized==spec['model_timesteps'][j],'Unexpected scheduler or model timestep')
        if j==0:
            require(floor.tensor_digest(kw['hidden_states'])==noise_sha,'Different initial packed dev noise')
        ticks.append([actual,normalized])
        state='input'
    def pre(_module,args):
        nonlocal state
        require(state=='input' and len(args)==1,'Duplicate or missing model call before FF input')
        observed['input'][len(ticks)-1].copy_(take_step(args[0],(t,w)))
        state='output'
    def post(_module,_args,out):
        nonlocal state
        require(state=='output','Unpaired FF output')
        observed['output'][len(ticks)-1].copy_(take_step(out,(t,w)))
        state='model'
    with ExitStack() as stack:
        stack.callback(pipe.transformer.register_forward_pre_hook(model_hook,with_kwargs=True).remove)
        stack.callback(ff.register_forward_pre_hook(pre).remove)
        stack.callback(ff.register_forward_hook(post).remove)
        rendered=image()
    require(len(ticks)==n and state=='model' and rendered.mode=='RGB' and rendered.size==(spec['resolution'],)*2,'Incomplete ordinary FLUX image')
    return rendered,observed,ticks


@torch.inference_mode()
def teacher_forward(x,weights):
    up,b_up,down,b_down=weights
    h=F.gelu(F.linear(x,up,b_up),approximate='tanh')
    return F.linear(h,down,b_down)


@torch.inference_mode()
def fixed_predictions(inputs,ff,states,teacher,device):
    result={a:torch.empty_like(inputs) for a in ['teacher',*floor.ARMS]}
    try:
        for arm in result:
            if arm!='teacher':
                states.activate(arm)
            for j,saved in enumerate(inputs):
                x=saved.unsqueeze(0).to(device)
                y=teacher_forward(x,teacher) if arm=='teacher' else ff(x)
                result[arm][j].copy_(take_step(y,tuple(saved.shape)))
    finally:
        states.activate('unit')
    return result


def squared_by_step(a,b=None):
    require(a.dtype==torch.bfloat16 and a.ndim==3 and (b is None or (a.dtype==b.dtype and a.shape==b.shape)),
            'Mismatched replay arrays')
    values=[]
    for j,x in enumerate(a):
        v=x.double() if b is None else x.double()-b[j].double()
        s=v.square().sum().item()
        require(np.isfinite(s),'Nonfinite archived FF value')
        values.append(s)
    return values


def step_summary(values,periods):
    return dict(steps=values,sums={k:sum(values[lo:hi]) for k,(lo,hi) in periods.items()})


def row_order(index):
    extra=list(ARMS[1:])
    offset=index%len(extra)
    return ['unit',*extra[offset:],*extra[:offset]]


def endpoint_features(evaluator,paths):
    with common.scoring_precision():
        x=evaluator.fid_features(paths)
    require(x.shape==(len(paths),2048) and x.dtype==np.float32 and np.isfinite(x).all(),'Invalid CPU clean Inception features')
    return torch.from_numpy(x)


def row_diagnostic(i,row,spec,run,live,teacher,evaluator,verify):
    root=OUT/'rows'/row['filename']
    record=spec['rows'][i]
    require(record['id']==row['id'] and record['seed']==row['seed'],'Mismatched four-prompt row')
    ff=live.pipe.transformer.get_submodule(FF) if live is not None else None
    key=dict(run=run,id=row['id'],seed=row['seed'],row_sha256=common.row_hash([row]))
    order=row_order(i)
    events={}
    free={}
    baseline=None
    periods=spec['periods_zero_based_half_open']
    for arm in order:
        state=PHYSICAL[arm]
        values=root/(arm+'.safetensors')
        png=root/(arm+'.png')
        identity=dict(**key,kind='ordinary',arm=arm,order=order,physical=spec['physical_sha256'][state])
        def generate():
            live.activate(state)
            try:
                image,tensors,steps=observe(live.pipe,ff,lambda:live.image(state,row),spec,record['initial_latent_sha256'])
                save_tensors(values,tensors)
                atomic_save_png(image,png)
            finally:
                live.activate('unit')
            return dict(tensors_sha256=digest(values),png_sha256=digest(png),ticks=steps,
                        ordinary_images=1,native_denoiser_steps=len(steps))
        e,h=common.operation(root/'attempts/ordinary'/arm,identity,generate if live else None)
        require(e['png_sha256']==digest(png) and e['tensors_sha256']==digest(values) and e['ordinary_images']==1
                and e['native_denoiser_steps']==spec['steps'] and e['ticks']==[list(pair) for pair in zip(spec['timesteps'],spec['model_timesteps'],strict=True)],
                'Changed ordinary trace, schedule or PNG')
        events[arm]=h
        tensors=load_file(str(values),device='cpu')
        require(set(tensors)=={'input','output'} and all(tuple(v.shape)==tuple(spec['shape']) and v.dtype==torch.bfloat16
                for v in tensors.values()),'Invalid native trajectory shape')
        if arm=='unit':
            baseline=tensors
        else:
            free[arm]={k:step_summary(squared_by_step(tensors[k],baseline[k]),periods) for k in ('input','output')}
    del tensors
    reference_energy={k:step_summary(squared_by_step(baseline[k]),periods) for k in ('input','output')}
    fixed_path=root/'fixed.safetensors'
    def replay_ff():
        predictions=fixed_predictions(baseline['input'],ff,live,teacher,teacher[0].device)
        save_tensors(fixed_path,predictions)
        return dict(prediction_sha256=digest(fixed_path),native_calls=3*spec['steps'],teacher_calls=spec['steps'])
    fixed,h=common.operation(root/'attempts/fixed',dict(**key,kind='fixed',baseline_receipt=events['unit']),replay_ff if live else None)
    require(fixed['prediction_sha256']==digest(fixed_path) and fixed['native_calls']==3*spec['steps'] and fixed['teacher_calls']==spec['steps'],
            'Changed fixed-input replay')
    events['fixed']=h
    pred=load_file(str(fixed_path),device='cpu')
    require(set(pred)=={'teacher',*floor.ARMS} and all(v.shape==baseline['output'].shape and v.dtype==torch.bfloat16 for v in pred.values()),
            'Wrong teacher or native fixed predictions')
    error={a:step_summary(squared_by_step(pred[a],pred['teacher']),periods) for a in floor.ARMS}
    replay=step_summary(squared_by_step(pred['unit'],baseline['output']),periods)
    teacher_energy=step_summary(squared_by_step(pred['teacher']),periods)
    # Use canonical arm order for scoring even when generation order rotates.
    pictures=[root/(a+'.png') for a in ARMS]
    feature_path=root/'endpoint.safetensors'
    def score():
        save_tensors(feature_path,dict(features=endpoint_features(evaluator,pictures)))
        return dict(feature_sha256=digest(feature_path),images=len(pictures))
    image_hashes=[digest(p) for p in pictures]
    feature_event,h=common.operation(root/'attempts/endpoint',dict(**key,kind='endpoint',arms=list(ARMS),png_sha256=image_hashes),
                                     score if not verify else None)
    require(digest(feature_path)==feature_event['feature_sha256'] and feature_event['images']==len(ARMS),'Changed clean endpoint features')
    events['endpoint']=h
    features=load_file(str(feature_path))['features']
    require(features.shape==(len(ARMS),2048) and features.dtype==torch.float32 and torch.isfinite(features).all(),'Bad endpoint bank')
    if verify:
        fresh=endpoint_features(evaluator,pictures)
        require(torch.allclose(fresh,features,rtol=1e-5,atol=1e-5),'CPU clean endpoint feature re-extraction changed')
    endpoint={a:float(torch.linalg.vector_norm(features[j].double()-features[0].double())) for j,a in enumerate(ARMS)}
    summary=dict(id=row['id'],seed=row['seed'],run=run,events=events,order=order,free_running_vs_unit=free,
                 baseline_energy=reference_energy,fixed_teacher_sse=error,fixed_teacher_energy=teacher_energy,
                 capture_vs_fixed_unit_sse=replay,endpoint_l2_vs_unit=endpoint,ordered_png_sha256=dict(zip(ARMS,image_hashes)),
                 feature_sha256=feature_event['feature_sha256'])
    immutable(root/'summary.json',summary,verify,numeric=True)
    return summary


def summarize(rows,periods):
    def aggregate(get):
        return {name:sum(get(r)['sums'][name] for r in rows) for name in periods}
    drift={a:{k:aggregate(lambda r:r['free_running_vs_unit'][a][k]) for k in ('input','output')} for a in ARMS[1:]}
    local={a:aggregate(lambda r:r['fixed_teacher_sse'][a]) for a in floor.ARMS}
    reference=aggregate(lambda r:r['fixed_teacher_energy'])
    def rank_corr(x,y):
        if len(set(x))<2 or len(set(y))<2:
            return None
        return float(spearmanr(x,y).statistic)
    link={}
    for arm in ARMS[1:]:
        endpoint=[r['endpoint_l2_vs_unit'][arm] for r in rows]
        distance=[r['free_running_vs_unit'][arm]['output']['sums']['all'] for r in rows]
        link[arm]=dict(endpoint_l2_by_prompt=endpoint,mean_endpoint_l2=float(np.mean(endpoint)),
                       free_output_sse_by_prompt=distance,descriptive_spearman=rank_corr(distance,endpoint))
        if arm!='repeat':
            repeat=[r['endpoint_l2_vs_unit']['repeat'] for r in rows]
            link[arm]['endpoint_l2_minus_repeat_by_prompt']=[v-b for v,b in zip(endpoint,repeat,strict=True)]
            link[arm]['free_output_sse_minus_repeat_by_period']={p:drift[arm]['output'][p]-drift['repeat']['output'][p] for p in periods}
    return dict(free_running_sse=drift,fixed_teacher_sse=local,teacher_energy=reference,
                fixed_teacher_delta_vs_unit={a:{p:local[a][p]-local['unit'][p] for p in periods} for a in ('p13','p7')},
                fixed_relative_sse={a:{p:local[a][p]/reference[p] if reference[p]>0 else None for p in periods} for a in floor.ARMS},
                fixed_unit_vs_captured=aggregate(lambda r:r['capture_vs_fixed_unit_sse']),endpoint_vs_trajectory=link)


def cost(run,spec,rows):
    counts=Counter(); seconds=Counter(); unknown=[]; hashes=[]
    known={r['id']:(r['filename'],r['seed']) for r in rows}
    for path in sorted((OUT/'rows').glob('*/attempts/**/*.json')):
        e=read(path)
        parts=path.relative_to(OUT/'rows').parts
        kind=e['kind']
        require(known[e['id']]==(parts[0],e['seed']) and e['run']==run and parts[2]==kind
                and kind in ('ordinary','fixed','endpoint') and e['status'] in ('started','completed'),
                'Incorrect attempt in trajectory ledger')
        hashes.append(digest(path))
        if e['status']=='started':
            unknown.append(str(path.relative_to(OUT)))
        else:
            require(np.isfinite(e['wall_seconds']) and e['wall_seconds']>=0,'Invalid diagnostic duration')
            counts[kind]+=1
            seconds[kind]+=e['wall_seconds']
    require(counts=={'ordinary':4*len(rows),'fixed':len(rows),'endpoint':len(rows)},'Incorrect committed trajectory cost')
    return dict(completed=dict(counts),wall_seconds_by_operation=dict(seconds),unresolved_attempts=unknown,
                ordered_attempts_sha256=common.objhash(hashes),ordinary_native_images=counts['ordinary'],
                ordinary_denoiser_calls=counts['ordinary']*spec['steps'],fixed_native_ff_calls=3*spec['steps']*counts['fixed'],
                fixed_bf16_teacher_ff_calls=spec['steps']*counts['fixed'],endpoint_images=counts['endpoint']*len(ARMS))


def execute(stage):
    verify=stage=='verify'
    spec,source,rows,banks=register(verify)
    if stage in ('prepare','bind'):
        return spec
    marker=OUT/'completion.json'
    require(not verify or marker.is_file(),'Missing completed dev trajectory diagnostic')
    replay=verify or marker.is_file()
    run_file=OUT/'execution.json'
    if replay:
        live=teacher=None
        gpu=read(run_file)['gpu']
    else:
        from nunchaku.models.attention import NunchakuFeedForward
        live=floor.Deployment(source,banks)
        ff=live.pipe.transformer.get_submodule(FF)
        require(isinstance(ff,NunchakuFeedForward) and ff.net[0].approximate=='tanh'
                and ff.net[2].smooth_factor is live.states.target,'Unexpected live fused block-1 feedforward or target')
        teacher,proof=teacher_weights('cuda')
        require(proof==spec['teacher'],'Changed loaded teacher matrices')
        gpu=torch.cuda.get_device_name()
    require('5090' in gpu,'Expected SM120 RTX 5090')
    immutable(run_file,dict(model=spec['model'],protocol_sha256=digest(OUT/'protocol.json'),capability=[12,0],gpu=gpu,
                            ordered_rows_sha256=spec['ordered_rows_sha256'],physical_sha256=spec['physical_sha256'],
                            execution='Observed normal positive FLUX.1-dev trajectories; separately replayed fused text FF on the archived unit inputs.'),replay)
    run=digest(run_file)
    evaluator=common.ImageEvaluator(device='cpu',batch_size=8)
    require(digest(evaluator.assets/'inception-2015-12-05.pt')==spec['endpoint']['extractor_sha256'],'Different clean endpoint extractor')
    start=OUT/'wall_start.json'
    if not start.exists():
        immutable(start,dict(run=run,unix_seconds=time.time()),replay)
    require(read(start)['run']==run,'Different start clock')
    try:
        summaries=[row_diagnostic(i,r,spec,run,live,teacher,evaluator,replay) for i,r in enumerate(rows)]
    finally:
        if live is not None:
            live.restore_and_check()
    results=OUT/'results.json'
    record=dict(run=run,n=len(rows),ordered_rows=[r['id'] for r in rows],periods=spec['periods_zero_based_half_open'],
                row_summary_sha256=[digest(OUT/'rows'/r['filename']/'summary.json') for r in rows],
                **summarize(summaries,spec['periods_zero_based_half_open']))
    immutable(results,record,replay,numeric=True)
    end=OUT/'wall_end.json'
    if not end.exists():
        immutable(end,dict(run=run,unix_seconds=time.time()),replay)
    require(read(end)['run']==run and read(end)['unix_seconds']>=read(start)['unix_seconds'],'Invalid diagnostic wall clock')
    done=dict(status='measured',protocol_sha256=digest(OUT/'protocol.json'),run=run,n=len(rows),steps=spec['steps'],
              results_sha256=digest(results),elapsed_seconds_including_io_and_restarts=read(end)['unix_seconds']-read(start)['unix_seconds'],
              cost=cost(run,spec,rows))
    immutable(marker,done,replay)
    return done


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','bind','run','verify'))
    stage=parser.parse_args().stage
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.diagnostic.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(stage)
