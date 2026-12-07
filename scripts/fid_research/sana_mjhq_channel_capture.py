"""Register the stratified MJHQ training panel and capture the released native SANA terminal update."""
import argparse
from collections import Counter
from contextlib import ExitStack
from copy import copy
import fcntl
from functools import lru_cache, wraps
from hashlib import sha256
import inspect
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

from diffusers import DPMSolverMultistepScheduler
import numpy as np
from PIL import Image
from safetensors.torch import load_file, save_file
import torch

from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.research.sana_terminal_channel import SanaTerminalChannelScheduler
from blackwell_quant.runtime import ROOT, encoder_cache_key, generate_one, pipeline_class
from pixart_bias_search import score_precision
import sana_blend_image_search as baseline
from sana_blend_image_replay import decode, tensor_hash
from search_fid_features import digest, fid_terms
from single_image_io import atomic_save_png

head, midpoint = baseline.head, baseline.midpoint
read, require, freeze, objhash = head.read, head.require, head.freeze, head.objhash
OUT = ROOT/'results/sana/mjhq_channel_gradient_v1'
CAPTURE = OUT/'capture'
PARENT = baseline.OUT/'protocol.json'
PARENT_SHA = '1388f71e674c4188496fd32d6b9a4336c6e192c5f9dc7dfd9120f1fa2eaf98bb'
FINAL_INPUTS = ROOT/'results/fid_protocol/unified_native_final5000/reference_inputs.json'
SALT = 'sana-mjhq-channel-gradient-v1/train/'
STATE_KEYS = ('sample','previous_velocity','current_velocity','history0','history1','stock_latent')
SMOKE_GAINS = [-.5,.25,.5,-.25]*8


def choose_rows(pool):
    counts = Counter(r['category'] for r in pool)
    require(len(counts) == 10 and set(counts.values()) == {40}, 'Expected ten complete training categories')
    order = lambda r: sha256((SALT+r['id']).encode()).digest()
    selected = [r for c in sorted(counts) for r in sorted((r for r in pool if r['category']==c),key=order)[:12]]
    return sorted(selected,key=order)


def register():
    """Return the ordered 120 original row dictionaries and the immutable capture protocol."""
    require(digest(PARENT) == PARENT_SHA and digest(FINAL_INPUTS) ==
            '26ebc0e34b793b9d29bfc94b82520515e66240b9f7112aa0cd0859e828a09228', 'Changed upstream protocols')
    env, final = read(PARENT), read(FINAL_INPUTS)
    manifest = ROOT/'results/fid_protocol/final5000.json'
    paths = [baseline.SEARCH, midpoint.CONFIRM, manifest]
    pins = [env['search']['manifest_sha256'], env['confirm']['manifest_sha256'], final['manifest']]
    require([digest(p) for p in paths] == pins, 'Different training, holdout or final manifest')
    panels = [read(p) for p in paths]
    hashes = [[digest(Path(r['reference_image'])) for r in rows] for rows in panels]
    require([objhash(a) for a in hashes] == [env['search']['references_sha256'], env['confirm']['references_sha256'],
                                             final['ordered_jpeg_sha256']], 'Different matched real images')
    rows = choose_rows(panels[0])
    by_id = dict(zip((r['id'] for r in panels[0]), hashes[0], strict=True))
    records = [by_id[r['id']] for r in rows]
    own = head.panels.identities(rows, records)
    require(all(len(v)==len(rows)==120 for v in own.values()), 'Repeated training image, ID or text')
    exclusions = {name:head.panels.no_overlap(own,head.panels.identities(p,h),name)
                  for name,p,h in zip(('deployment400','final5000'),panels[1:],hashes[1:],strict=True)}
    code = [Path(__file__).resolve(), Path(inspect.getfile(SanaTerminalChannelScheduler)),
            Path(inspect.getfile(SanaTerminalChannelScheduler.__base__)), Path(inspect.getfile(DPMSolverMultistepScheduler)),
            *(Path(inspect.getfile(inspect.unwrap(f))) for f in (baseline.native_pipe, decode, generate_one, pipeline_class('sana'),
              head.stock.load_public, head.panels.embeddings, midpoint.prepare_device, score_precision,
              ImageEvaluator, fid_terms, atomic_save_png))]
    freeze(OUT/'train120.json',rows)
    spec = dict(parent=PARENT_SHA, panel_sha256=digest(OUT/'train120.json'), salt=SALT, n=120,
                counts=dict(Counter(r['category'] for r in rows)), exclusions=exclusions,
                manifests={str(p.relative_to(ROOT)):h for p,h in zip(paths,pins,strict=True)},
                references_sha256=records, scorer=env['scorer'], settings=env['settings'],
                encoder=env['encoder'], stock_transformer=env['stock_transformer'], wheel=env['wheel'],
                tf32=env['tf32'], timesteps=env['timesteps'], sigmas=env['sigmas'],
                smoke_id=rows[0]['id'], smoke_gains=SMOKE_GAINS,
                code={str(p.relative_to(ROOT)):digest(p) for p in code},
                capture='One stock native trajectory per prompt, including the jointly reused hardware smoke row. '
                        'Verify stock FP32 latent and decoded 1024px RGB against on-disk terminal replay for every row.')
    freeze(OUT/'capture_protocol.json',spec)
    return rows,spec


def stock_png(row):
    return CAPTURE/'images'/(row['filename']+'.png')


def tensor_path(row):
    return CAPTURE/'tensors'/(row['filename']+'.safetensors')


def receipt_path(row):
    return CAPTURE/'rows'/(row['filename']+'.json')


@lru_cache(maxsize=4)
def _solver(device):
    with torch.inference_mode(False):
        solver = DPMSolverMultistepScheduler.from_pretrained(ROOT/'artifacts/models/sana',subfolder='scheduler',local_files_only=True)
        solver.set_timesteps(20,device=device)
    return solver


def replay_latent(state, gains):
    """Differentiable stock terminal solver on the saved tensor device; gains is a floating 32-vector."""
    x,v,previous = state['sample'],state['current_velocity'],state['previous_velocity']
    a = torch.as_tensor(gains,device=x.device,dtype=x.dtype)
    require(a.shape==(32,), 'Expected 32 SANA channel gains')
    solver = copy(_solver(x.device))
    solver._step_index = 19
    solver.lower_order_nums = 2
    solver.model_outputs = [state['history0'],state['history1']]
    flow = v + a.view(1,32,1,1)*(previous-v)
    return solver.step(flow,solver.timesteps[-1],x,return_dict=False)[0]


def rgb_hash(image):
    require(image.mode=='RGB' and image.size==(1024,1024),'Expected 1024px RGB image')
    return sha256(image.tobytes()).hexdigest()


def load_state(row, device='cpu'):
    """Authenticate row, PNG, tensor bytes and pinned grid; return the FP32 tensors on device."""
    receipt = read(receipt_path(row))
    panel = read(OUT/'train120.json')
    spec = read(OUT/'capture_protocol.json')
    require(digest(OUT/'train120.json')==spec['panel_sha256'] and row in panel, 'Row outside registered training panel')
    if (OUT/'capture.json').is_file():
        finished=read(OUT/'capture.json')
        require(finished['protocol']==digest(OUT/'capture_protocol.json') and finished['n']==len(panel)
                and finished['row_sha256'][panel.index(row)]==digest(receipt_path(row)), 'Different sealed capture row')
    require(receipt['protocol']==digest(OUT/'capture_protocol.json') and receipt['row']==objhash(row)
            and receipt['tensor_sha256']==digest(tensor_path(row)) and receipt['png_sha256']==digest(stock_png(row))
            and receipt['stock_rgb']==receipt['replay_rgb'] and receipt['stock_latent']==receipt['replay_latent'],
            'Different or incomplete native capture')
    tensors = load_file(str(tensor_path(row)),device=str(device))
    require(set(tensors)==set(STATE_KEYS) and all(t.dtype==torch.float32 and t.shape==(1,32,32,32)
            for t in tensors.values()) and tensor_hash(tensors['stock_latent'])==receipt['stock_latent'],
            'Wrong native state tensors')
    with Image.open(stock_png(row)) as image:
        require(rgb_hash(image)==receipt['stock_rgb'],'Different decoded stock PNG')
    base = _solver(torch.device(device))
    require(base.timesteps.tolist()==spec['timesteps'] and base.sigmas.tolist()==spec['sigmas'], 'Different scheduler grid')
    return tensors


def _save_tensors(path, tensors):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as file:
        tmp = Path(file.name)
    try:
        save_file({k:v.detach().cpu().contiguous() for k,v in tensors.items()},str(tmp))
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


@torch.inference_mode()
def capture_row(pipe, row, spec, embedding_sha, *, smoke=False):
    scheduler = pipe.scheduler
    require(type(scheduler) is DPMSolverMultistepScheduler, 'Expected released stock solver')
    original_step = scheduler.step
    first, second = scheduler.dpm_solver_first_order_update, scheduler.multistep_dpm_solver_second_order_update
    inputs, steps, forwards, orders = {}, [], [], []
    deployed = SanaTerminalChannelScheduler.from_scheduler(scheduler,SMOKE_GAINS) if smoke else None
    shadow = None

    def forward(module,args,kwargs):
        require(module is pipe.transformer and args[0].dtype==torch.bfloat16 and args[0].shape==(2,32,32,32),
                'Unexpected native denoiser CFG input')
        forwards.append(kwargs['timestep'].detach())

    @wraps(first)
    def record_first(*args,**kwargs):
        orders.append(1)
        return first(*args,**kwargs)

    @wraps(second)
    def record_second(*args,**kwargs):
        orders.append(2)
        return second(*args,**kwargs)

    @wraps(original_step)
    def observe(model_output,timestep,sample,*args,**kwargs):
        nonlocal shadow
        i = len(steps)
        require(model_output.shape==sample.shape==(1,32,32,32) and sample.dtype==model_output.dtype==torch.float32
                and (i==0 or scheduler.step_index==i),'Different FP32 solver invocation')
        steps.append(timestep.detach())
        if deployed is not None:
            if i==0:
                deployed.set_timesteps(20,device=timestep.device)
                shadow=sample
            require(torch.equal(shadow.view(torch.int32),sample.view(torch.int32)), 'Channel solver changed stock prefix')
            shadow=deployed.step(model_output,timestep,shadow).prev_sample
        if i==18:
            inputs['previous_velocity']=model_output.detach().clone()
        if i==19:
            require(scheduler.lower_order_nums==2 and len(scheduler.model_outputs)==2, 'Unexpected terminal solver history')
            inputs.update(current_velocity=model_output.detach().clone(),sample=sample.detach().clone(),
                          history0=scheduler.model_outputs[0].detach().clone(),history1=scheduler.model_outputs[1].detach().clone())
        output = original_step(model_output,timestep,sample,*args,**kwargs)
        if i==19:
            inputs['stock_latent']=output[0].detach().clone()
        return output

    with ExitStack() as stack:
        stack.enter_context(pipe.transformer.register_forward_pre_hook(forward,with_kwargs=True))
        for method, observer in [('step',observe),('dpm_solver_first_order_update',record_first),
                                 ('multistep_dpm_solver_second_order_update',record_second)]:
            stack.enter_context(patch.object(scheduler,method,observer))
        image = generate_one(pipe,'sana',row,1024,20)
    expected = spec['timesteps']
    require(torch.stack(steps).tolist()==scheduler.timesteps.tolist()==expected and scheduler.sigmas.tolist()==spec['sigmas']
            and torch.stack(forwards).tolist()==[[t,t] for t in expected] and orders==[1]+[2]*18+[1]
            and scheduler.step_index==20 and pipe.guidance_scale==4.5,'Different scheduler, guidance or denoiser trace')
    path = stock_png(row)
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic_save_png(image,path)
    _save_tensors(tensor_path(row),inputs)
    # Read the actual serialized inputs before sealing this row.
    state=load_file(str(tensor_path(row)),device=str(inputs['sample'].device))
    stock=replay_latent(state,[0.]*32)
    observed_rgb=rgb_hash(image)
    recovered_rgb=rgb_hash(decode(pipe,stock))
    require(torch.equal(stock.view(torch.int32),inputs['stock_latent'].view(torch.int32)) and observed_rgb==recovered_rgb,
            'Serialized stock replay differs from the ordinary pipeline')
    with Image.open(path) as saved:
        require(rgb_hash(saved)==observed_rgb, 'Saved PNG differs from native output')
    check=None
    if deployed is not None:
        candidate=replay_latent(state,SMOKE_GAINS)
        require(torch.equal(shadow.view(torch.int32),candidate.view(torch.int32)), 'Nonuniform deployment differs from replay')
        actual, expected_rgb = rgb_hash(decode(pipe,shadow)),rgb_hash(decode(pipe,candidate))
        require(actual==expected_rgb and actual!=observed_rgb, 'Changed or ineffective nonuniform smoke')
        check=dict(gains=SMOKE_GAINS,latent_sha256=tensor_hash(shadow),rgb_sha256=actual,exact_prefix_states=20)
    rec=dict(protocol=digest(OUT/'capture_protocol.json'),row=objhash(row),embedding_sha256=embedding_sha,
             png_sha256=digest(path),tensor_sha256=digest(tensor_path(row)),stock_rgb=observed_rgb,replay_rgb=recovered_rgb,
             stock_latent=tensor_hash(inputs['stock_latent']),replay_latent=tensor_hash(stock),
             native_calls=len(forwards),solver_orders=orders,smoke=check)
    freeze(receipt_path(row),rec)


def score_paths(rows, generated_paths):
    """Return (generated float32 features, matched reference float32 features, image FID) in supplied order."""
    require(len(rows)==len(generated_paths)>=2 and len({r['id'] for r in rows})==len(rows), 'Invalid paired FID panel')
    reference_paths=[Path(r['reference_image']) for r in rows]
    generated_paths=[Path(p) for p in generated_paths]
    frozen=read(OUT/'capture_protocol.json')
    registered=read(OUT/'train120.json')
    require(digest(OUT/'train120.json')==frozen['panel_sha256'] and baseline.study.policy()==frozen['scorer'],
            'Different panel or official Inception')
    wanted={r['id']:(r,h) for r,h in zip(registered,frozen['references_sha256'],strict=True)}
    for r,p,ref in zip(rows,generated_paths,reference_paths,strict=True):
        require(wanted.get(r['id'])==(r,digest(ref)), 'Unmatched reference row')
        with Image.open(p) as im:
            require(im.format=='PNG' and im.mode=='RGB' and im.size==(1024,1024),'Expected an official-resolution lossless RGB PNG')
    evaluator=ImageEvaluator(device='cuda',batch_size=8)
    with score_precision():
        x,y=(evaluator.fid_features(paths) for paths in (generated_paths,reference_paths))
    require(all(a.shape==(len(rows),2048) and a.dtype==np.float32 and np.isfinite(a).all() for a in (x,y)),
            'Invalid clean Inception bank')
    return x,y,fid_terms(x,y)['fid']


def _verify_capture(rows):
    proof=read(OUT/'capture.json')
    require(proof['protocol']==digest(OUT/'capture_protocol.json') and proof['smoke']==digest(OUT/'smoke.json')
            and proof['row_sha256']==[digest(receipt_path(r)) for r in rows] and proof['n']==len(rows), 'Different completed capture')


def _stock_score(rows):
    _verify_capture(rows)
    marker=OUT/'stock_fid.json'
    path=OUT/'stock_features.npz'
    if marker.exists():
        proof=read(marker)
        require(proof['capture_sha256']==digest(OUT/'capture.json') and proof['features_sha256']==digest(path),
                'Different stored stock features')
        return
    for row in rows:
        load_state(row,'cpu')
    x,y,fid=score_paths(rows,[stock_png(r) for r in rows])
    with NamedTemporaryFile(dir=OUT,delete=False) as file:
        tmp=Path(file.name)
    try:
        with tmp.open('wb') as f:
            np.savez(f,ids=[r['id'] for r in rows],generated=x,reference=y)
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)
    freeze(marker,dict(capture_sha256=digest(OUT/'capture.json'),n=len(rows),fid=fid,
                       features=str(path.relative_to(ROOT)),features_sha256=digest(path)))


def run(stage):
    rows,spec=register()
    if stage=='register':
        return
    with (OUT/'.capture.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if stage=='score':
            midpoint.prepare_device()
            _stock_score(rows)
            return
        require(digest(PARENT)==PARENT_SHA,'Changed native parent')
        if stage=='capture':
            require((OUT/'smoke.json').is_file(),'Hardware smoke must complete before the full panel')
        targets=rows[:1] if stage=='smoke' else rows
        todo=[r for r in targets if not receipt_path(r).is_file()]
        if todo:
            midpoint.prepare_device()
            env=read(PARENT)
            require(env['wheel']==head.fit.cap.repeat.wheel() and env['stock_transformer']==head.stock.release_identity()
                    and env['pipeline_sha256']==digest(Path(inspect.getfile(pipeline_class('sana'))))
                    and all(digest(ROOT/p)==h for p,h in env['bf16_and_shared_assets'].items()),'Different native runtime')
            head.panels.embeddings(targets,encode=True)
            pipe=baseline.native_pipe(env)
            for r in todo:
                emb=head.panels.CACHE/(encoder_cache_key(r)+'.pt')
                capture_row(pipe,r,spec,digest(emb),smoke=r==rows[0])
                print('Captured',r['id'],flush=True)
        for r in targets:
            load_state(r,'cpu')
            rec=read(receipt_path(r))
            require(digest(head.panels.CACHE/(encoder_cache_key(r)+'.pt'))==rec['embedding_sha256'], 'Embedding changed')
        first=read(receipt_path(rows[0]))
        require(first['smoke'] and first['smoke']['gains']==SMOKE_GAINS and first['native_calls']==20,'Missing coupled smoke')
        freeze(OUT/'smoke.json',dict(protocol=digest(OUT/'capture_protocol.json'),id=rows[0]['id'],
                                     row_sha256=digest(receipt_path(rows[0])),stock_rgb=first['stock_rgb'],comparison=first['smoke']))
        if stage=='capture':
            freeze(OUT/'capture.json',dict(protocol=digest(OUT/'capture_protocol.json'),smoke=digest(OUT/'smoke.json'),
                                          n=len(rows),native_calls=20*len(rows),row_sha256=[digest(receipt_path(r)) for r in rows]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','smoke','capture','score'))
    run(parser.parse_args().stage)
