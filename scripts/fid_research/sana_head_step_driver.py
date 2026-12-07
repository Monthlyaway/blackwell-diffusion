"""Render physical terminal SANA head steps on shared native trajectories and time ordinary deployments."""
import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
import fcntl
from functools import lru_cache, wraps
from pathlib import Path
import time
from unittest.mock import patch

from PIL import Image
from safetensors.torch import load_file
import torch

from blackwell_quant.runtime import generate_one
import sana_paired_physical_heads as paired
from sana_head_step_math import interpolate_head
from sana_head_step_panels import OUT, ROOT
from single_image_io import atomic_save_png


phys, cap, head = paired.phys, paired.cap, paired.head
read, digest, require, seal = head.read, head.digest, head.require, head.freeze
word_ids = head.word_ids
LOCAL = ROOT/'artifacts/calibration/sana_head_step_fid_v1'
BASE = dict(stock=0.,half=.5,full=1.)
SPEC = cap.OUT/'capture_protocol.json'


@lru_cache(maxsize=1)
def endpoints():
    stock = phys.saved_head()
    full = load_file(str(paired.WEIGHTS['matched']),device='cpu')
    require(set(stock)==set(full)=={'weight','bias'} and torch.equal(stock['bias'],full['bias'])
            and all(full[k].shape==stock[k].shape and full[k].dtype==torch.bfloat16
                    and bool(torch.isfinite(full[k]).all()) for k in stock),
            'Different physical BF16 direction or released bias')
    return stock, full


def head_weights(alpha):
    stock,full = endpoints()
    return dict(weight=interpolate_head(stock['weight'],full['weight'],alpha),bias=stock['bias'])


def physical_alias(alpha):
    candidate = head_weights(alpha)
    for name,a in BASE.items():
        base = head_weights(a)
        if torch.equal(candidate['weight'].view(torch.int16),base['weight'].view(torch.int16)):
            return name
    return 'probe'


def rows(split):
    key = {'fit':'fit200','confirm':'confirm400'}[split]
    plan = read(OUT/'protocol.json')
    file = OUT/(key+'.json')
    require(digest(file)==plan['manifests'][key], 'Different step-size panel')
    rr = read(file)
    n = 200 if split=='fit' else 400
    require(len(rr)==len({r['id'] for r in rr})==n and sorted(Counter(r['category'] for r in rr).values())==[n//10]*10
            and [digest(Path(r['reference_image'])) for r in rr]==plan['reference_sha256'][key], 'Wrong matched references or IDs')
    return rr


def implementation():
    plan,spec = read(OUT/'protocol.json'),read(SPEC)
    require(all(digest(ROOT/k)==v for k,v in plan['sources'].items()) and
            all(digest(ROOT/k)==v for k,v in spec['code'].items()) and spec['stock_transformer']==head.stock.release_identity()
            and spec['wheel']==head.fit.cap.repeat.wheel() and paired.cfg.study.policy()==spec['scorer'] and
            plan['settings']==spec['settings'], 'Changed planned deployment, feature policy or panel sources')
    fixed = {k:word_ids(head_weights(v)) for k,v in BASE.items()}
    require(len({c['weight'] for c in fixed.values()})==3 and fixed['stock']==word_ids(endpoints()[0])
            and fixed['full']==word_ids(endpoints()[1]), 'Frozen stock, half and full are not the three expected physical weights')
    src = Path(__file__).parent
    files = [Path(__file__), src/'sana_head_step_math.py', src/'sana_head_step_score.py', Path(paired.__file__),
             Path(phys.__file__),Path(phys.geom.__file__),Path(cap.__file__),Path(paired.cfg.__file__),
             Path(phys.old.save_bank.__code__.co_filename),Path(phys.gaussian_fid.__code__.co_filename),
             Path(word_ids.__code__.co_filename),Path(head.panels.embeddings.__code__.co_filename),SPEC,cap.PARENT]
    return dict(protocol=digest(OUT/'protocol.json'),sources={str(p.resolve().relative_to(ROOT)):digest(p) for p in files},
                base_heads=fixed,settings=spec['settings'],scorer=spec['scorer'],native=spec['stock_transformer'],
                wheel=spec['wheel'],timesteps=spec['timesteps'],sigmas=spec['sigmas'])


def roots():
    require(read(OUT/'implementation.json')==implementation(), 'Changed sealed implementation')
    return {k:digest(OUT/(k+'.json')) for k in ('protocol','implementation')}


def png(split,arm,row):
    return LOCAL/split/'images'/arm/(row['filename']+'.png')


def receipt(row,path):
    return dict(id=row['id'],filename=row['filename'],seed=row['seed'],path=str(path.relative_to(ROOT)),sha256=digest(path))


def store_png(im,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic_save_png(im,path)


def exact(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


@torch.inference_mode()
def observe(pipe,row,spec):
    """Observe one ordinary generation. Only the compact terminal replay inputs escape this scope."""
    layer,solver = pipe.transformer.proj_out,pipe.scheduler
    require(type(layer) is torch.nn.Linear and type(solver) is cap.DPMSolverMultistepScheduler, 'Unexpected native layer or solver')
    calls,times,states,seen = 0,[],{},{}
    stride = None
    def head_call(module,args,result):
        nonlocal calls,stride
        calls += 1
        require(calls<=20 and module is layer, 'Unexpected extra physical head invocation')
        if calls==20:
            x, = args
            require(x.shape==(2,1024,2240) and result.shape==(2,1024,32) and x.dtype==result.dtype==torch.bfloat16,
                    'Wrong terminal hidden/branch layout')
            stride = list(x.stride())
            states['hidden'] = x.detach().contiguous().clone()
            seen['branch'] = result.detach().clone()
    step = solver.step
    @wraps(step)
    def observe_step(v,t,sample,*args,**kwargs):
        times.append(t.detach())
        require(calls==len(times) and v.dtype==sample.dtype==torch.float32,'Broken 20-call trajectory')
        if calls==20:
            require(solver.step_index==19 and solver.lower_order_nums==2, 'Wrong terminal solver history')
            states.update(sample=sample.detach().clone(),history0=solver.model_outputs[0].detach().clone(),
                          history1=solver.model_outputs[1].detach().clone())
            seen['flow'] = v.detach().clone()
        ret = step(v,t,sample,*args,**kwargs)
        if calls==20:
            seen['latent'] = ret[0].detach().clone()
        return ret
    with ExitStack() as stack:
        stack.enter_context(layer.register_forward_hook(head_call))
        stack.enter_context(patch.object(solver,'step',observe_step))
        im = generate_one(pipe,'sana',row,1024,20)
    require(calls==len(times)==20 and torch.stack(times).tolist()==spec['timesteps'] and solver.sigmas.tolist()==spec['sigmas']
            and pipe.guidance_scale==4.5 and int(pipe.transformer.config.patch_size)==1, 'Changed Euler/CFG/pixel schedule')
    z,y,v = phys.replay_from_head(states,stride,layer.state_dict(keep_vars=True),spec)
    require(exact(y,seen['branch']) and exact(v,seen['flow']) and exact(z,seen['latent']),
            'Same-prefix stock physical matmul, guided velocity or scheduler state differs')
    rgb = cap.rgb_hash(im)
    require(cap.rgb_hash(cap.decode(pipe,z))==rgb, 'Stock replay RGB differs from the ordinary pipeline')
    proof = dict(calls=calls,stride=stride,hidden=phys.tensor_sha(states['hidden']),branch=phys.tensor_sha(y),
                 flow=phys.tensor_sha(v),latent=phys.tensor_sha(z),rgb=rgb)
    return states,im,proof


def state_file(row):
    return LOCAL/'fit/states'/(row['filename']+'.safetensors')


def local_marker(stage,row):
    return LOCAL/'receipts'/stage/(row['filename']+'.json')


def read_marker(stage,row,key):
    p = local_marker(stage,row)
    data = read(p)
    require(all(data[k]==v for k,v in key.items()), 'Different physical row source')
    for name,item in data['images'].items():
        file = png('confirm' if stage=='confirm' else 'fit',name,row)
        require(item==receipt(row,file), 'Different saved native PNG '+name)
    if stage=='fit/base':
        require(data['states']==digest(state_file(row)),'Changed shared fit trajectory')
    return data


def load_state(row,record):
    file = state_file(row)
    require(digest(file)==record['states'], 'Different shared prefix')
    s = load_file(str(file),device='cuda')
    require(set(s)=={'sample','history0','history1','hidden'} and s['hidden'].shape==(2,1024,2240)
            and s['hidden'].dtype==torch.bfloat16 and all(s[k].shape==(1,32,32,32) and s[k].dtype==torch.float32
                    for k in ('sample','history0','history1')),'Incorrect portable terminal layout')
    return s


@torch.inference_mode()
def render_row(pipe,row,spec,stage,physical,ident,embedding):
    marker = local_marker(stage,row)
    key = dict(**ident,stage=stage,row=cap.objhash(row),embedding=embedding)
    if marker.is_file():
        return read_marker(stage,row,key)
    split = 'confirm' if stage=='confirm' else 'fit'
    info, images = {},{}
    if stage=='fit/probe':
        origin = read_marker('fit/base',row,dict(protocol=ident['protocol'],implementation=ident['implementation'],
                                               stage='fit/base',row=cap.objhash(row),embedding=embedding))
        state = load_state(row,origin)
        obs = origin['observation']
        info['base_row'] = digest(local_marker('fit/base',row))
        # Recheck state, stride and bias after serialization and process transfer.
        z,y,v = phys.replay_from_head(state,obs['stride'],pipe.transformer.proj_out.state_dict(keep_vars=True),spec)
        require((phys.tensor_sha(y),phys.tensor_sha(v),phys.tensor_sha(z))==(obs['branch'],obs['flow'],obs['latent']),
                'Stored probe prefix no longer reconstructs stock')
    else:
        state,ordinary,obs = observe(pipe,row,spec)
        info['observation'] = obs
        path = png(split,'stock',row)
        store_png(ordinary,path)
        with Image.open(path) as encoded:
            require(cap.rgb_hash(encoded)==obs['rgb'],'Stock serialized RGB changed')
        images['stock'] = receipt(row,path)
        if stage=='fit/base':
            cap._save_tensors(state_file(row),state)
            info['states'] = digest(state_file(row))
    alt = {}
    for name,w in physical.items():
        if name=='stock':
            continue
        z,y,v = phys.replay_from_head(state,obs['stride'],w,spec)
        im = cap.decode(pipe,z)
        path = png(split,name,row)
        store_png(im,path)
        alt[name] = dict(branch=phys.tensor_sha(y),flow=phys.tensor_sha(v),latent=phys.tensor_sha(z),rgb=cap.rgb_hash(im))
        images[name] = receipt(row,path)
    seal(marker,dict(**key,**info,images=images,alternates=alt))
    return read_marker(stage,row,key)


def proposal(ident):
    p = read(OUT/'proposal.json')
    require(all(p[k]==v for k,v in ident.items()) and p['base_render']==digest(OUT/'fit/base/render.json')
            and p['alias']==physical_alias(p['alpha']) and p['head_words']==word_ids(head_weights(p['alpha'])),
            'Proposal lost its measured physical endpoints or BF16 words')
    return p


def selected(ident):
    p = proposal(ident)
    sel = read(OUT/'selection.json')
    require(all(sel[k]==v for k,v in ident.items()) and sel['base_render']==p['base_render']
            and sel['proposal']==digest(OUT/'proposal.json') and sel['probe_render']==digest(OUT/'fit/probe/render.json'),
            'Different frozen training FID')
    alphas = dict(BASE)
    if p['alias']=='probe':
        alphas['probe']=p['alpha']
    scores = sel['scores']
    require(set(scores)==set(alphas) and all(torch.isfinite(torch.tensor(list(scores.values()),dtype=torch.float64))),
            'Nonfinite or incomplete physical FID200')
    best = min(alphas,key=lambda k:(scores[k],alphas[k]))
    require(sel['winner']==best and sel['alpha']==alphas[best] and sel['head_words']==word_ids(head_weights(alphas[best])),
            'Selected weight does not minimize measured training FID')
    return sel


def confirmation_arms(ident):
    sel = selected(ident)
    if sel['winner']=='stock':
        return {}
    alphas = dict(stock=0.,full=1.)
    if sel['head_words']!=word_ids(head_weights(1.)):
        alphas['selected']=sel['alpha']
    return alphas


def setup(rr,alphas):
    cap.midpoint.prepare_device()
    emb = head.panels.embeddings(rr,encode=True)
    hashes = [digest(head.panels.CACHE/(cap.encoder_cache_key(row)+'.pt')) for row in rr]
    require(emb==cap.objhash(hashes),'Changed ordered embeddings')
    pipe = cap.baseline.native_pipe(read(cap.PARENT))
    require(word_ids(pipe.transformer.proj_out.state_dict())==word_ids(endpoints()[0]),'Different resident stock head')
    original = pipe.transformer.proj_out
    # Linear's ATen matmul can select its accumulation path based on parameter flags
    # even under inference mode; mirror the resident layer for every terminal replay.
    physical = {a:{k:torch.nn.Parameter(v.to(getattr(original,k)),requires_grad=getattr(original,k).requires_grad)
                   for k,v in head_weights(t).items()} for a,t in alphas.items()}
    return pipe,physical,hashes


def run_render(stage,smoke=False):
    ident = roots()
    split = 'confirm' if stage=='confirm' else 'fit'
    rr = rows(split)
    members = list(rr)
    alphas = dict(BASE)
    if stage=='fit/probe':
        p = proposal(ident)
        alphas = {'probe':p['alpha']} if p['alias']=='probe' else {}
        ident['proposal'] = digest(OUT/'proposal.json')
    elif stage=='confirm':
        alphas = confirmation_arms(ident)
        ident['selection'] = digest(OUT/'selection.json')
    manifest = dict(**ident,stage=stage,alphas=alphas,heads={a:word_ids(head_weights(v)) for a,v in alphas.items()},
                    rows_sha256=cap.objhash(members),schedule=read(OUT/'implementation.json')['timesteps'])
    if not alphas:
        seal(OUT/stage/'render.json',dict(**manifest,arms={},row_receipts=[],skipped=True))
        return
    require(not smoke or stage=='fit/base','Smoke must use the first native training prefix')
    if smoke:
        rr=rr[:1]
    pipe,physical,embeddings=setup(rr,alphas)
    spec=read(SPEC)
    original = read(OUT/'fit/base/render.json') if stage=='fit/probe' else {}
    images={k:[] for k in alphas}
    incremental=[]
    for i,(r,embed) in enumerate(zip(rr,embeddings,strict=True)):
        if stage=='fit/probe':
            require(digest(local_marker('fit/base',r))==original['row_receipts'][i],'Probe uses a different base realization')
        rec=render_row(pipe,r,spec,stage,physical,ident,embed)
        require(set(rec['images'])==set(alphas), 'Incomplete physical terminal images')
        for a in alphas:
            images[a].append(rec['images'][a])
        incremental.append(digest(local_marker(stage,r)))
        if (i+1)%20==0:
            print(stage,i+1,'/',len(rr),flush=True)
    if smoke:
        seal(OUT/'smoke.json',dict(**ident,id=rr[0]['id'],row_receipt=incremental[0],arms=images,
                                   exact=rec['observation'],alternates=rec['alternates']))
    else:
        if stage=='fit/base' and (OUT/'smoke.json').is_file():
            require(incremental[0]==read(OUT/'smoke.json')['row_receipt'],'Smoke and train used different first prefixes')
        seal(OUT/stage/'render.json',dict(**manifest,arms=images,row_receipts=incremental,
                                          embeddings=cap.objhash(embeddings),skipped=False))


def time_order(names,i):
    return list(names[i%len(names):])+list(names[:i%len(names)])


def clock():
    ident = roots()
    alphas = confirmation_arms(ident)
    ident['selection'] = digest(OUT/'selection.json')
    path=OUT/'latency.json'
    if not alphas:
        seal(path,dict(**ident,skipped=True,alphas={},rows=[],seconds={},warmup_seconds={}))
        return
    rr=rows('confirm')[:13]
    names=list(alphas)
    design=dict(**ident,alphas=alphas,heads={k:word_ids(head_weights(v)) for k,v in alphas.items()},rows=[r['id'] for r in rr],
                orders=[time_order(names,i) for i in range(13)],warmups=3,
                scope='Co-session ordinary 20-step public native release; cached embeddings through RGB PIL including '
                      'the selected terminal module dispatch. CUDA synchronized. Head/weight setup and PNG saving excluded.')
    if path.exists():
        rec=read(path)
        require(all(rec[k]==v for k,v in design.items()) and all(len(rec['seconds'][a])==10 for a in names),
                'Different ordinary physical clock')
        return
    pipe,physical,embeddings=setup(rr,alphas)
    stock=pipe.transformer.proj_out
    layers={'stock':stock}
    for a,state in physical.items():
        if a!='stock':
            alternate=deepcopy(stock)
            alternate.load_state_dict(state,strict=True)
            require(word_ids(alternate.state_dict())==design['heads'][a], 'Different ordinary physical weights')
            layers[a]=phys.geom.TerminalHead(stock,alternate).eval()
    warm,meas={a:[] for a in names},{a:[] for a in names}
    try:
        for i,r in enumerate(rr):
            for a in design['orders'][i]:
                head.exclusive()
                pipe.transformer.proj_out=layers[a]
                if a!='stock':
                    layers[a].calls=0
                torch.cuda.synchronize()
                t0=time.perf_counter()
                im=generate_one(pipe,'sana',r,1024,20)
                torch.cuda.synchronize()
                (warm if i<3 else meas)[a].append(time.perf_counter()-t0)
                require(im.size==(1024,1024) and im.mode=='RGB' and pipe.scheduler.step_index==20 and
                        (a=='stock' or layers[a].calls==20),'Ordinary timed physical trajectory changed')
    finally:
        pipe.transformer.proj_out=stock
    seal(path,dict(**design,seconds=meas,warmup_seconds=warm,embeddings=cap.objhash(embeddings),skipped=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','smoke','base','probe','confirm','clock'))
    stage=parser.parse_args().stage
    if stage=='seal':
        rows('fit')
        rows('confirm')
        seal(OUT/'implementation.json',implementation())
    else:
        with (OUT/'.driver.lock').open('a') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX | fcntl.LOCK_NB)
            if stage=='clock':
                clock()
            else:
                run_render({'smoke':'fit/base','base':'fit/base','probe':'fit/probe','confirm':'confirm'}[stage],stage=='smoke')
