"""Optimize a bounded physical native SANA FF-UP update against actual image FID120."""
import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
import torch

from pixart_poll_winner import store_result
from sana_public_velocity_fit import round_bf16
import sana_ff_up_capture as probe
import sana_ff_up_geometry as geometry
import sana_mjhq_channel_optimizer as opt
from sana_ff_up_capture import KEY, WEIGHTS, cap
from verify_flux_prompt_gain import digest, read, require

ROOT=cap.ROOT
OUT=ROOT/'results/sana/ff_up_fid_v1'
LOCAL=ROOT/'artifacts/calibration/sana_ff_up_fid_v1'
ARMS={'stock':0.,'negative':-1.,'positive':1.}


def weights():
    geo=read(OUT/'geometry.json')
    require(geo['key']==KEY and all(digest(OUT/(a+'_up.safetensors'))==geo['overlays'][a]
            for a in ('stock','candidate')) and geo['sources'][str(Path(geometry.__file__).relative_to(ROOT))]
            ==digest(Path(geometry.__file__)), 'Geometry or packed endpoint was replaced')
    pair=[load_file(str(OUT/(s+'_up.safetensors'))) for s in ('stock','candidate')]
    with safe_open(WEIGHTS,framework='pt',device='cpu') as f:
        base=f.get_tensor(KEY)
    require(all(set(a)=={KEY} and a[KEY].shape==(2304,32) and a[KEY].dtype==torch.bfloat16 for a in pair)
            and torch.equal(base,pair[0][KEY]) and not torch.equal(base,pair[1][KEY]), 'Wrong or zero physical FF UP')
    return base,pair[1][KEY]


def physical(base,positive,gain):
    require(np.isfinite(gain) and abs(gain)<=1., 'Invalid finite difference step')
    if gain==0 or gain==1:
        return (base if gain==0 else positive).clone()
    return geometry.line_weights(base,positive,gain)[KEY]


def vertex(scores):
    lo,mid,hi=(scores[k] for k in ('negative','stock','positive'))
    require(np.isfinite([lo,mid,hi]).all(),'Invalid FID stencil')
    slope=(hi-lo)/2
    curvature=lo-2*mid+hi
    v=-slope/curvature if curvature>0 else None
    return dict(slope=slope,curvature=curvature,gain=v if v is not None and -1<v<1 else None)


def protocol():
    # Trust the existing upstream disjointness receipts; final image files are never opened.
    train=read(cap.OUT/'train120.json')
    spec=read(cap.OUT/'capture_protocol.json')
    hold_plan=read(cap.OUT/'holdout_protocol.json')
    hold=read(cap.midpoint.CONFIRM)
    require(len(train)==120 and len(hold)==400 and len({r['id'] for r in train+hold})==520
            and digest(cap.OUT/'train120.json')==spec['panel_sha256']
            and digest(cap.midpoint.CONFIRM)==hold_plan['confirm']['manifest_sha256']
            and all(d==0 for group in spec['exclusions'].values() for d in group.values()), 'Changed panel or exclusions')
    require([digest(Path(r['reference_image'])) for r in train]==spec['references_sha256']
            and cap.objhash([digest(Path(r['reference_image'])) for r in hold])==hold_plan['confirm']['references_sha256'],
            'Changed train or confirmation JPEGs')
    base,positive=weights()
    paths=[Path(__file__),Path(probe.__file__),Path(__file__).with_name('sana_ff_up_confirm.py'),
        Path(__file__).with_name('sana_ff_up_geometry.py'),OUT/'geometry.json',OUT/'stock_up.safetensors',
        OUT/'candidate_up.safetensors',cap.PARENT,cap.OUT/'capture_protocol.json',cap.OUT/'train120.json',
        cap.OUT/'holdout_protocol.json',Path(probe.replay.__code__.co_filename),Path(probe.geom.__file__),
        Path(cap.__file__),Path(round_bf16.__code__.co_filename),ROOT/'vendor/nunchaku/src/SanaModel.cpp',
        ROOT/'vendor/nunchaku/src/Linear.cpp',ROOT/'vendor/nunchaku/src/interop/torch.cpp',
        ROOT/'vendor/nunchaku/src/kernels/misc_kernels_impl.cuh',ROOT/'vendor/nunchaku/src/Module.h']
    plan=dict(key=KEY,panel_n=120,confirmation_n=400,source={str(p.resolve().relative_to(ROOT)):digest(p) for p in paths},
        actual_native_release=read(cap.PARENT)['stock_transformer'],wheel=read(cap.PARENT)['wheel'],
        source_gemm=digest(Path(probe.svdq_gemm_w4a4_cuda.__code__.co_filename)),
        physical={a:cap.tensor_hash(physical(base,positive,g)) for a,g in ARMS.items()},
        scope='SANA public native: last denoising call only, final transformer block GLUMBConv.point_conv. '
              'Keep original fused GLU, native group16 codes/scales, rank32 DOWN, all earlier projections, '
              'original BF16 norm/head, CFG, 20-step DPMSolver and DC-AE. One same-shape packed BF16 UP changes.',
        direction='Rank-one local affine-free teacher residual correction in historical FF hidden/DOWN coordinates; '
                  'plus endpoint is already rounded to physical BF16 by the CPU geometry analysis. Only image FID fits '
                  'its signed final scale within [-1,+1]; no confirmation or final reference supervises fitting.',
        smoke='Read actual FP4 codes, FP8 scales, FP32 low-rank buffer, gate and residual on the ordinary final call. '
              'Stock AND physical +1 full deployments must reproduce their own final GEMM output, gated residual, '
              'guided velocity, solver latent and decoded RGB bitwise on their own captured native inputs. '
              'Also compare opposite overlay on the very same packed inputs. Reuse the smoke stock training row.',
        optimize='Use 120 distinct ordinary stock trajectories. Serialize only the final fused GEMM inputs and image '
                 'suffix state. Score identical frozen realized prefixes at -1,0,+1 with actual native GEMM and PNGs. '
                 'Fit the three observed FIDs to a scalar quadratic. If curvature positive and vertex strictly in '
                 '(-1,+1) and rounded weights distinct, render the vertex exactly once and score actual image FID. '
                 'Pick smallest measured FID120; tied priority stock, negative, positive, then vertex.',
        confirm='For nonzero winner, run 800 fresh ordinary monolithic native images for paired MJHQ400. All arms '
                'start with same CPU seed/identical embedding per prompt. Last call uses resident patched native model '
                'through unmodified C++-registered GEMM. Earlier 19 use original. Interleave arms including 3+10 sync '
                'latencies. Paired 10-group deletion t95, lower FID400 and median latency ratio <=1.05 to promote.')
    OUT.mkdir(parents=True,exist_ok=True)
    store_result(OUT/'protocol.json',plan)
    return train,hold,spec


@contextmanager
def lock():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a') as h:
        fcntl.flock(h,fcntl.LOCK_EX)
        yield


class TerminalNative(torch.nn.Module):
    def __init__(self,stock,alternate):
        super().__init__()
        self.stock,self.alternate=stock,alternate
        self.calls=0

    def forward(self,*args,**kwargs):
        self.calls+=1
        require(self.calls<=20,'Unexpected native call after terminal step')
        return (self.alternate if self.calls==20 else self.stock)(*args,**kwargs)


def public_pipeline():
    env=read(cap.PARENT)
    require(env['stock_transformer']==cap.head.stock.release_identity() and env['wheel']==cap.head.fit.cap.repeat.wheel(),
            'Different public release or native binary')
    return cap.baseline.native_pipe(env)


def alternate(pipe,up):
    second=public_pipeline()
    live=second.transformer.transformer_blocks[0]
    live.m.loadDict({KEY:up.detach().contiguous().cpu()},True)
    return TerminalNative(pipe.transformer.transformer_blocks[0],live).eval()


def embedding(row):
    return digest(cap.head.panels.CACHE/(cap.encoder_cache_key(row)+'.pt'))


def paths(row):
    return (LOCAL/'state'/(row['filename']+'.safetensors'),LOCAL/'stock'/(row['filename']+'.png'),
            OUT/'rows'/(row['filename']+'.json'))


def capture(pipe,row,spec,w,up,mode):
    path,png,marker=paths(row)
    src=dict(protocol=digest(OUT/'protocol.json'),id=row['id'],seed=row['seed'],embedding=embedding(row))
    if not marker.exists():
        im,s,trace=probe.observe(pipe,pipe.transformer.transformer_blocks[0],row,spec,w,up,mode)
        cap._save_tensors(path,s)
        png.parent.mkdir(parents=True,exist_ok=True)
        cap.atomic_save_png(im,png)
        # Verify the actual serialized state drives the same stock physical output and RGB.
        saved=load_file(str(path),device='cuda')
        ff,_,_,z,rgb=probe.suffix(pipe,saved,w,up,trace['mode'],spec)
        require(trace['ff']==cap.tensor_hash(ff) and trace['latent']==cap.tensor_hash(z)
                and trace['stock_rgb']==cap.rgb_hash(rgb),'Reloaded native terminal stock differs')
        marker.parent.mkdir(parents=True,exist_ok=True)
        store_result(marker,dict(**src,trace=trace,state=digest(path),png=digest(png)))
    rec=read(marker)
    require(all(rec[k]==v for k,v in src.items()) and rec['state']==digest(path) and rec['png']==digest(png)
            and (mode is None or mode==rec['trace']['mode']), 'Changed ordinary terminal capture')
    return rec


@torch.inference_mode()
def smoke(row,spec):
    done=OUT/'smoke.json'
    if done.exists():
        proof=read(done)
        require(proof['protocol']==digest(OUT/'protocol.json') and proof['stock_row']==digest(paths(row)[2]) and
                proof['positive_png']==digest(OUT/'smoke_positive.png') and all(proof['positive_trace']['exact'].values()),
                'Unbound previous native smoke')
        return
    cap.midpoint.prepare_device()
    cap.head.panels.embeddings([row],encode=False)
    pipe=public_pipeline()
    w=probe.native_weights()
    base,positive=weights()
    rec=capture(pipe,row,spec,w,base.to('cuda'),None)
    mode=rec['trace']['mode']
    resident=alternate(pipe,positive)
    stock=pipe.transformer.transformer_blocks[0]
    pipe.transformer.transformer_blocks[0]=resident
    try:
        im,s,trace=probe.observe(pipe,resident.alternate,row,spec,w,positive.to('cuda'),mode)
        unchanged=probe.point_output(s,w,base.to('cuda'))
        changed=probe.point_output(s,w,positive.to('cuda'))
        differing=int((unchanged!=changed).sum())
        require(resident.calls==20 and differing>0,'Intervention did not change real FF output words')
        p=OUT/'smoke_positive.png'
        cap.atomic_save_png(im,p)
        store_result(OUT/'smoke.json',dict(protocol=digest(OUT/'protocol.json'),stock_row=digest(paths(row)[2]),mode=mode,
                    positive_trace=trace,positive_png=digest(p),positive_same_state_changed_ff_words=differing,
                    positive_same_state_ff_delta_rms=float((unchanged.float()-changed.float()).square().mean().sqrt())))
    finally:
        pipe.transformer.transformer_blocks[0]=stock


def endpoint(pipe,row,spec,w,up,name,mode,sha):
    state,_,stock=paths(row)
    p=LOCAL/name/(row['filename']+'.png')
    m=OUT/name/(row['filename']+'.json')
    src=dict(protocol=digest(OUT/'protocol.json'),stock=digest(stock),weight=sha,id=row['id'])
    if not m.exists():
        rec=read(stock)
        require(rec['state']==digest(state),'Changed saved physical terminal state')
        saved=load_file(str(state),device='cuda')
        _,_,_,z,im=probe.suffix(pipe,saved,w,up,mode,spec)
        p.parent.mkdir(parents=True,exist_ok=True)
        cap.atomic_save_png(im,p)
        m.parent.mkdir(parents=True,exist_ok=True)
        store_result(m,dict(**src,png=digest(p),latent=cap.tensor_hash(z)))
    r=read(m)
    require(all(r[k]==v for k,v in src.items()) and r['png']==digest(p),'Changed native UP endpoint')
    return p


@torch.inference_mode()
def train(rows,spec):
    sm=read(OUT/'smoke.json')
    require(sm['protocol']==digest(OUT/'protocol.json') and sm['stock_row']==digest(paths(rows[0])[2])
            and sm['positive_png']==digest(OUT/'smoke_positive.png'), 'Incomplete dual native smoke')
    cap.midpoint.prepare_device()
    cap.head.panels.embeddings(rows,encode=False)
    pipe=public_pipeline()
    w=probe.native_weights()
    base,positive=weights()
    ups={k:physical(base,positive,g).to('cuda') for k,g in ARMS.items()}
    hashes={k:cap.tensor_hash(x) for k,x in ups.items()}
    mode=sm['mode']
    images={k:[] for k in ARMS}
    for i,r in enumerate(rows):
        capture(pipe,r,spec,w,ups['stock'],mode)
        images['stock'].append(paths(r)[1])
        for name in ('negative','positive'):
            images[name].append(endpoint(pipe,r,spec,w,ups[name],name,mode,hashes[name]))
        if (i+1)%10==0:
            print('Exact shared-prefix native FF images',i+1,'/',len(rows),flush=True)
    bank={};scores={};ref=None
    def score(name):
        nonlocal ref
        x,y,s=cap.score_paths(rows,images[name])
        require(ref is None or np.array_equal(ref,y),'Changed matched JPEG features')
        ref=y
        bank[name]=x;scores[name]=s
    for name in ARMS:
        score(name)
    fit=vertex(scores)
    value=fit['gain']
    vst=physical(base,positive,value) if value is not None else None
    unique=vst is not None and cap.tensor_hash(vst) not in hashes.values()
    store_result(OUT/'stencil.json',dict(protocol=sm['protocol'],smoke=digest(OUT/'smoke.json'),scores=dict(scores),
                    images={k:[digest(p) for p in ps] for k,ps in images.items()},**fit,vertex_distinct=unique))
    gains=dict(ARMS)
    if unique:
        name='vertex'
        h=cap.tensor_hash(vst)
        up=vst.to('cuda')
        images[name]=[endpoint(pipe,r,spec,w,up,name,mode,h) for r in rows]
        score(name)
        gains[name]=value
    selected=min(scores,key=scores.get)
    stored=physical(base,positive,gains[selected])
    out=OUT/'selected_up.safetensors'
    if not out.exists():
        cap._save_tensors(out,{KEY:stored})
    require(torch.equal(load_file(str(out))[KEY],stored),'Different selected physical weight')
    archive=OUT/'selection_features.npz'
    opt.save_bank(archive,ids=np.asarray([r['id'] for r in rows]),reference=ref,**bank)
    store_result(OUT/'selection.json',dict(protocol=sm['protocol'],stencil=digest(OUT/'stencil.json'),scores=scores,
        gains=gains,winner=selected,selected=digest(out),features=digest(archive),pngs={k:[digest(p) for p in ps] for k,ps in images.items()}))
    print('Physical FF image FID120',scores,'winner',selected,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('register','smoke','train','confirm'))
    stage=p.parse_args().stage
    with lock():
        rows,hold,spec=protocol()
        if stage=='register':
            print('Registered',digest(OUT/'protocol.json'))
        elif stage=='smoke':
            smoke(rows[0],spec)
        elif stage=='train':
            train(rows,spec)
        else:
            from sana_ff_up_confirm import confirm
            confirm(hold)
