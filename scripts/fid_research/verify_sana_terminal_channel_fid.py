"""Read-only CPU replay of terminal channel coefficients, PNG features, FD scores and choices."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from blackwell_quant.evaluation import ImageEvaluator
from pixart_fid_cotangent import fid_cotangent
from sana_budget_fid_math import FixedReference
import sana_terminal_blend as scalar
from sana_terminal_blend_register import ROOT, SOURCE, read, require, sha

PARENT = scalar.OUT
OUT = PARENT.parent/'terminal_channel_fid_v1'
CACHE = ROOT/'artifacts/calibration/sana_terminal_channel_fid_v1'
RADII = {'channel_0.25':.25, 'channel_0.5':.5}
FIT_ORDER = ('stock','scalar',*RADII)
RUNS = ('native','native_repeat')


def array_hash(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def same_scores(measured, reported):
    require(measured.keys()==reported.keys(), 'Different score keys')
    error=max(abs(v-reported[k]) for k,v in measured.items())
    require(all(np.isfinite(v) and np.isfinite(reported[k]) for k,v in measured.items()) and error<1e-7,
            'Different image FD, contrast or linearized change')
    return error


def choices(scores):
    require(set(scores)==set(FIT_ORDER) and all(np.isfinite(scores[k]) for k in FIT_ORDER), 'Incomplete training scores')
    return min(FIT_ORDER,key=scores.__getitem__),min(RADII,key=scores.__getitem__)


def check_sources():
    binding = read(OUT/'binding.json')
    required = [OUT/'protocol.json', PARENT/'design.json', PARENT/'feature_verification.json', PARENT/'fit.json',
                SOURCE/'scoring_inputs.json', SOURCE/'render.json', Path(__file__).with_name('sana_terminal_channel_fid.py')]
    require(all(str(p.relative_to(ROOT)) in binding for p in required) and all(sha(ROOT/p)==h for p,h in binding.items()),
            'Changed study binding or missing source')
    scalar_ver = read(PARENT/'feature_verification.json')
    require(scalar_ver['feature_archive']==sha(PARENT/'features.npz') and scalar_ver['source']==sha(PARENT/'result.json')
            and scalar_ver['fitted']==sha(PARENT/'fit.json') and read(PARENT/'fit.json')['image_coefficient']==-.5,
            'Changed archived scalar controls')
    spec = read(PARENT/'design.json')['design']
    protocol = read(OUT/'protocol.json')
    require(ROOT/protocol['split_source']==PARENT/'design.json' and ROOT/protocol['parent_features']==PARENT/'features.npz'
            and len(spec['fit'])==len(spec['heldout'])==8 and len(set(spec['fit']+spec['heldout']))==16,
            'Different parent populations or scalar features')
    # The forward uses every weighted operator and cast from the scalar production decoder/scorer.
    prior = read(SOURCE/'design.json')
    require(all(sha(ROOT/k)==v for k,v in prior['software'].items()) and prior['cpu']==torch.backends.cpu.get_cpu_capability()
            and prior['torch']==torch.__version__, 'Different physical source decoder or scorer')
    return spec,sha(OUT/'binding.json')


def recover_gradient(design, binding, fit, train_cot, strict_hash):
    grad = read(OUT/'gradient.json')
    require(sha(OUT/'gradient.json')==fit['gradient_sha256'] and grad['binding']==fit['binding']==binding,
            'Changed gradient or fit source')
    per = np.asarray(grad['per_prompt'],dtype=np.float64)
    require(per.shape==(8,32) and np.isfinite(per).all() and np.all(np.linalg.norm(per,axis=1)>0)
            and [d['id'] for d in grad['diagnostics']]==design['fit'], 'Malformed or misordered calibration gradients')
    by_id = {r['id']:r for r in read(ROOT/'artifacts/data/calibration.json')}
    cot_hash_matches=0
    for i,d in enumerate(grad['diagnostics']):
        checkpoint=read(CACHE/'gradients'/(by_id[d['id']]['filename']+'.json'))
        h=checkpoint['cotangent_sha256']
        require(checkpoint['id']==d['id'] and checkpoint['binding']==binding and checkpoint['diagnostic']==d
                and np.array_equal(checkpoint['gradient'],per[i]) and len(bytes.fromhex(h))==32,
                'Different cached row VJP or diagnostics')
        cot_hash_matches+=int(h==array_hash(train_cot[i]))
        old = read(SOURCE/'rows'/(by_id[d['id']]['filename']+'.json'))
        require(d['rgb_sha256']==old['png_sha256']['stock'] and np.isfinite(d['cpu_gpu_feature_max_abs'])
                and 0<=d['cpu_gpu_feature_relative_l2']<=1e-4, 'Invalid surrogate forward diagnostic')
    require(not strict_hash or cot_hash_matches==len(per), 'Feature cotangent bytes differ; use the original BLAS thread count and environment')
    g = per.sum(axis=0)
    require(np.array_equal(g,grad['gradient']) and float(np.mean(np.sign(per[:4].sum(0))==np.sign(per[4:].sum(0))))
            ==grad['halves_sign_agreement'], 'Incorrect pooled gradient or split-half agreement')
    gains={a:-r*np.sign(g) for a,r in RADII.items()}
    require(set(gains)==set(fit['gains']) and all(np.array_equal(v,fit['gains'][a]) for a,v in gains.items()), 'Nonregistered channel box step')
    linear = {a:float(g@v) for a,v in gains.items()} | {'scalar':float(-.5*g.sum())}
    same_scores(linear,fit['linearized_changes'])
    return gains,g,grad['base'],cot_hash_matches


def scalar_feature_key(split,run,arm):
    if split=='fit':
        return 'fit_native_'+('stock' if arm=='stock' else 'grid_-0.5')
    return 'heldout_'+run+'_'+('stock' if arm=='stock' else 'image_fd')


def control_receipts(split,run,arm):
    if split=='fit':
        return read(PARENT/'fit.json')['fit']['rows']['stock' if arm=='stock' else 'grid_-0.5']
    return read(PARENT/'result.json')['image'][run]['rows']['stock' if arm=='stock' else 'image_fd']


def native_state(index,row,data,run):
    marker=SOURCE/'rows'/(row['filename']+'.json')
    require(sha(marker)==read(SOURCE/'render.json')['row_sha256'][index], 'Changed recorded row')
    prior=read(marker)
    require((prior['id'],prior['seed'])==(row['id'],row['seed']), 'Different native row')
    x,scheduler=scalar.render.prefix(data,row['seed'],prior['prefix'])
    raw=data[run][-2:].float()
    velocity=raw[:,0]+4.5*(raw[:,1]-raw[:,0])
    control='stock' if run=='native' else 'repeat'
    require(array_hash(velocity[-1].numpy())==prior['flow'][control], 'Different captured realization')
    return x,scheduler,velocity


def checked_row(arm,coef,state,row,rec,path,require_origin,binding,split,run,scorer):
    x,scheduler,v = state
    gain = np.asarray(coef,np.float32)
    blended = v[1]+torch.from_numpy(gain).view(32,1,1)*(v[0]-v[1])
    z=deepcopy(scheduler).step(blended.unsqueeze(0),scheduler.timesteps[-1],x,return_dict=False)[0][0]
    torch.testing.assert_close(z,x[0]-float(scheduler.sigmas[-2])*blended,atol=2e-6,rtol=1e-6)
    latent=array_hash(z.numpy())
    require((rec['id'],rec['seed'])==(row['id'],row['seed']), 'Mismatched candidate row or seed')
    if require_origin:
        expect=CACHE/split/run/arm/(row['filename']+'.png')
        require(path==expect and read(path.with_suffix('.json'))==rec and rec['gain_sha256']==array_hash(gain)
                and rec['binding']==binding and rec['latent_sha256']==latent, 'Changed per-channel latent, coefficient or receipt')
    else:
        require(rec['generation']==run and rec['coefficient']==float(gain[0]) and rec['latent']==latent
                and rec['flow']==array_hash(blended.numpy()), 'Different scalar control latent or velocity')
    with Image.open(path) as im:
        require(im.format=='PNG' and im.mode=='RGB' and im.size==(1024,1024), 'Invalid 1024px RGB PNG')
    require(sha(path)==rec['png_sha256'], 'Candidate PNG differs from actual measurement')
    feature=scorer.fid_features([path])[0]
    require(feature.shape==(2048,) and feature.dtype==np.float32 and array_hash(feature)==rec['feature_sha256'],
            'Re-extracted clean feature differs')
    return feature


def score_images(rows,run,split,arms,sources,gains,archive,controls,scorer,binding,anchor,reference):
    indices=np.arange(len(anchor)+len(rows))
    scores={}
    states=[native_state(i,row,data,run) for i,row,data in rows]
    for arm in arms:
        is_new=arm in gains
        coefs=gains[arm] if is_new else np.full(32,0. if arm=='stock' else -.5)
        entries=sources[arm] if is_new else control_receipts(split,run,arm)
        require([rec['id'] for rec in entries]==[r['id'] for _,r,_ in rows],'Reordered generated panel')
        matrix=[]
        for (_,row,_),rec,state in zip(rows,entries,states,strict=True):
            path=ROOT/rec['file' if is_new else 'image']
            matrix.append(checked_row(arm,coefs,state,row,rec,path,is_new,binding,split,run,scorer))
        matrix=np.stack(matrix)
        key=arm if split=='fit' else run+'_'+arm
        require(np.array_equal(matrix,archive[key]), 'Changed feature archive for '+key)
        if not is_new:
            require(np.array_equal(matrix,controls[scalar_feature_key(split,run,arm)]), 'Control differs from the pinned scalar source')
        # This uses the symmetric sample-space covariance Gram eigenvalues. The driver uses cross-factor SVD.
        scores[arm]=reference.bind(np.concatenate([anchor,matrix])).fid(indices)
    return scores


def verify(stage, strict_hash=False):
    design,binding=check_sources()
    fit=read(OUT/'fit.json')
    require(sha(OUT/'fit_features.npz')==fit['features_sha256'] and set(fit['images'])==set(RADII),'Invalid fit feature or candidate identity')
    anchor,real=scalar.reference_banks()
    require(anchor.shape==(400,2048) and real.shape==(2500,2048),'Different FD context')
    ref=FixedReference(real)
    scorer=ImageEvaluator(device='cpu',batch_size=1)
    with np.load(PARENT/'features.npz',allow_pickle=False) as arrays:
        stock=arrays['fit_native_stock'].astype(np.float64)
        direction=arrays['fit_native_grid_-0.5'].astype(np.float64)-stock
    direction/=np.linalg.norm(direction)
    _,cot=fid_cotangent(np.concatenate([anchor,stock]),real)
    central=[]
    for step in (-.001,.001):
        mixed=np.concatenate([anchor,stock+step*direction])
        central.append(ref.bind(mixed).fid(np.arange(len(mixed))))
    directional_error=abs((central[1]-central[0])/.002-float(np.vdot(cot[-8:],direction)))
    require(directional_error<2e-7,'Invalid anchored feature cotangent along a real image displacement')
    gains,g,base,cot_hash_matches=recover_gradient(design,binding,fit,cot[-8:],strict_hash)
    with np.load(PARENT/'features.npz',allow_pickle=False) as controls, np.load(OUT/'fit_features.npz',allow_pickle=False) as archive:
        require(set(archive.files)==set(FIT_ORDER)|{'ids'} and archive['ids'].tolist()==controls['fit_ids'].tolist()==design['fit'], 'Invalid training archive')
        train=score_images(scalar.load_split(design,'fit'),'native','fit',FIT_ORDER,fit['images'],gains,archive,controls,scorer,binding,anchor,ref)
    err=same_scores(train,fit['scores'])
    err=max(err,same_scores({k:v-train['stock'] for k,v in train.items()},fit['actual_minus_stock']))
    require(abs(train['stock']-base)<1e-7, 'Original FD at stock differs')
    selected,best=choices(train)
    require((selected,best)==(fit['selected'],fit['best_channel']), 'Different training choices')
    summary=dict(fit_sha256=sha(OUT/'fit.json'),fit=train,selected=selected,best_channel=best,
                 channel_gradient_sign_counts=dict(positive=int(sum(g>0)),negative=int(sum(g<0)),zero=int(sum(g==0))),
                 verified_fit_pngs=8*len(FIT_ORDER),max_abs_score_error=err,
                 feature_directional_derivative_error=directional_error,exact_feature_cotangent_hashes=cot_hash_matches)
    if stage=='fit':
        return summary
    result=read(OUT/'result.json')
    require(result['features_sha256']==sha(OUT/'heldout_features.npz') and result['fit_sha256']==sha(OUT/'fit.json') and
            (selected,best)==(result['selection'],result['best_channel']) and set(result['arms'])==set(RUNS),'Invalid heldout control binding')
    held={}
    arms=('stock','scalar',best)
    with np.load(PARENT/'features.npz',allow_pickle=False) as controls, np.load(OUT/'heldout_features.npz',allow_pickle=False) as archive:
        require(set(archive.files)=={r+'_'+a for r in RUNS for a in arms}|{'ids'} and
                archive['ids'].tolist()==controls['heldout_ids'].tolist()==design['heldout'],'Invalid held-out archive')
        rows=scalar.load_split(design,'heldout')
        for run in RUNS:
            receipt=result['arms'][run]
            require(set(receipt['images'])=={best},'Heldout evaluated a different channel radius')
            scores=score_images(rows,run,'heldout',arms,receipt['images'],gains,archive,controls,scorer,binding,anchor,ref)
            deltas=dict(selected_minus_stock=scores[selected]-scores['stock'],channel_minus_stock=scores[best]-scores['stock'],
                        channel_minus_scalar=scores[best]-scores['scalar'])
            err=max(err,same_scores(scores,receipt['scores']),same_scores(deltas,{k:receipt[k] for k in deltas}))
            held[run]=dict(scores=scores,**deltas)
    summary.update(max_abs_score_error=err,result_sha256=sha(OUT/'result.json'),heldout=held,
                   verified_holdout_pngs=8*len(RUNS)*len(arms),new_channel_pngs=32,
                   gradient_audit='Reconciled eight recorded per-prompt VJPs, their sum and box steps. Decoder adjoints were checked separately on synthetic inputs.')
    return summary


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',nargs='?',default='all',choices=('fit','all'))
    cli.add_argument('--exact-cotangent',action='store_true',help='Require bitwise matching feature cotangent SHA-256 (original BLAS team size).')
    args=cli.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'Run with CUDA_VISIBLE_DEVICES empty')
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        print(json.dumps(verify(args.stage,args.exact_cotangent),indent=2,allow_nan=False))
