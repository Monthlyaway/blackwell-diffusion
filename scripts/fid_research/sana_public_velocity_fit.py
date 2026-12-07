"""Fit and physically fold two CFG-guided velocity regressions into SANA's existing BF16 output head."""
import argparse
from collections import defaultdict
import fcntl
import json
import math
import os
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn import functional as F
import torch

from sana_public_channel_scale_pack import save_exact
import sana_public_velocity_capture as cap

ROOT, OUT = cap.fold.ROOT, cap.OUT/'fit'
require, read, digest, freeze = cap.require, cap.read, cap.digest, cap.freeze
FAMILIES = ('diagonal','full')
DESIGN = 'a603b3c40ff4a330501df2a844d2c3f0a5364222f3b48956b1749f34f2af6fda'
GUIDANCE, RIDGE = 4.5, 0.01


def guided(x):
    require(x.ndim >= 3 and x.shape[1] == 2, 'Expected paired CFG branches')
    u,c = x[:,0].float(),x[:,1].float()
    return u + GUIDANCE*(c-u)


def fit_affine(x, y, family, ridge=RIDGE):
    """Rows are samples; return A,b with yhat=x@A.T+b and an unpenalized intercept."""
    require(x.ndim == 2 and x.shape == y.shape and x.shape[0] >= 2 and math.isfinite(ridge)
            and ridge > 0 and family in FAMILIES, 'Unexpected fit dimensions, family or ridge')
    x,y = x.double(),y.double()
    xm,ym = x.mean(0),y.mean(0)
    center = x-xm
    centered_error = (y-ym)-center
    sxx = center.T@center / len(x)
    sxe = center.T@centered_error / len(x)
    lam = ridge*sxx.diag().mean()
    require(lam>0 and lam.isfinite(), 'Degenerate guided covariance')
    eye = torch.eye(x.shape[1],dtype=torch.float64)
    d = torch.diag(sxe.diag()/(sxx.diag()+lam)) if family=='diagonal' else torch.linalg.solve(sxx+lam*eye,sxe).T
    A = eye+d
    b = ym-A@xm
    require(A.isfinite().all() and b.isfinite().all(),'Nonfinite affine head fit')
    return A,b


def round_bf16(x):
    """Round FP64 to nearest-even BF16 directly, including values adjacent to FP32 ties."""
    x=x.double()
    require(x.isfinite().all(),'Nonfinite folded head')
    step=(torch.frexp(x.abs()).exponent-8).clamp_min(-133)
    rounded=torch.ldexp(torch.ldexp(x,-step).round(),step).bfloat16()
    require(rounded.isfinite().all(),'BF16 overflow')
    return rounded.contiguous()


def fold_head(stock,A,b,gain=1.):
    w,bias=stock['weight'],stock['bias']
    require(set(stock)=={'weight','bias'} and w.dtype==bias.dtype==torch.bfloat16 and w.ndim==2
            and bias.shape==b.shape==(w.shape[0],) and A.shape==(w.shape[0],w.shape[0]) and math.isfinite(gain)
            and all(t.isfinite().all() for t in (w,bias,A,b)),'Invalid stock BF16 head or affine correction')
    if gain==0:
        return {k:v.clone() for k,v in stock.items()}
    eye=torch.eye(len(b),dtype=torch.double)
    a=eye+(A.double()-eye)*gain
    return {'weight':round_bf16(a@w.double()),'bias':round_bf16(a@bias.double()+gain*b.double())}


def field_rows(tensor):
    """Unpatchifier with p=1: NCHW -> CFG branch, H-major/W-minor tokens, output channels."""
    require(tensor.ndim==5 and tensor.shape[1]==2,'Unexpected packed spatial velocity layout')
    return tensor.permute(0,1,3,4,2).flatten(2,3)


def sources():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and digest(OUT/'design.json')==DESIGN,
            'Run CPU-only with the registered head-fit protocol')
    # Existing registration and authoritative public release, current stock binary and local teacher.
    rows,spec=cap.prepare()
    run=digest(cap.OUT/'design.json')
    path=cap.OUT/'capture.json'
    done=read(path)
    headfile=cap.OUT/'stock_head.safetensors'
    require(spec['settings']==dict(resolution=1024,steps=20,guidance=GUIDANCE,batch_size=1)
            and done['status']=='measured' and done['prompt_count']==len(rows)==16 and done['steps']==20
            and done['design_sha256']==run and done['stock_head_sha256']==digest(headfile)
            and [r['id'] for r in rows]==spec['fit']+spec['heldout'] and len(spec['fit'])==len(spec['heldout'])==8,
            'Invalid completion, rows, generation settings or captured stock head')
    config=read(cap.BF16/'config.json')
    require(config['patch_size']==1 and config['in_channels']==config['out_channels']==32,
            'Unpatchifier or learned-sigma configuration changed')
    stock=load_file(headfile,device='cpu')
    with safe_open(cap.BF16/'diffusion_pytorch_model.bf16.safetensors',framework='pt',device='cpu') as teacher, safe_open(
            cap.stock.release.MODELDIR/'unquantized_layers.safetensors',framework='pt',device='cpu') as public:
        require(set(stock)=={'weight','bias'} and stock['weight'].shape==(32,2240) and stock['bias'].shape==(32,)
                and all(v.dtype==torch.bfloat16 and torch.equal(v,teacher.get_tensor('proj_out.'+k))
                    and torch.equal(v,public.get_tensor('proj_out.'+k).bfloat16()) for k,v in stock.items()),'Stock head is not identical to the paired real heads')
    recs=[]
    for row in rows:
        p=cap.OUT/'captures'/(row['filename']+'.json')
        r=read(p)
        file=cap.CACHE/(row['filename']+'.safetensors')
        require((r['run'],r['id'],r['seed'],r['file'])==(run,row['id'],row['seed'],str(file.relative_to(ROOT)))
                and r['sha256']==digest(file) and len(bytes.fromhex(r['rgb_sha256']))==32,'Changed capture row '+row['id'])
        recs.append(digest(p))
    require(recs==done['ordered_receipts'],'Wrong archived capture order')
    return rows,stock,dict(capture_sha256=digest(path),run=run,stock_head_sha256=done['stock_head_sha256'],
              ordered_receipts=recs,public=spec['public'],teacher=spec['teacher'],fit=spec['fit'],heldout=spec['heldout'],
              fit_protocol=DESIGN,driver_sha256=digest(Path(__file__)),wheel=spec['wheel'])


def load_row(row,bind):
    path=cap.CACHE/(row['filename']+'.safetensors')
    with safe_open(path,framework='pt',device='cpu') as f:
        require(f.metadata()=={'run':bind['run'],'id':row['id'],'seed':str(row['seed'])},'Capture tensor metadata differs')
        data={k:f.get_tensor(k) for k in f.keys()}
    shapes={'native':(20,2,32,32,32),'native_repeat':(20,2,32,32,32),'teacher':(20,2,32,32,32),
            'latent':(20,32,32,32),'head_input':(20,2,16,2240),'timestep':(20,2),'spatial_positions':(16,)}
    require(set(shapes)==set(data) and all(t.shape==shapes[k] and t.isfinite().all() for k,t in data.items())
            and all(data[k].dtype==torch.bfloat16 for k in ('native','native_repeat','teacher','head_input','latent')),
            'Unexpected shape, dtype or nonfinite trajectory')
    expected=torch.randperm(1024,generator=torch.Generator().manual_seed(row['seed']))[:16].sort().values
    require(data['spatial_positions'].dtype==torch.int64 and torch.equal(data['spatial_positions'],expected),
            'Wrong deterministic native head spatial sampling')
    gate=read(cap.stock.OUT/'bias_gate_audit.json')
    t=data['timestep']
    require(torch.equal(t[:,0],t[:,1]) and t[:,0].double().tolist()==[x*gate['timestep_scale'] for x in gate['ts']],
            'Repeated or incompatible solver steps')
    return data


def params(rows,bind,stock):
    # This function receives the fit rows only. Hash the physical maps before opening any holdout tensors.
    require([r['id'] for r in rows]==bind['fit'],'Wrong head training split')
    xs,ys=[],[]
    for row in rows:
        data=load_row(row,bind)
        xs.append(guided(field_rows(data['native'])).reshape(-1,32))
        ys.append(guided(field_rows(data['teacher'])).reshape(-1,32))
    x,y=torch.cat(xs),torch.cat(ys)
    avg_var=x.double().var(0,correction=0).mean().item()
    reg={'fit_n_rows':len(x),'fit_rows':bind['fit'],'ridge_fraction':RIDGE,'ridge_value':RIDGE*avg_var,
         'capture':bind['capture_sha256'],'stock_head':bind['stock_head_sha256'],'families':{}}
    result={'identity':(torch.eye(32,dtype=torch.float64),torch.zeros(32,dtype=torch.float64))}
    heads={'identity':stock}
    for family in FAMILIES:
        a,b=fit_affine(x,y,family)
        result[family]=(a,b)
        head=fold_head(stock,a,b)
        heads[family]=head
        aff=OUT/(family+'_affine.safetensors')
        pw=OUT/(family+'_head.safetensors')
        ids=dict(affine=save_exact(aff,{'A':a,'b':b}),head=save_exact(pw,head))
        update=a-torch.eye(32,dtype=torch.double)
        off=update-torch.diag(update.diag())
        reg['families'][family]=dict(**ids,change_weight_words=int((head['weight']!=stock['weight']).sum()),
            change_bias_words=int((head['bias']!=stock['bias']).sum()),residual_matrix_frobenius=update.norm().item(),
            offdiagonal_frobenius=off.norm().item(),intercept_rms=b.square().mean().sqrt().item())
    freeze(OUT/'weights.json',reg)
    return result,heads


def branch_views(x):
    u,c=x[:,0],x[:,1]
    return dict(guided=guided(x),uncond=u,cond=c,difference=c.float()-u.float())


def summarize(records):
    summaries={}
    for k,values in records.items():
        z=torch.stack(values)
        summaries[k]=dict(mse=z.mean().item(),rms=z.mean().sqrt().item(),
                          prompt_mse=z.mean(1).tolist(),step_mse=z.mean(0).tolist(),prompt_step_mse=z.tolist())
    return summaries


def heldout(rows,bind,affines,heads):
    require([r['id'] for r in rows]==bind['heldout'],'Wrong head validation split')
    terms=defaultdict(list)
    arithmetic=[]
    def record(key,x,y):
        xv,yv=branch_views(x),branch_views(y)
        for view in xv:
            err=(xv[view].double()-yv[view].double()).square().mean((1,2))
            terms[key+'/'+view].append(err)
    for row in rows:
        data=load_row(row,bind)
        ix=data['spatial_positions']
        native,other,target=[field_rows(data[k]) for k in ('native','native_repeat','teacher')]
        record('full/stock_to_teacher',native,target)
        record('full/repeat_to_teacher',other,target)
        record('full/native_repeat_difference',other,native)
        record('full/target_energy',target,torch.zeros_like(target))
        sn,st,sr=[z[:,:,ix,:] for z in (native,target,other)]
        record('sample/stock_to_teacher',sn,st)
        record('sample/native_repeat_difference',sr,sn)
        hidden=data['head_input']
        stock=heads['identity']
        cpu=F.linear(hidden,stock['weight'],stock['bias'])
        exact=round_bf16(F.linear(hidden.double(),stock['weight'].double(),stock['bias'].double()))
        record('sample/cpu_stock_to_teacher',cpu,st)
        record('sample/cpu_stock_to_gpu_stock',cpu,sn)
        record('sample/fp64_dot_rounded_to_gpu_stock',exact,sn)
        record('sample/cpu_stock_wrong_spatial_order',cpu,sn.flip(2))
        err=(cpu.double()-sn.double())
        require(err.square().mean()<1e-4*sn.double().square().mean() and
                err.square().mean()<.001*(cpu.double()-sn.flip(2).double()).square().mean(),'Captured head does not reproduce the native output layout')
        arithmetic.append(dict(id=row['id'],bf16_cpu_different_words=int((cpu!=sn).sum()),
            fp64_rounded_different_words=int((exact!=sn).sum()),total_words=sn.numel(),max_abs=err.abs().max().item(),
            fp64_rounded_max_abs=(exact.double()-sn.double()).abs().max().item()))
        for name in FAMILIES:
            A,b=affines[name]
            physical=heads[name]
            # Full field does not contain native hidden activations at the remaining 1008 sites.
            predicted=native.double()@A.T+b
            pred=round_bf16(predicted)
            repetition=round_bf16(other.double()@A.T+b)
            record('full/'+name+'_analytic_to_teacher',predicted,target)
            record('full/'+name+'_rounded_to_teacher',pred,target)
            record('full/'+name+'_rounded_move',pred,native)
            record('full/'+name+'_repeat_rounded_to_teacher',repetition,target)
            record('full/'+name+'_repeat_difference',repetition,pred)
            ref=pred[:,:,ix]
            cpu_fitted=F.linear(hidden,physical['weight'],physical['bias'])
            record('sample/'+name+'_physical_to_teacher',cpu_fitted,st)
            record('sample/'+name+'_physical_move',cpu_fitted,cpu)
            record('sample/'+name+'_rounded_to_teacher',ref,st)
            record('sample/'+name+'_physical_to_rounded',cpu_fitted,ref)
            record('sample/'+name+'_physical_to_analytic',cpu_fitted,predicted[:,:,ix])
    return summarize(terms),arithmetic


def comparisons(terms):
    out={}
    for scope,typ in [('full','rounded'),('sample','physical')]:
        for view in ('guided','uncond','cond','difference'):
            def get(metric):
                return terms[scope+'/'+metric+'/'+view]
            stock=get(('cpu_stock' if typ=='physical' else 'stock')+'_to_teacher')
            floor=get('native_repeat_difference')['mse']
            results={}
            for name in FAMILIES:
                current=get(name+'_'+typ+'_to_teacher')
                move=get(name+'_'+typ+'_move')['mse']
                c,s=np.asarray(current['prompt_step_mse']),np.asarray(stock['prompt_step_mse'])
                results[name]=dict(fraction_of_stock_mse=current['mse']/stock['mse'],
                    removed_stock_error_share=1-current['mse']/stock['mse'],movement_rms=math.sqrt(move),
                    movement_over_repeat_rms=math.sqrt(move/floor) if floor>0 else None,repeat_rms=math.sqrt(floor),
                    improved_prompts=int((c.mean(1)<s.mean(1)).sum()),improved_steps=int((c.mean(0)<s.mean(0)).sum()))
            results['extra_removed_stock_error_share_full_over_diagonal']=(
                    results['full']['removed_stock_error_share']-results['diagonal']['removed_stock_error_share'])
            out[scope+'/'+view]=results
    return out


def execute(check):
    if check:
        require((OUT/'result.json').is_file(),'Missing completed fit before replay')
    rows,stock,binding=sources()
    freeze(OUT/'binding.json',binding)
    affines,heads=params(rows[:8],binding,stock)
    terms,arithmetic=heldout(rows[8:],binding,affines,heads)
    result=dict(status='measured_cpu_same_input',binding_sha256=digest(OUT/'binding.json'),weights_sha256=digest(OUT/'weights.json'),
                comparisons=comparisons(terms),physical_identity=arithmetic,measures=terms,
                full_spatial_positions=1024,physical_spatial_positions=16,timestep_order=read(cap.stock.OUT/'bias_gate_audit.json')['ts'])
    freeze(OUT/'result.json',result)
    print(json.dumps(result['comparisons']['full/guided']),flush=True)
    print(json.dumps(result['comparisons']['sample/guided']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with (OUT/'.fit.lock').open('a+b') as lock, torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        execute(args.check)
