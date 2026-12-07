"""Fit a diagonal SANA flow head with marginal Gaussian Fréchet supervision and evaluate full covariance FD."""
import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from scipy.optimize import minimize
import torch
from torch.nn import functional as F

import sana_public_velocity_fit as ls

OUT=ls.ROOT/'results/sana/public_velocity_fd_v1'
DESIGN='f30c3c575fe4cd1848537869ad51510f4f343f2e0c65005f8f66cdbddd27fbe5'
LS_RESULT='e1998357ce309d3db487401bb92ce5103498f33dd6792437ba853204431b257f'
read,digest,require,freeze=ls.read,ls.digest,ls.require,ls.freeze


def fit_marginal(x,y,ridge=0.01):
    """x,y are [time, sample, channel]. Use population SD and the same pooled variance scale as LS."""
    x,y=np.asarray(x,dtype=np.float64),np.asarray(y,dtype=np.float64)
    require(x.ndim==3 and x.shape==y.shape and min(x.shape)>0 and x.shape[1]>=2 and
            np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(ridge) and ridge>=0, 'Invalid training rows or ridge')
    mx,my=x.mean(1),y.mean(1)
    sx,sy=x.std(1,ddof=0),y.std(1,ddof=0)
    um,vm=mx.mean(0),my.mean(0)
    dx,dy=mx-um,my-vm
    denom=(dx*dx+sx*sx).mean(0)
    lam=ridge*denom.mean()
    num=(dx*dy+sx*sy).mean(0)
    raw=np.divide(num+lam,denom+lam,out=np.ones_like(num),where=denom+lam>0)
    a=np.maximum(raw, float(torch.finfo(torch.bfloat16).tiny))
    b=vm-a*um
    return a,b,float(lam)


def marginal_loss(mx,my,sx,sy,a,b,lam):
    """Channel-normalized equal-step objective, including the normalized identity penalty."""
    mean=np.square(mx*a+b-my).mean()
    sd=np.square(sx*a-sy).mean()
    penalty=lam*np.square(a-1).mean()
    return dict(mean=float(mean),sd=float(sd),unregularized=float(mean+sd),ridge=float(penalty),objective=float(mean+sd+penalty))


def covariance_root(cov):
    cov=np.asarray(cov,np.float64)
    require(cov.ndim==2 and cov.shape[0]==cov.shape[1] and cov.shape[0]>0 and np.isfinite(cov).all(),
            'Invalid covariance shape or values')
    tol=1e-10*max(1.,np.linalg.norm(cov,ord='fro'))
    require(np.max(np.abs(cov-cov.T))<=tol,'Asymmetric covariance')
    e,v=np.linalg.eigh((cov+cov.T)/2)
    require(e[0]>=-tol,'Indefinite covariance')
    return (v*np.sqrt(np.maximum(e,0.)))@v.T


def gaussian_fd(mx,cx,my,cy):
    """Mean distance and Bures term normalized by channel count, using population covariances."""
    mx,my=np.asarray(mx,np.float64),np.asarray(my,np.float64)
    require(mx.ndim==1 and mx.shape==my.shape and np.isfinite(mx).all() and np.isfinite(my).all()
            and np.shape(cx)==np.shape(cy)==(len(mx),len(mx)), 'Invalid Gaussian parameters')
    left,right=covariance_root(cx),covariance_root(cy)
    u,s,vh=np.linalg.svd(left.T@right,full_matrices=False)
    # Right orthogonal alignment gives a stable Bures-squared value near identical covariances.
    cov=np.square(left-right@(vh.T@u.T)).sum()/len(mx)
    trace=(np.trace(cx)+np.trace(cy)-2*s.sum())/len(mx)
    require(np.isclose(trace,cov,atol=3e-10*max(1.,np.trace(cx)/len(mx),np.trace(cy)/len(mx)),rtol=1e-9),
            'Procrustes and trace Bures disagree')
    mean=np.square(mx-my).mean()
    return dict(fd=float(mean+cov),mean=float(mean),covariance=float(cov))


def noise_decomposition(q0,q1,y):
    """Sums are averages per spatial coordinate/channel; preserve the signed cross term."""
    a=np.asarray(q0,dtype=np.float64)-y
    b=np.asarray(q1,dtype=np.float64)-y
    require(a.shape==b.shape and a.ndim>=2 and np.isfinite(a).all() and np.isfinite(b).all(),'Invalid repeat residuals')
    dims=tuple(range(1,a.ndim))
    squared=(np.square(a).mean(dims)+np.square(b).mean(dims))/2
    repeat=.5*np.square(a-b).mean(dims)
    cross=(a*b).mean(dims)
    require(np.allclose(squared,repeat+cross,atol=1e-12,rtol=1e-11),'Repeat noise identity failed')
    return squared,repeat,cross


def source():
    require(digest(OUT/'design.json')==DESIGN and digest(ls.OUT/'result.json')==LS_RESULT,'Changed registered comparison')
    rows,stock,binding=ls.sources()
    w=read(ls.OUT/'weights.json')
    require(read(ls.OUT/'binding.json')==binding and w['capture']==binding['capture_sha256']
            and read(ls.OUT/'result.json')['weights_sha256']==digest(ls.OUT/'weights.json')
            and digest(ls.OUT/'diagonal_head.safetensors')==w['families']['diagonal']['head']
            and digest(ls.OUT/'diagonal_affine.safetensors')==w['families']['diagonal']['affine'],'Changed physical paired-LS control')
    return rows,stock,binding,w


def train(rows,stock,binding,w):
    require([r['id'] for r in rows]==binding['fit'],'Heldout prompt in fit')
    raw=[ls.load_row(r,binding) for r in rows]
    x,y=[torch.cat([ls.guided(ls.field_rows(r[k])) for r in raw],1).double().numpy() for k in ('native','teacher')]
    del raw
    a,b,lam=fit_marginal(x,y,ls.RIDGE)
    require(np.isclose(lam,w['ridge_value'],atol=2e-14,rtol=1e-12),'Different regularizer from paired LS')
    aff=load_file(ls.OUT/'diagonal_affine.safetensors')
    ls_a,ls_b=aff['A'].diag().numpy(),aff['b'].numpy()
    xx=x.reshape(-1,x.shape[-1]); yy=y.reshape(xx.shape)
    centered_x=xx-xx.mean(0)
    recovered=1+np.mean(centered_x*((yy-yy.mean(0))-centered_x),axis=0)/(np.square(centered_x).mean(0)+lam)
    require(np.allclose(recovered,ls_a,atol=5e-13,rtol=5e-13) and
            np.allclose(yy.mean(0)-recovered*xx.mean(0),ls_b,atol=5e-13,rtol=5e-13),'Original pooled paired-LS optimum differs')
    mx,my=x.mean(1),y.mean(1); sx,sy=x.std(1),y.std(1)
    controls={'stock':(np.ones_like(a),np.zeros_like(b)),'ls':(ls_a,ls_b),'moment':(a,b)}
    objectives={k:marginal_loss(mx,my,sx,sy,aa,bb,lam) for k,(aa,bb) in controls.items()}
    # Independent finite-difference numerical optimizer acts on all slope and intercept coordinates in the source objective.
    def loss(theta):
        return marginal_loss(mx,my,sx,sy,theta[:len(a)],theta[len(a):],lam)['objective']
    opt=minimize(loss,np.r_[np.ones_like(a),np.zeros_like(b)],jac='3-point',method='L-BFGS-B',
                 bounds=[(1e-30,None)]*len(a)+[(None,None)]*len(b),options=dict(ftol=1e-15,gtol=1e-10,maxiter=1000))
    err=float(np.max(np.abs(opt.x-np.r_[a,b])))
    require(opt.success and err<2e-6 and abs(opt.fun-objectives['moment']['objective'])<1e-11,
            'Independent dense numerical optimum disagrees with the marginal fit')
    A=torch.diag(torch.from_numpy(a)); bt=torch.from_numpy(b)
    head=ls.fold_head(stock,A,bt)
    affine_sha=ls.save_exact(OUT/'moment_affine.safetensors',{'A':A,'b':bt})
    head_sha=ls.save_exact(OUT/'moment_head.safetensors',head)
    result=dict(capture=binding['capture_sha256'],design_sha256=DESIGN,fit_rows=binding['fit'],steps=x.shape[0],
                rows_per_step=x.shape[1],ridge_fraction=ls.RIDGE,ridge_value=lam,variance_divisor='N',population_centering='per step and channel',
                objectives=objectives,nonpositive_unconstrained_count=int(np.sum(a==float(torch.finfo(torch.bfloat16).tiny))),
                numerical_max_abs_parameter_difference=err,numerical_objective_difference=float(opt.fun-loss(np.r_[a,b])),
                affine_sha256=affine_sha,physical_head_sha256=head_sha,stock_head_sha256=w['stock_head'],ls=w['families']['diagonal'],
                scale_by_channel=a.tolist(),bias_by_channel=b.tolist(),physical_changed_words={k:int((head[k]!=stock[k]).sum()) for k in head})
    freeze(OUT/'weights.json',result)
    return {k:(torch.from_numpy(av.copy()),torch.from_numpy(bv.copy())) for k,(av,bv) in controls.items()},head


def batch_moments(x):
    # Preserving per-prompt means and the centered second moments enables leave-one-prompt-out FD.
    x=x.double()
    m=x.mean(1)
    centered=x-m[:,None]
    return m.numpy(),(centered.transpose(1,2)@centered/x.shape[1]).numpy()


def merge_moments(block,cut=None):
    values=[z for i,z in enumerate(block) if i!=cut]
    means=np.stack([z[0] for z in values]); avg=means.mean(0)
    between=means-avg
    cov=(np.stack([z[1] for z in values])+between[...,None]*between[...,None,:]).mean(0)
    return avg,cov


def source_summary(by_name,cut=None):
    mu,cov=merge_moments(by_name['teacher'],cut)
    out={}
    for name,items in by_name.items():
        if name=='teacher':
            continue
        xm,xc=merge_moments(items,cut)
        values=[gaussian_fd(*args) for args in zip(xm,xc,mu,cov,strict=True)]
        sums={k:[v[k] for v in values] for k in values[0]}
        mse=np.stack([z[2] for i,z in enumerate(items) if i!=cut]).mean(0)
        out[name]=dict(by_step=sums|{'paired_mse':mse.tolist()},average={k:float(np.mean(v)) for k,v in sums.items()}|
                        {'paired_mse':float(mse.mean())})
    for candidate in ('ls','moment'):
        # The head never affects heldout input trajectories in this local comparison.
        # Because step observations are shared, scheduled metrics are the exact piecewise selections.
        sums={k:out['stock']['by_step'][k][:8]+out[candidate]['by_step'][k][8:] for k in out[candidate]['by_step']}
        out[candidate+'_late']=dict(by_step=sums,average={k:float(np.mean(v)) for k,v in sums.items()})
    return out


def noise_stats(cells):
    output={}
    for view,items in cells.items():
        m=np.asarray(items).mean(0)  # 3 terms by 20 steps
        require(np.max(np.abs(m[0]-m[1]-m[2]))<1e-12,'Aggregated noise identity failed')
        def summarize(z):
            mse,repeat,cross=map(float,z)
            return dict(average_paired_mse=mse,half_repeat=repeat,signed_cross=cross,
                        half_repeat_share=(repeat/mse if mse>0 else None), signed_cross_share=(cross/mse if mse>0 else None))
        output[view]=dict(by_step=[summarize(z) for z in m.T],average=summarize(m.mean(1)),
                          identity_max_abs=float(np.abs(m[0]-m[1]-m[2]).max()),negative_prompt_step_cross=int((np.asarray(items)[:,2]<0).sum()))
    return output


def evaluate(rows,stock,binding,affines,head):
    require([r['id'] for r in rows]==binding['heldout'],'Unexpected FD evaluation split')
    physical={'stock':stock,'ls':load_file(ls.OUT/'diagonal_head.safetensors'),'moment':head}
    moments=defaultdict(lambda:defaultdict(list))
    noises=defaultdict(list)
    replay=[]
    for row in rows:
        data=ls.load_row(row,binding)
        native,repeat,teacher=[ls.field_rows(data[k]) for k in ('native','native_repeat','teacher')]
        y=ls.branch_views(teacher)
        for view,v0 in ls.branch_views(native).items():
            noises[view].append(noise_decomposition(v0.double().numpy(),ls.branch_views(repeat)[view].double().numpy(),y[view].double().numpy()))
        ix=data['spatial_positions']
        actual={k:F.linear(data['head_input'],v['weight'],v['bias']) for k,v in physical.items()}
        sampled=teacher[:,:,ix]
        gpu=native[:,:,ix]
        stock_error=(actual['stock'].double()-gpu.double())
        replay.append(dict(id=row['id'],different_bf16_words=int((actual['stock']!=gpu).sum()),total_words=gpu.numel(),
                           max_abs=stock_error.abs().max().item(),guided_mse=(ls.guided(actual['stock'])-ls.guided(gpu)).double().square().mean().item()))
        for scope,target in [('physical',sampled),('full_rounded',teacher)]:
            generated={}
            if scope=='physical':
                generated=actual|{'observed_gpu_stock':gpu}
            else:
                generated['stock']=native
                for name in ('ls','moment'):
                    a,b=affines[name]
                    generated[name]=ls.round_bf16(native.double()*a+b)
            views=ls.branch_views(target)
            for view,t in views.items():
                moments[scope+'/'+view]['teacher'].append(batch_moments(t))
            for name,field in generated.items():
                for view,g in ls.branch_views(field).items():
                    error=(g.double()-views[view].double()).square().mean((1,2)).numpy()
                    moments[scope+'/'+view][name].append((*batch_moments(g),error))
    result={key:source_summary(items) for key,items in moments.items()}
    sensitivity={}
    for scope in ('physical','full_rounded'):
        key=scope+'/guided'
        deleted=[source_summary(moments[key],i) for i in range(8)]
        sensitivity[scope]={}
        for a,b in [('moment','stock'),('moment','ls'),('moment_late','stock'),('moment_late','ls_late')]:
            def effect(x):return x[a]['average']['fd']-x[b]['average']['fd']
            vals=[effect(v) for v in deleted]
            sensitivity[scope][a+'_minus_'+b]=dict(delta=effect(result[key]),delete_one_prompt=vals,negative_deletes=sum(v<0 for v in vals))
    return result,noise_stats(noises),replay,sensitivity


def run(check):
    if check:
        require((OUT/'result.json').is_file(),'Missing completed Gaussian moment study')
    rows,stock,binding,w=source()
    affines,head=train(rows[:8],stock,binding,w)
    out,noise,replay,deleted=evaluate(rows[8:],stock,binding,affines,head)
    record=dict(status='measured_cpu',capture_sha256=binding['capture_sha256'],ls_result_sha256=LS_RESULT,design=DESIGN,
                driver_sha256=digest(Path(__file__)),ls_driver_sha256=digest(Path(ls.__file__)),fit_sha256=digest(OUT/'weights.json'),
                heldout=binding['heldout'],timesteps=read(ls.cap.stock.OUT/'bias_gate_audit.json')['ts'],full_gaussian=out,
                repeat_decomposition=noise,delete_one_guided_fd=deleted,stock_head_replay=replay,
                units='FD is squared Gaussian W2 summed over all 32 channels, divided by 32. First and second moments use the population divisor and equal prompt/position weights within each time step. Mean across the 20 steps. Paired error is squared velocity difference per channel and sampled position.')
    freeze(OUT/'result.json',record)
    print(json.dumps({scope:{a:x['average'] for a,x in out[scope+'/guided'].items()} for scope in ('physical','full_rounded')}),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    args=cli.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with (OUT/'.fd.lock').open('a+b') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(args.check)
