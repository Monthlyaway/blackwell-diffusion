"""I2: fixed-scale legal NVFP4 code coordinate descent on true layer outputs.

Calibration only; independent of inference runtime and the existing calibrator.
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import torch
from blackwell_quant.quantizer import round_e2m1


@dataclass
class DiscreteResult:
    weight: torch.Tensor
    diagnostics: dict


@torch.no_grad()
def optimize_residual_codes(reference, initial, X, Xq, scales, global_scale,
                            *, ridge=0., sweeps=1, output_chunk=256):
    """Minimize ||Xq Q.T - X R.T||²/N + lambda ||Q-R||² at fixed scales.

    W tensors are [out,in], activation tensors [tokens,in]. Each coordinate
    evaluates ALL 15 distinct E2M1 values, retaining the current value on ties.
    lambda = ridge * mean(diag(Xq.T @ Xq/N)). Outputs are independent. Within
    each true 16-channel block a Gram matrix updates gradients exactly after
    every coordinate. Between blocks the COMPLETE output residual is updated,
    preserving cross-block correlations. Chunking outputs changes no objective.
    No validation information is read by this optimizer.
    """
    if reference.is_cuda:
        torch.cuda.synchronize(reference.device)
    began=time.perf_counter()
    if ridge < 0 or sweeps < 1 or output_chunk < 1:
        raise ValueError('Invalid ridge/sweeps/output_chunk')
    if initial.shape != reference.shape or reference.ndim != 2 or reference.shape[1] % 16:
        raise ValueError('Expected equally shaped [out,in%16==0] weights')
    if X.shape != Xq.shape or X.ndim != 2 or X.shape[1] != reference.shape[1] or not len(X):
        raise ValueError('Expected paired nonempty [tokens,in] activations')
    values=[reference,initial,X,Xq,scales,global_scale]
    if any(v.device!=reference.device for v in values) or any(not bool(torch.isfinite(v).all()) for v in values):
        raise ValueError('Inputs must share device and be finite')
    R,Q=reference.float(),initial.float().clone()
    X,Xq=X.float(),Xq.float()
    scales=scales.float().reshape(R.shape[0],-1)
    if scales.shape[1]*16!=R.shape[1] or global_scale.numel()!=1:
        raise ValueError('Expected block16 scales and scalar outer scale')
    if bool((scales<0).any()) or not bool(global_scale>0):
        raise ValueError('Scales must be nonnegative, outer scale positive')
    if not torch.equal(scales,scales.to(torch.float8_e4m3fn).float()):
        raise ValueError('Block scales must be exactly E4M3 representable')
    effective=scales*global_scale.float()
    raw=Q.reshape(*effective.shape,16)/effective[...,None].clamp_min(1e-30)
    if not torch.allclose(round_e2m1(raw)*effective[...,None],Q.reshape_as(raw),rtol=2e-6,atol=1e-8):
        raise ValueError('Initial weights must use the supplied legal FP4 scales')
    levels=Q.new_tensor([-6.,-4.,-3.,-2.,-1.5,-1.,-.5,0.,.5,1.,1.5,2.,3.,4.,6.])
    N=len(X)
    lam=float(ridge*Xq.square().mean())
    grams=[(Xq[:,first:first+16].T @ Xq[:,first:first+16])/N for first in range(0,R.shape[1],16)]
    history=[];changes=[];accepted_objective_decrease=[]
    # Summaries sum independent output chunks, then normalize by output count.
    objectives=[0.]*(sweeps+1);mses=[0.]*(sweeps+1)
    for start in range(0,R.shape[0],output_chunk):
        section=slice(start,min(start+output_chunk,R.shape[0]))
        ref=R[section];target=X@ref.T
        E=Xq@Q[section].T-target
        old_objective=float(E.square().sum()/N+lam*(Q[section]-ref).square().sum())
        objectives[0]+=old_objective;mses[0]+=float(E.square().sum()/N)
        for sweep in range(sweeps):
            changed=torch.zeros((),device=Q.device,dtype=torch.int64)
            decrease=Q.new_zeros(())
            for block,first in enumerate(range(0,R.shape[1],16)):
                sl=slice(first,first+16);xb=Xq[:,sl];H=grams[block]
                old=Q[section,sl].clone();current=old.clone()
                cross=(xb.T@E)/N
                candidates=effective[section,block,None]*levels[None,:]
                for j in range(16):
                    q=current[:,j]
                    b=cross[j]+lam*(q-ref[:,first+j])
                    a=H[j,j]+lam
                    delta=candidates-q[:,None]
                    cost=2*b[:,None]*delta+a*delta.square()
                    score,index=cost.min(dim=1)
                    picked=candidates.gather(1,index[:,None]).squeeze(1)
                    update=torch.where(score<0,picked-q,torch.zeros_like(q))
                    current[:,j]=q+update
                    # Assign picked directly so output retains exact scale*code,
                    # rather than an arithmetically equivalent rounded sum.
                    current[:,j]=torch.where(score<0,picked,q)
                    cross.add_(H[:,j,None]*update[None,:])
                    changed+=(update!=0).sum()
                    decrease+=torch.where(score<0,score,torch.zeros_like(score)).sum()
                Q[section,sl]=current
                E.add_(xb@(current-old).T)
            # Recompute directly: exact full objective guards accumulated drift.
            E=Xq@Q[section].T-target
            objective=float(E.square().sum()/N+lam*(Q[section]-ref).square().sum())
            tolerance=2e-5*max(abs(old_objective),1e-12)
            if objective>old_objective+tolerance:
                raise RuntimeError(f'Coordinate objective increased: {old_objective} -> {objective}')
            objectives[sweep+1]+=objective;mses[sweep+1]+=float(E.square().sum()/N)
            old_objective=objective
            if len(changes)<=sweep:changes.append(0);accepted_objective_decrease.append(0.)
            changes[sweep]+=int(changed);accepted_objective_decrease[sweep]+=float(decrease)
    for objective,mse in zip(objectives,mses):
        history.append({'objective_per_output':objective/R.shape[0],'output_mse':mse/R.shape[0]})
    raw=Q.reshape(*effective.shape,16)/effective[...,None].clamp_min(1e-30)
    legal=torch.allclose(round_e2m1(raw)*effective[...,None],Q.reshape_as(raw),rtol=2e-6,atol=1e-8)
    if not bool(torch.isfinite(Q).all()) or not legal:
        raise RuntimeError('Optimizer produced nonfinite or illegal FP4 weights')
    if Q.is_cuda:
        torch.cuda.synchronize(Q.device)
    return DiscreteResult(Q,{'ridge':ridge,'ridge_absolute':lam,'sweeps':sweeps,
        'output_chunk':output_chunk,'training_tokens':N,'weight_shape':list(R.shape),
        'objective':'||Xq Q.T-X R.T||_F^2/N + lambda ||Q-R||_F^2',
        'regularizer_center':'original unquantized residual W - lowrank',
        'fixed_block_and_outer_scales':True,'candidate_codes':'all 15 distinct signed E2M1 values; current retained on ties',
        'full_cross_block_residual':True,'validation_used_by_optimizer':False,
        'objective_history':history,'changed_coordinates_per_sweep':changes,
        'accepted_objective_delta_per_sweep':accepted_objective_decrease,
        'finite':True,'legal_fp4':bool(legal),'seconds':time.perf_counter()-began,'device':str(Q.device)})
