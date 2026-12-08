"""Measure whether SANA's physical output head can correct errors outside its 32-dimensional row space."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from safetensors.torch import save_file, load_file

import sana_public_velocity_fit as velocity
from pixart_fid_cotangent import fid_cotangent
from pixart_poll_winner import store_result
from sana_budget_fid_math import FixedReference
from sana_terminal_features_score import checked_design, input_banks
from verify_flux_prompt_gain import digest, read, require


ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/sana/hidden_rank_fid_v1'


def hidden_nullspace(x,basis):
    return x-(x@basis)@basis.T


def controls(rows,bind):
    all_prompt=[]
    for row in rows:
        data=velocity.load_row(row,bind)
        ix=data['spatial_positions']
        h=velocity.guided(data['head_input'])
        native,rep,teacher=[velocity.guided(velocity.field_rows(data[k])[:,:,ix,:]) for k in ('native','native_repeat','teacher')]
        all_prompt.append([v.double().numpy() for v in (h,native,rep,teacher)])
    return [np.stack(x) for x in zip(*all_prompt,strict=True)]


def rank_one(x,y):
    """Ridge reduced-rank regression without an intercept; assign the leading fitted response direction."""
    x=x.reshape(-1,x.shape[-1])
    y=y.reshape(-1,y.shape[-1])
    # An uncentered fit yields a single weight update and no separate bias.
    gram=x.T@x
    ridge=.01*gram.trace()/len(gram)
    gram.flat[::len(gram)+1]+=ridge
    xy=x.T@y
    theta=cho_solve(cho_factor(gram,check_finite=False),xy,check_finite=False)
    gains=xy.T@theta
    vals,vec=np.linalg.eigh((gains+gains.T)*.5)
    u=vec[:,-1]
    direction=np.outer(u,theta@u)
    return direction,float(vals[-1]/np.maximum(vals,0).sum())


def metrics(data,w,basis,stock,rows,bind):
    h,native,repeat,teacher=data
    assert len(rows)==len(h)
    error=teacher-native
    x=hidden_nullspace(h,basis)
    analytic=x@w.T
    physical=[]
    head=velocity.round_bf16(stock['weight'].double()+torch.from_numpy(w))
    for row in rows:
        d=velocity.load_row(row,bind)
        hidden=d['head_input']
        original=velocity.guided(torch.nn.functional.linear(hidden,stock['weight'],stock['bias']))
        updated=velocity.guided(torch.nn.functional.linear(hidden,head,stock['bias']))
        physical.append((updated-original).double().numpy())
    actual=np.stack(physical)
    stats={}
    for key,sl in [('all',slice(None)),('terminal',slice(-1,None))]:
        delta,residual=actual[:,sl],error[:,sl]
        cos=(delta*residual).sum()/np.sqrt(np.square(delta).sum()*np.square(residual).sum())
        stats[key]=dict(original_teacher_mse=float(np.square(residual).mean()),
                rank1_teacher_mse=float(np.square(residual-delta).mean()),
                relative_improvement=float(1-np.square(residual-delta).sum()/np.square(residual).sum()),
                physical_correction_cosine_to_teacher_error=float(cos),
                physical_correction_l2=float(np.linalg.norm(delta)),
                native_repeat_mse=float(np.square(repeat[:,sl]-native[:,sl]).mean()),
                analytic_vs_rounded_delta_mse=float(np.square(delta-analytic[:,sl]).mean()))
    return stats


def suffix_alignment():
    plan,design=checked_design()
    anchor,real,rows=input_banks(plan,design)
    folder=ROOT/'results/sana/terminal_image_response_v1'
    ring=read(folder/'render.json')
    require(ring['features_sha256']==digest(folder/'features.npz'),'Different physical terminal image features')
    with np.load(folder/'features.npz',allow_pickle=False) as src:
        ids=src['ids'].tolist()
        d={k:src[k] for k in ('teacher','stock','repeat','cfg_fd')}
    require(ids==[r['id'] for r in rows],'Suffix image rows differ')
    result={}
    for name,sl in [('fit',slice(0,8)),('development_holdout',slice(8,16))]:
        stock=d['stock'][sl].astype(float)
        mix=np.vstack((anchor,stock))
        base,gradient=fid_cotangent(mix,real)
        g=gradient[-8:]
        states={}
        for k in ('teacher','repeat','cfg_fd'):
            change=d[k][sl].astype(float)-stock
            inner=np.einsum('nc,nc->n',g,change)
            cos=inner/(np.linalg.norm(g,axis=1)*np.linalg.norm(change,axis=1))
            pool=FixedReference(real).bind(np.vstack((mix,d[k][sl])))
            mixed=np.arange(len(mix))
            mixed[-8:]=len(mix)+np.arange(8)
            exact=pool.fid(mixed)
            states[k]=dict(dot_by_prompt=inner.tolist(),cosine_by_prompt=cos.tolist(),
                           descent_prompts=int((inner<0).sum()),first_order=float(inner.sum()),
                           actual_fd=float(exact),actual_delta=float(exact-base))
        result[name]=dict(base=base,n=8,anchored_generated=len(mix),real=len(real),states=states)
    return result


def main():
    rows,stock,bind=velocity.sources()
    w0=stock['weight'].double().numpy()
    basis=np.linalg.qr(w0.T,mode='reduced')[0]
    train=controls(rows[:8],bind)
    h,y,q,t=train
    x=hidden_nullspace(h,basis)
    update,captured=rank_one(x,t-y)
    update=hidden_nullspace(update,basis)
    output=OUT/'hidden_null_rank1.safetensors'
    params=dict(update=torch.tensor(update,dtype=torch.float64))
    if output.exists():
        saved=load_file(output)
        require(torch.allclose(saved['update'],params['update'],atol=1e-9,rtol=1e-9),'Changed rank-one map')
    else:
        save_file(params,str(output))
    diag=dict(implementation=digest(Path(__file__)),binding=digest(velocity.OUT/'binding.json'),ids=[r['id'] for r in rows],
              stock_head_sha256=bind['stock_head_sha256'],fit_capture=bind['capture_sha256'],update_sha256=digest(output),
              sum_square_fraction_outside_head_rows=float(np.square(x).sum()/np.square(h).sum()),
              rank1_fraction_of_ridge_predictable_energy=captured,
              update_times_stock_rowspace_relative_norm=float(np.linalg.norm(update@basis)/np.linalg.norm(update)),
              weight_relative_frobenius=float(np.linalg.norm(update)/np.linalg.norm(w0)),
              changed_bf16_weights=int((velocity.round_bf16(stock['weight'].double()+torch.from_numpy(update))!=stock['weight']).sum()),
              fit=metrics(train,update,basis,stock,rows[:8],bind))
    del train,h,y,q,t,x
    diag['development_holdout']=metrics(controls(rows[8:],bind),update,basis,stock,rows[8:],bind)
    diag['suffix_image_gradient_alignment']=suffix_alignment()
    store_result(OUT/'diagnostics.json',diag)
    print(json.dumps(diag,indent=2))


if __name__=='__main__':
    main()
