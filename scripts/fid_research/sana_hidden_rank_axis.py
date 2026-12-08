"""Estimate one reproducible, centered text-guided hidden activation outside SANA's existing head row space."""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file,load_file

from sana_hidden_rank_diagnostics import OUT, controls, hidden_nullspace, velocity, store_result, digest, require


def axis(h,basis):
    x=hidden_nullspace(h,basis).reshape(-1,h.shape[-1])
    avg=x.mean(axis=0)
    x=x-avg
    _,s,v=np.linalg.svd(x,full_matrices=False)
    u=v[0]*np.sign(v[0,np.argmax(np.abs(v[0]))])
    return u,float(u@avg),float(s[0]/np.sqrt(len(x))),float(s[0]**2/(s@s))


def run():
    rows,stock,binding=velocity.sources()
    basis=np.linalg.qr(stock['weight'].double().numpy().T,mode='reduced')[0]
    train=controls(rows[:8],binding)
    val=controls(rows[8:],binding)
    h,q,rep,y=[x[:,-1] for x in train]
    u,b,scale,share=axis(h,basis)
    u1,_,_,_=axis(h[:4],basis)
    u2,_,_,_=axis(h[4:],basis)
    uh,_,_,vh=axis(val[0][:,-1],basis)
    x=hidden_nullspace(val[0][:,-1],basis).reshape(-1,2240)
    x-=x.mean(axis=0)
    proj=x@u
    # E[(teacher-q0)*(teacher-q1)] is a repeat-based estimate of common squared residual.
    cross=np.mean((y-q)*(y-rep))
    require(cross>0 and scale>0,'Degenerate measured repeat radius or axis')
    p=OUT/'axis.safetensors'
    data=dict(direction=torch.tensor(u),intercept=torch.tensor(b,dtype=torch.float64),
              std=torch.tensor(scale,dtype=torch.float64),radius=torch.tensor(np.sqrt(cross),dtype=torch.float64))
    if not p.exists():
        save_file(data,str(p))
    else:
        saved=load_file(str(p))
        require(all(torch.allclose(saved[k],v,atol=1e-10) for k,v in data.items()),'Different physical head axis')
    result=dict(implementation=digest(Path(__file__)),diagnostic=digest(OUT/'diagnostics.json'),axis=digest(p),fit=binding['fit'],
                validation=binding['heldout'],variance_fraction_fit=share,
                variance_fraction_validation=float(proj@proj/(x*x).sum()),best_validation_fraction=vh,
                split_half_abs_cosine=float(abs(u1@u2)),train_validation_abs_cosine=float(abs(u@uh)),
                projected_std=scale,offset=b,validation_normalized_mean=float(((val[0][:,-1]@u-b)/scale).mean()),
                validation_normalized_rms=float(np.sqrt((((val[0][:,-1]@u-b)/scale)**2).mean())),
                stock_rowspace_overlap=float(np.linalg.norm(u@basis)),fit_terminal_teacher_cross_mse=float(cross),
                fit_terminal_repeat_mse=float(np.mean((q-rep)**2)),fit_terminal_rms_radius=float(np.sqrt(cross)))
    store_result(OUT/'axis.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    run()
