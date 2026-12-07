"""Measure the same physical gain secant before and after K/V projection rounding."""
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from blackwell_quant.runtime import ROOT
from pixart_native_vjp import physical_up
from pixart_terminal_gradient import digest,record
from pixart_text_kv_calibrate import LAYERS, OUT as FIT, load_calibration
from pixart_text_kv_learning_curve import captions
from pixart_text_kv_mask import STATE, expand_state, load, projected, read, rounded

OUT=FIT.parents[1]/'text_kv_mask_diagnostic_v1/secant_rounding60.json'
H=.125


def moments(slope,lo,center,hi,row_weights):
    slope,lo,center,hi=[x.double() for x in (slope,lo,center,hi)]
    odd=(hi-lo)/(2*H)
    even=((hi+lo)/2-center)/H
    w=row_weights.double().view(-1,1)
    def inner(a,b): return float((w*a*b).sum())
    return np.array([inner(slope,slope),inner(odd,odd),inner(slope,odd),inner(even,even),
                     float((w*(hi==lo)).sum()),float(w.sum()*slope.shape[1])])


def metrics(v):
    true,measured,mixed,even,unchanged,total=v
    return dict(cosine=float(mixed/np.sqrt(true*measured)),
                measured_to_ste_norm=float(np.sqrt(measured/true)),
                relative_slope_error=float(np.sqrt(max(0.,true+measured-2*mixed)/true)),
                even_to_odd=float(np.sqrt(even/measured)),
                zero_measured_change_fraction=float(unchanged/total))


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    rows=read(FIT/'diagnostic_manifest.json')
    spec=read(FIT/'protocol.json')
    teacher=ROOT/'artifacts/models/pixart/transformer/diffusion_pytorch_model.safetensors'
    pairs=load_calibration()
    if len(rows)!=60 or digest(teacher)!=spec['teacher_sha256'] or digest(FIT/'diagnostic_manifest.json')!=spec['diagnostic_manifest_sha256']:
        raise ValueError('Wrong diagnostic prompts or original module')
    x,w,_,_=captions(rows,teacher,spec)
    positive=w[:,1]>0
    x,w=x[positive],w[positive,1]
    report={}
    with safe_open(teacher,framework='pt') as model:
        for name in LAYERS:
            a,b=pairs[name]
            if digest(STATE/(name+'.pt'))!=spec['state_layer_hashes'][name]:
                raise ValueError('Wrong native K/V parent')
            state=expand_state(load(STATE/(name+'.pt')))
            if not torch.equal(a,state['up'].bfloat16()):
                raise ValueError('Wrong native up')
            direction=b.float()-a.float()
            up=[physical_up(a,b,g).float() for g in (.5-H,.5,.5+H)]
            cap={k:model.get_tensor(name+'.'+k).bfloat16() for k in ('weight','bias')}
            res,hidden,_=projected(x,cap,state)
            continuous=hidden@direction.T
            linear=[hidden@u.T for u in up]
            outputs=[rounded(res+u) for u in linear]
            stats=dict(weight=moments(direction,*up,torch.ones(len(direction))),
                       hidden_times_up=moments(continuous,*linear,w),
                       rounded_output=moments(continuous,*outputs,w))
            report[name]={k:v.tolist() for k,v in stats.items()}
    pooled={kind:{tag:metrics(np.sum([v[tag] for k,v in report.items() if k.endswith('to_'+kind)],axis=0))
                  for tag in ('weight','hidden_times_up','rounded_output')} for kind in ('k','v')}
    record(OUT,dict(source=digest(Path(__file__)),calibration=digest(FIT/'completion.json'),diagnostic_manifest=spec['diagnostic_manifest_sha256'],
           gains=[.5-H,.5,.5+H],positive_tokens=len(x),summary=pooled,layer_moments=report,
           moment_order=['ste_squared','secant_squared','ste_dot_secant','even_squared','unchanged_count','count'],
           weighting='Weights count coordinates equally. Outputs weight prompts equally and then valid positive tokens equally. '
             'Weight values are the exact logical BF16 physical factors; output calculations use CPU-emulated native '
             'FP4 residual, rounded low-rank hidden and original frozen parameters. The STE is H @ (U1-U0). '
             'Even/odd is the norm ratio of midpoint deviation from U(.5) or Y(.5) over the half difference.'),immutable=True)
    print(pooled,flush=True)


if __name__=='__main__':
    run()
