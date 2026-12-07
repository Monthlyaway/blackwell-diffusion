"""Decompose K/V output error and its change under a frozen native-up fit on valid text."""
from pathlib import Path
from safetensors import safe_open
import torch

from blackwell_quant.quantizer import nvfp4
from pixart_text_kv_calibrate import LAYERS, OUT as FIT, load_calibration
from pixart_text_kv_learning_curve import captions, increments
from pixart_text_kv_mask import STATE, digest, expand_state, load, read, record, rounded


OUT = FIT.parents[1] / 'text_kv_mask_diagnostic_v1' / 'error_sources60.json'


@torch.inference_mode()
def decompose(x, teacher, state, u0, u1):
    raw = x.float()
    sm = state['smooth'].bfloat16().float()
    down = (state['down'].bfloat16().double()/sm.double()).bfloat16().float()
    res = state['residual']
    w,b = teacher
    s = raw / sm
    h = raw @ down.T
    uq = nvfp4(rounded(s),outer='unit',round_scale_first=False)
    rx = s @ res.T
    rq = uq @ res.T
    teacher_fp = raw @ w.float().T + b.float()
    reference = torch.nn.functional.linear(x,w,b).float()
    basis = h @ u0.float().T
    def decoded(u):
        return rounded(rounded(rounded(rq)+b.float()) + rounded(h) @ u.float().T)
    o, c = decoded(u0),decoded(u1)
    err = o-reference
    update = c-o
    weight = rx + basis + b.float() - teacher_fp
    activation = rq-rx
    rounding = err-weight-activation
    parts = [v.double() for v in (weight,activation,rounding)]
    err,update = err.double(),update.double()
    diag = [p.square().mean(1) for p in parts]
    alignment = [(p*err).mean(1) for p in parts]
    benefits = [-2*(p*update).mean(1) for p in parts]
    return torch.stack([err.square().mean(1),(err+update).square().mean(1),*diag,*alignment,
                        *benefits,-update.square().mean(1)], dim=-1)


def run():
    torch.set_num_threads(3)
    completion=read(FIT/'completion.json')
    spec=read(FIT/'protocol.json')
    source=STATE.parents[2]/'models/pixart/transformer/diffusion_pytorch_model.safetensors'
    if digest(source)!=spec['teacher_sha256'] or completion['protocol_sha256']!=digest(FIT/'protocol.json'):
        raise ValueError('Frozen K/V source or protocol changed')
    rows=read(FIT/'diagnostic_manifest.json')
    x,weights,_,_=captions(rows,source,spec)
    frozen=load_calibration()
    names=['original_mse','updated_mse','W_sq','A_sq','R_sq','W_dot_e','A_dot_e','R_dot_e',
           'W_benefit','A_benefit','R_benefit','update_penalty']
    layers={}
    with safe_open(source,framework='pt') as f:
        for name in LAYERS:
            path=STATE/(name+'.pt')
            if digest(path)!=spec['state_layer_hashes'][name]:
                raise ValueError('Changed quantized weights')
            s=expand_state(load(path))
            teacher=[f.get_tensor(name+'.'+k).bfloat16() for k in ('weight','bias')]
            total=torch.zeros((2,len(names)),dtype=torch.float64)
            for sl in increments(0,len(x)):
                values=decompose(x[sl],teacher,s,*frozen[name])
                total.addmm_(2*weights[sl].T,values)
            total/=len(rows)
            if (not torch.allclose(total[:,5:8].sum(1),total[:,0],rtol=1e-6,atol=1e-14)
                    or not torch.allclose(total[:,8:].sum(1),total[:,0]-total[:,1],rtol=1e-5,atol=1e-14)):
                raise ArithmeticError('Error attribution identities failed')
            layers[name]={k:v for k,v in zip(names,total.T.tolist(),strict=True)}
    summary={}
    for family in ('k','v'):
        vals=[v for k,v in layers.items() if k.endswith('to_'+family)]
        summary[family]={k:torch.tensor([v[k] for v in vals],dtype=torch.float64).mean(0).tolist() for k in names}
    record(OUT,dict(implementation_sha256=digest(Path(__file__)),checkpoint_sha256=completion['checkpoint_sha256'],
           fit_sha256=digest(FIT/'completion.json'),diagnostic_manifest_sha256=digest(FIT/'diagnostic_manifest.json'),
           summary=summary,layers=layers, branches=['negative','positive'],
           definition='W is the full-precision error from decoded residual weights, BF16 physical smoothing/down/up and full-precision '
                      'activations. A changes only residual input to rounded and NVFP4-encoded activations. R closes the identity '
                      'to the rounded decoded output minus BF16 teacher, including teacher rounding. All three are computed at original '
                      'weights. Dot products with original error sum to original MSE, even when components correlate. For the frozen '
                      'BF16-up update delta, -2<E_i,delta> terms plus -||delta||^2 exactly give the local MSE reduction. '
                      'Equal prompt, equal CFG branch, uniform valid tokens. This measurement uses CPU decoded arithmetic on '
                      'the real GPU-fitted up weights. Device diagnostics are recorded separately in the original fit source.'),immutable=True)
    print(summary,flush=True)


if __name__=='__main__':
    run()
