"""Read native BF16-visible LoRA inputs and differentiate the matched SANA FF output suffix."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from blackwell_quant.research.deterministic_down import analytic_offsets, unpack_hidden
from pixart_clean_vjp import decoded_rgb_uint8
from pixart_terminal_cpu_scorer import cpu_features_and_vjp
import sana_ff_up_fid as prior
import sana_mjhq_channel_optimizer as old

cap,probe,geo,require = prior.cap,prior.probe,prior.geometry,prior.require


def setup():
    base,positive = prior.weights()
    raw = geo.unpack_up(base)[:geo.N].double()
    teacher = geo.unpack_up(positive)[:geo.N].double()-raw
    rng = torch.Generator().manual_seed(34719)
    left,right = [torch.randint(2,(n,),generator=rng).double()*2-1 for n in (geo.N,geo.RANK)]
    fixed = torch.outer(left,right)
    random_up = geo.pack_up(base,fixed*(teacher.norm()/fixed.norm()))
    changes = {'teacher':teacher,'rademacher':geo.unpack_up(random_up)[:geo.N].double()-raw}
    logical = torch.zeros((geo.PAD,geo.RANK),dtype=torch.bfloat16)
    logical[:geo.RANK] = torch.eye(geo.RANK,dtype=torch.bfloat16)
    identity = geo.PACK.pack_lowrank_weight(logical,down=False).contiguous()
    return base,dict(teacher=positive,rademacher=random_up),changes,identity


def hidden(s,weight,identity,lut):
    # Keep the real FP4 scales and rank buffer. W4 zero codes remove the main branch.
    # UP identity on the first 32 logical output channels measures the effective tensor-core input.
    out = probe.point_output(s,weight,identity).view(-1,geo.N)
    z = out[:,:geo.RANK].contiguous()
    decoded = unpack_hidden(s['rank'],lut).bfloat16()
    require(torch.equal(z,decoded) and torch.count_nonzero(out[:,geo.RANK:])==0 and z.shape==(2048,32)
            and z.float().isfinite().all() and z.count_nonzero()>0,'Native identity GEMM disagrees with decoded rank layout')
    return z.float()


def rms(x):
    return float(x.double().square().mean().sqrt())


def rounding_bound(x):
    # At exact powers of two use the larger neighbor spacing. Zero spacing is subnormal.
    _,exp = torch.frexp(x.detach().abs().float())
    return torch.where(x==0,0.,torch.ldexp(torch.ones_like(x,dtype=torch.float32),exp.int()-9))


def agreement(stock,changed,expected,g):
    actual = changed.float()-stock.float()
    expected = expected.view_as(actual)
    err = rms(actual-expected)
    envelope = rms(rounding_bound(stock)+rounding_bound(changed))
    cosine = float(torch.nn.functional.cosine_similarity(actual.flatten().double(),expected.flatten().double(),dim=0))
    require(np.isfinite([cosine,err,envelope]).all() and cosine>0.80 and err<=1.05*envelope+1e-6,
            f'Native FF response fails rank-layout/rounding test (cosine={cosine}, error={err}, envelope={envelope})')
    return dict(observed_rms=rms(actual),linear_rms=rms(expected),error_rms=err,rounding_rms_bound=envelope,
                cosine=cosine,actual_slope=float((g.double()*actual).sum()),predicted_slope=float((g.double()*expected).sum()))


def row_gradient(pipe,s,row,capture,spec,cpu_feature,cot,evaluator,base,weights,zero_w,identity,lut,probes,changes,*,cuda_vjp=None):
    mode = capture['trace']['mode']
    with torch.no_grad():
        ff = probe.point_output(s,weights,base)
        require(cap.tensor_hash(ff)==capture['trace']['ff'],'Wrong stock native GEMM')
        z = hidden(s,zero_w,identity,lut)
    ff.requires_grad_(True)
    h = probe.gated(ff,s['gate'],s['residual'],mode)
    tr = pipe.transformer
    branch = tr.proj_out(tr.norm_out(h,s['temb'],tr.scale_shift_table))
    latent = probe.replay(probe.geom.guided_head(branch),s,spec)
    require(cap.tensor_hash(latent.detach())==capture['trace']['latent'],'Stock suffix solver no longer exact')
    pixels = old.decoded(pipe.vae,latent)
    rgb = decoded_rgb_uint8(pixels)[0]
    with Image.open(prior.paths(row)[1]) as im:
        require(cap.rgb_hash(im)==capture['trace']['stock_rgb'] and np.array_equal(rgb,np.asarray(im)),
                'DC-AE/byte conversion differs from the captured physical PNG')
    if cuda_vjp is None:
        ig,check = cpu_features_and_vjp(pixels.detach().cpu(),evaluator,torch.from_numpy(cot[None]).float(),
                                         torch.from_numpy(cpu_feature[None]))
        require(check['cpu_gpu_feature_max_abs']<1e-5 and check['cpu_gpu_feature_relative_l2']<2e-6,
                'Surrogate VJP forward differs from same-device true PNG features')
        check = dict(backend='cpu',**check)
    else:
        ig,check = cuda_vjp(pixels,cot)
    g, = torch.autograd.grad(pixels,ff,grad_outputs=ig.to(pixels))
    g = g.detach().float()
    require(torch.isfinite(g).all() and g.norm()>0,'No finite image gradient on the physical FF output')
    with torch.no_grad():
        metrics = {}
        # Native input and weight precision are BF16. Disable TF32 for the diagnostic product.
        for name,up in probes.items():
            alt = probe.point_output(s,weights,up)
            expected = z@changes[name].T
            metrics[name] = agreement(ff.detach(),alt,expected,g)
        z64 = z.double()
        summed = g.reshape(-1,geo.N).double().T@z64
        second = z64.T@z64
    return dict(gradient=summed.cpu(),gram=second.cpu()),dict(tokens=len(z),rgb_exact=True,stock_rgb=capture['trace']['stock_rgb'],
           rank_words=cap.tensor_hash(z),same_device_feature_check=check,ff_vjp_rms=rms(g),probes=metrics)


def direction_checks(measurements):
    report = {}
    for name in ('teacher','rademacher'):
        actual,pred = [np.array([m['probes'][name][field] for m in measurements]) for field in ('actual_slope','predicted_slope')]
        norm = np.linalg.norm(actual)*np.linalg.norm(pred)
        alignment = float(actual@pred/norm) if norm>0 else 0.
        require(np.isfinite(alignment) and alignment>0.75,
                'Image adjoint projection on native FF changes disagrees for '+name+' (cosine '+str(alignment)+')')
        report[name] = dict(slope_sum_actual=float(actual.sum()),slope_sum_predicted=float(pred.sum()),slope_row_cosine=alignment,
            slope_relative_l2=float(np.linalg.norm(actual-pred)/np.linalg.norm(actual)),
            **{key:float(np.sqrt(np.mean([m['probes'][name][key]**2 for m in measurements])))
               for key in ('observed_rms','linear_rms','error_rms','rounding_rms_bound')},
            min_native_cosine=min(m['probes'][name]['cosine'] for m in measurements))
    return report
