"""Decode the two released SANA O projections and replay real attended features on CPU."""
import argparse
from collections import defaultdict
from copy import copy
import hashlib
from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F

from flux_dev_packed_weight_audit import PACK, packed_rows, packed_vector
from pixart_terminal_scale import E2M1, unpack_weight, unpack_scales
from sana_cross_value_gauge_plan import ARMS, OUT, ROOT, SPLITS, audit, prior, read, digest, require, register, stock

W = 2240
GROUP = 64


def int_words(raw):
    n,k = raw.shape[0],raw.shape[1]*2
    words = raw.view(torch.int32).view(n//128,k//64,8,8,4,2,2,1)
    nib = ((words >> torch.arange(0,32,4,dtype=torch.int32)) & 15).permute(0,2,5,3,1,6,4,7).reshape(n,k)
    require(torch.equal(PACK.pack_weight(nib.clone()),raw),'Integer weight tile inverse mismatch')
    return (nib^8)-8


def int_scales(raw):
    groups,n = raw.shape
    logical = raw.reshape(n//128,groups,8,4,2,2).permute(0,2,4,3,5,1).reshape(n,groups)
    require(torch.equal(PACK.pack_scale(logical,64),raw),'Integer group-scale tile inverse mismatch')
    return logical


def unrank(src, name, down):
    raw=src.get_tensor(name)
    x=PACK.unpack_lowrank_weight(raw,down=down)
    require(torch.equal(PACK.pack_lowrank_weight(x,down=down),raw),'Rank matrix ordering mismatch')
    return x


def packed_down(d):
    pad=F.pad(d,(0,2304-W)).contiguous()
    physical=PACK.pack_lowrank_weight(pad,down=True)
    require(torch.equal(PACK.unpack_lowrank_weight(physical,down=True),pad),'Candidate rank pack mismatch')
    return pad[:,:W].contiguous()


def packed_smooth(s):
    pad=F.pad(s,(0,2304-W))
    raw=PACK.pack_scale(pad[:,None],-1).reshape(-1)
    return packed_vector(raw)[:W].float()


def encode_nv(weight):
    # Candidate code/scale decision is based on the actually representable microscale.
    n,k=weight.shape
    vals=weight.reshape(n,k//16,16)
    scales=(vals.abs().amax(-1)/6).clamp(max=448.).to(torch.float8_e4m3fn)
    inv=torch.where(scales.float()>0,scales.float().reciprocal(),0.)
    signed=prior.round_e2m1(vals*inv[:,:,None])
    mags=torch.searchsorted(torch.tensor(E2M1[:8]),signed.abs().contiguous()).int()
    codes=(mags+8*(signed<0).int()).reshape(n,k)
    raw=PACK.pack_weight(codes.clone())
    micros=PACK.pack_scale(scales.bfloat16(),16)
    decoded=unpack_weight(raw)
    native_scales=unpack_scales(micros)
    require(torch.equal(decoded,signed.reshape(n,k)) and torch.equal(native_scales.view(torch.uint8),scales.view(torch.uint8)),
            'Candidate did not survive independent native code/scale unpack')
    return (decoded.reshape_as(vals)*native_scales.float()[:,:,None]).reshape(n,k).bfloat16()


def make_repack(base,w,d):
    p=copy(base)
    p.down=packed_down((base.down.float()/d).bfloat16())
    scaled_rank=base.up@p.down.float()
    residual=(w.float()/d-scaled_rank)*base.smooth[None,:]/base.outer[:,None]
    p.main_weight=encode_nv(F.pad(residual,(0,2304-W,0,2304-W)))[:W,:W].contiguous()
    return p


class Integer:
    def __init__(self,src,prefix):
        def tensor(name):
            return src.get_tensor(prefix+'.'+name)
        self.smooth=packed_vector(tensor('smooth'))[:W].float()
        self.bias=packed_vector(tensor('bias'))[:W]
        self.down=unrank(src,prefix+'.lora_down',True)[:,:W].contiguous()
        self.up=unrank(src,prefix+'.lora_up',False)[:W].float().contiguous()
        self.outer=torch.ones(W)
        q=int_words(tensor('qweight'))
        scales=int_scales(tensor('wscales')).float()
        require((self.smooth>0).all() and (q[:W,W:]*scales.repeat_interleave(64,1)[:W,W:]).count_nonzero()==0,
                'Invalid signed precision or padding')
        self.codes=q[:W,:W].float().contiguous()
        self.scales=scales[:W,:W//64].contiguous()
        self.main_weight=self.codes*self.scales.repeat_interleave(64,1)


def input_quant(x,p):
    size=64 if isinstance(p,Integer) else 16
    z=(x.float()/p.smooth).bfloat16().float().reshape(-1,W//size,size)
    scale=z.abs().amax(-1,keepdim=True)*(1./(7. if size==64 else 6.))
    if size==16:
        scale=scale.clamp(max=448.)
    inv=torch.where(scale>0,scale.reciprocal(),0.)
    if size==64:
        codes=(z*inv).round().clamp(-8,7)
        stored=scale.bfloat16().float()
    else:
        codes=prior.round_e2m1(z*inv)
        stored=scale.to(torch.float8_e4m3fn).float()
    return (codes*stored).reshape_as(x),codes,stored


def projected(x,p):
    x=x.reshape(-1,W)
    aq,codes,scales=input_quant(x,p)
    if isinstance(p,Integer):
        main=torch.zeros(len(x),W,dtype=torch.float32)
        for j in range(W//64):
            s=(scales[:,j]*p.scales[:,j]).bfloat16().double()
            integer_dot=codes[:,j]@p.codes[:,j*64:(j+1)*64].T
            # Integer products/sums fit exactly in float32; GPU rounds psum, scale product and each FMA to BF16.
            main=(main.double()+integer_dot.bfloat16().double()*s).bfloat16().float()
    else:
        main=F.linear(aq.bfloat16(),p.main_weight).float()
    b=(main.double()*p.outer.double()+p.bias.double()).bfloat16().float()
    rank=F.linear(x,p.down).float()
    return torch.addmm(b,rank,p.up.T).bfloat16(),aq


def distance(a,b):
    return float(torch.linalg.vector_norm((a-b).double())/torch.linalg.vector_norm(b.double()))


def normsq(a):
    return float(a.double().square().sum())


def weight_stats(p,w,d):
    rank=p.up@p.down.float()
    main=p.main_weight.float()*p.outer[:,None]/p.smooth
    eff=main+rank
    t=w.float()
    norm_ratio=eff.norm(dim=0)/t.norm(dim=0)
    correlation=None if d.min()==d.max() else float(spearmanr(d.log().numpy(),norm_ratio.log().numpy()).statistic)
    result=dict(raw=distance(eff,t),compensated=distance(eff*d,t),main_compensated=distance(main*d,t),
                rank_relative_norm=float((rank*d).norm()/t.norm()),norm_ratio_times_d_q=torch.quantile(norm_ratio*d,torch.tensor([0.,.1,.5,.9,1.])).tolist(),
                spearman_log_column_norm_ratio_vs_log_d=correlation,smooth_range=[float(p.smooth.min()),float(p.smooth.max())],
                smooth_unit_count=int((p.smooth==1).sum()),
                smooth_inverse_gauge_rel=distance(p.smooth.reciprocal(),d))
    return result,eff


def select_tokens(x):
    rows=x.reshape(8,20,13,W)
    prompt=torch.arange(8)[:,None,None]
    step=torch.arange(20)[None,:,None]
    positions=torch.stack([b[(prompt[:,:,0]+step[:,:,0])%len(b)] for b in prior.branch_rows()[1]],-1)
    return rows[prompt,step,positions]


def attention(q,cap,spans,kw,kb,vw,vb):
    k,v=F.linear(cap,kw,kb),F.linear(cap,vw,vb)
    return prior.local_attention(q,k,v,spans,[torch.tensor([0]),torch.tensor([1])])


def measurements(p,w,b,d,x,true_x,target,peer_target,eff):
    shape=x.shape
    x=x.reshape(-1,W)
    inp=(x.float()*d).bfloat16()
    pred,aq=projected(inp,p)
    target=target.reshape(-1,W).float()
    peer_target=peer_target.reshape(-1,W).float()
    # Signed sequential decomposition. The activation term includes BF16 smoothing and applied V-gain rounding.
    static=F.linear(x.float(),eff*d,b.float())
    ideal_quant=F.linear(aq,p.main_weight.float())*p.outer+F.linear(F.linear(inp.float(),p.down.float()),p.up)+p.bias.float()
    errors=[static-target,ideal_quant-static,pred.float()-ideal_quant]
    total=pred.float()-target
    require(torch.allclose(sum(e.double() for e in errors),total.double(),rtol=1e-5,atol=1e-3),'Projection residual identity')
    true_pred=projected(true_x.reshape(-1,W),p)[0].float()
    return dict(teacher_ss=normsq(target),total_ss=normsq(total),weight_ss=normsq(errors[0]),act_ss=normsq(errors[1]),
                arithmetic_ss=normsq(errors[2]),cross_ss=normsq(total)-sum(normsq(y) for y in errors),
                fixed_attention_ss=normsq(true_pred-peer_target),fixed_teacher_ss=normsq(peer_target)),pred.reshape(shape)


def block_measure(i,teacher,official,public,sets,bound):
    stem=f'transformer_blocks.{i}.'
    src=stem+'cross_attn.out_proj'
    fp=prior.response.PackedProjection(public,src)
    it=Integer(official,src)
    w,b=[teacher.get_tensor(stem+'attn2.to_out.0.'+key) for key in ('weight','bias')]
    vt,bt=[teacher.get_tensor(stem+'attn2.to_v.'+k) for k in ('weight','bias')]
    kt,kb=[teacher.get_tensor(stem+'attn2.to_k.'+k) for k in ('weight','bias')]
    v,vb=[official.get_tensor(stem+'cross_attn.kv_linear.'+k).chunk(2)[1] for k in ('weight','bias')]
    qs=[teacher.get_tensor(stem+'attn2.to_q.'+k) for k in ('weight','bias')]
    for f in (official,public):
        for tag,ref in [('weight',kt),('bias',kb)]:
            require(torch.equal(f.get_tensor(stem+'cross_attn.kv_linear.'+tag).chunk(2)[0],ref),'Different K')
    for k,ref in [('weight',vt),('bias',bt)]:
        require(torch.equal(public.get_tensor(stem+'cross_attn.kv_linear.'+k).chunk(2)[1],ref),'Different public V')
    require(torch.equal(b,it.bias) and torch.equal(b,fp.bias),'Different O bias')
    gain=(v.float()*vt.float()).sum(1)/vt.float().square().sum(1)
    ones=torch.ones_like(gain)
    require((gain>0).all() and gain.isfinite().all(),'Invalid V gain')
    smoother=copy(fp)
    smoother.smooth=packed_smooth((fp.smooth*gain).bfloat16())
    gauge=copy(smoother)
    gauge.down=packed_down((fp.down.float()/gain).bfloat16())
    trans_v=(vt.float()*gain[:,None]).bfloat16()
    trans_b=(bt.float()*gain).bfloat16()
    # Independent physical check for the non-packed BF16 V and bias inside fused K/V.
    require(torch.equal(torch.cat([kt,trans_v])[W:],trans_v) and torch.equal(torch.cat([kb,trans_b])[W:],trans_b),'KV order')
    methods={'public':(fp,ones),'official':(it,gain),'v_smooth':(smoother,gain),'gauge':(gauge,gain),
             'repack_one':(make_repack(fp,w,ones),ones),'repack_d':(make_repack(fp,w,gain),gain)}
    require(list(methods)==ARMS,'Unregistered arms')
    weights, matrices={},{}
    for a,(p,d) in methods.items():
        weights[a],matrices[a]=weight_stats(p,w,d)
    weights['release_scaling']=dict(
        raw_vs_inverse_d_public_smooth=distance(fp.smooth.reciprocal(),gain),
        log_public_input_multiplier_vs_d=float(spearmanr((-fp.smooth.log()).numpy(),gain.log().numpy()).statistic) if fp.smooth.min()!=fp.smooth.max() else None,
        compensated_public_vs_official=distance(matrices['official']*gain,matrices['public']),
        fitted_v_weight_residual=distance(v.float(),vt.float()*gain[:,None]),fitted_v_bias_residual=distance(vb.float(),bt.float()*gain),
        d_range=[float(gain.min()),float(gain.max())],d_q50=float(gain.median()),
        actual_folded_v_bf16_vs_pred=distance(v.float(),trans_v.float()))
    scores={}
    for split,data in zip(SPLITS,sets,strict=True):
        xobj=prior.load_capture(data,stem+'attn2.to_out.0',bound)
        qobj=prior.load_capture(data,stem+'attn2.to_q',bound)
        require(torch.equal(xobj['weight'],w) and torch.equal(xobj['bias'],b) and torch.equal(qobj['weight'],qs[0]),'Different teacher')
        x=select_tokens(xobj['x'])
        q=F.linear(select_tokens(qobj['x']),*qs)
        _,_,_,cap,spans=data
        old=attention(q,cap,spans,kt,kb,vt,bt)
        actual=attention(q,cap,spans,kt,kb,v,vb)
        changed=attention(q,cap,spans,kt,kb,trans_v,trans_b)
        target=F.linear(x,w,b)
        peer_target=F.linear(old,w,b)
        result={}
        for a,(p,d) in methods.items():
            raw=actual if a=='official' else old if a in ('public','repack_one') else changed
            stats,pred=measurements(p,w,b,d,x,raw,target,peer_target,matrices[a])
            if a=='public':
                reference_pred=pred
                # Independent public emulator's complete BF16 projection, including the low-rank branch.
                require(torch.equal(fp(x[:1]),pred[:1]),'Archived public output decoder disagrees')
            stats['vs_public_ss']=normsq(pred.float()-reference_pred.float())
            stats['public_ss']=normsq(reference_pred)
            result[a]=stats
        result['fixed_attention_controls']=dict(gpu_teacher_input_ss=normsq(x),cpu_vs_gpu_ss=normsq(old.float()-x.float()),
                official_input_ss=normsq(actual),official_vs_gain_ss=normsq(actual.float()-old.float()*gain),
                folded_input_ss=normsq(changed),folded_vs_gain_ss=normsq(changed.float()-old.float()*gain))
        scores[split]=result
    print('Block',i,'completed',flush=True)
    return dict(block=i,weights=weights,splits=scores)


def aggregate(rows):
    reports={}
    for split in SPLITS:
        sums={}
        for arm in ARMS:
            items=[r['splits'][split][arm] for r in rows]
            total={k:sum(x[k] for x in items) for k in items[0]}
            sums[arm]={k.replace('_ss','_rel_l2'):(total[k]/total['teacher_ss'])**.5
                       for k in ('total_ss','weight_ss','act_ss','arithmetic_ss')}
            sums[arm].update(cross_mse_over_teacher=total['cross_ss']/total['teacher_ss'],
                fixed_attention_rel_l2=(total['fixed_attention_ss']/total['fixed_teacher_ss'])**.5,
                delta_vs_public_rel_l2=(total['vs_public_ss']/total['public_ss'])**.5,
                lower_than_public_blocks=sum(x['total_ss']<r['splits'][split]['public']['total_ss'] for r,x in zip(rows,items,strict=True)),
                lower_than_repack_one_blocks=sum(x['total_ss']<r['splits'][split]['repack_one']['total_ss'] for r,x in zip(rows,items,strict=True)))
        controls=[r['splits'][split]['fixed_attention_controls'] for r in rows]
        t={k:sum(x[k] for x in controls) for k in controls[0]}
        sums['controls']=dict(cpu_vs_gpu=(t['cpu_vs_gpu_ss']/t['gpu_teacher_input_ss'])**.5,
            official_vs_gain=(t['official_vs_gain_ss']/t['official_input_ss'])**.5,
            folded_vs_gain=(t['folded_vs_gain_ss']/t['folded_input_ss'])**.5)
        reports[split]=sums
    return reports


def run(check):
    register()
    source=read(prior.SOURCE)
    def bound(path):
        require(digest(path)==source['source_sha256'][str(path.relative_to(ROOT))],'Changed archived capture')
    code=[Path(__file__),Path(prior.__file__),Path(prior.response.__file__),Path(packed_rows.__code__.co_filename),
          Path(unpack_weight.__code__.co_filename),Path(PACK.pack_weight.__code__.co_filename),
          Path(prior.sdpa.__code__.co_filename),Path(prior.round_e2m1.__code__.co_filename)]
    code += [ROOT/'vendor/nunchaku/src'/s for s in ['SanaModel.cpp','Linear.cpp','kernels/zgemm/gemm_w4a4.cuh','kernels/zgemm/gemm_base.cuh',
        'kernels/zgemm/gemm_utils.cuh','kernels/zgemm/lora.cuh','kernels/zgemm/gemm_w4a4_launch_impl.cuh']]
    code += [ROOT/'vendor/deepcompressor/deepcompressor'/s for s in ['backend/nunchaku/convert.py','app/diffusion/quant/smooth.py']]
    execution=dict(protocol_sha256=digest(OUT/'protocol.json'),code={str(p.resolve().relative_to(ROOT)):digest(p) for p in code},
                   torch=str(torch.__version__),threads=torch.get_num_threads(),device='cpu')
    stock.freeze(OUT/'execution.json',execution)
    rows=[]
    with safe_open(audit.fp4.LOCAL_MODEL,framework='pt') as teacher,safe_open(audit.release.DIRECTORY/audit.release.WEIGHT,framework='pt') as official,safe_open(audit.fp4.MODELDIR/'transformer_blocks.safetensors',framework='pt') as public:
        sets=prior.load_sets(teacher,source,bound)
        for i in range(20):
            rows.append(block_measure(i,teacher,official,public,sets,bound))
    result=dict(status='measured_cpu_local_projection',binding=digest(OUT/'execution.json'),summary=aggregate(rows),blocks=rows)
    require(not check or (OUT/'measurements.json').is_file(),'Missing frozen data')
    stock.freeze(OUT/'measurements.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        run(args.verify)
