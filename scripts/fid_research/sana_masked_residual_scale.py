"""Measure per-layer SANA residual-only weight-scale corrections on disjoint caption sets."""
from importlib.metadata import version
from pathlib import Path

from diffusers.models.normalization import RMSNorm
import numpy as np
from safetensors import safe_open
import torch
from torch.nn import functional as F

from blackwell_quant.artifacts import expand_state
from blackwell_quant.quantizer import nvfp4
from blackwell_quant.runtime import ROOT, embedding_provenance, encoder_cache_key
from pixart_text_kv_mask import load, rounded
from pixart_poll_winner import store_result
from run_experiments import state_fingerprint
from sana_text_mask_coverage import MODEL, OUT as MASK
from search_fid_features import digest
from search_flux_gains import save
from compare_flux_supervisors import read

OUT=ROOT/'results/sana/masked_residual_scale_v1'
CFG=ROOT/'results/sana/search1024/svd_iter_r32/config.json'
NAMES=[f'transformer_blocks.{i}.attn2.to_{axis}' for i in range(20) for axis in ('k','v')]
LABELS=('positive','negative','uniform13')
SPLITS={'fit':'activations','heldout':'heldout_activations'}


def captions(f,coverage):
    caption=[f.get_tensor('caption_projection.'+k).bfloat16() for k in
             ('linear_1.weight','linear_1.bias','linear_2.weight','linear_2.bias')]
    norm=RMSNorm(2240,eps=1e-5,elementwise_affine=True).bfloat16()
    norm.weight.copy_(f.get_tensor('caption_norm.weight'))
    parts,records,spans=[],{},{}
    position=0
    ix=torch.tensor(coverage['indices'])
    for split,folder in SPLITS.items():
        parent=ROOT/'artifacts/calibration/sana'/folder
        meta=coverage['results'][folder]
        anchor=parent/(NAMES[0]+'.pt')
        if digest(anchor)!=meta['archives'][NAMES[0]]:
            raise ValueError('Wrong original K/V capture')
        cap=load(anchor)
        prompts=cap['metadata']['prompts']
        captured=cap['x'].reshape(8,20,13,2240)[:,0]
        manifest=ROOT/cap['metadata']['manifest']
        offset=cap['metadata']['offset']
        if digest(manifest)!=cap['metadata']['manifest_sha256'] or prompts!=read(manifest)[offset:offset+8]:
            raise ValueError('Capture prompt rows do not match original manifest')
        records[split]=[]
        for i,(row,old) in enumerate(zip(prompts,meta['rows'],strict=True)):
            path=ROOT/'artifacts/embeddings/sana'/(encoder_cache_key(row)+'.pt')
            cache=load(path)
            if (digest(path)!=old['embedding_sha256'] or cache['model']!='sana'
                    or cache['encoder_provenance_sha256']!=coverage['encoder_sha256']
                    or row['prompt']!=cache['prompt'] or row['id']!=old['id'] or row['seed']!=old['seed']):
                raise ValueError('Embedding or original row mismatch')
            kw=cache['kwargs']
            mask=torch.cat([kw['negative_prompt_attention_mask'],kw['prompt_attention_mask']]).bool().flatten()
            support=mask.nonzero().flatten()
            text=torch.cat([kw['negative_prompt_embeds'],kw['prompt_embeds']]).reshape(600,-1)
            positions=torch.cat((support,ix)).unique(sorted=True)
            y=norm(F.linear(F.gelu(F.linear(text[positions],*caption[:2]),approximate='tanh'),*caption[2:]))
            gap=float((y[torch.searchsorted(positions,ix)].float()-captured[i].float()).norm()/captured[i].float().norm())
            if gap>.01 or (support<300).sum()!=1 or mask[ix[ix>=300]].any():
                raise ValueError('Wrong positive/negative mask or caption computation')
            values={'positive':y[torch.searchsorted(positions,support[support>=300])],
                    'negative':y[torch.searchsorted(positions,support[support<300])], 'uniform13':captured[i]}
            records[split].append(dict(id=row['id'],prompt=row['prompt'],seed=row['seed'],embedding_sha256=digest(path),
                                      n={k:len(v) for k,v in values.items()},sampled_cpu_gpu_rel_l2=gap))
            for label in LABELS:
                x=values[label]
                spans[split,i,label]=slice(position,position+len(x))
                parts.append(x)
                position+=len(x)
    for field in ('id','prompt'):
        sets=[{str(r[field]).strip().casefold() for r in v} for v in records.values()]
        if len(sets[0])!=8 or len(sets[1])!=8 or sets[0] & sets[1]:
            raise ValueError('Split overlap')
    return torch.cat(parts),spans,records


def project(x,state,weight,bias):
    s=expand_state(state)
    cfg=s['config']
    if (s['method']!='svd_iter_r32' or s['permutation'] is not None or s['up'].shape!=(2240,32)
            or cfg['activation_outer']!='unit' or cfg['activation_round_scale_first'] or cfg['spatial_rounding']):
        raise ValueError('Expected unpermuted native unit-outer SVD32')
    scales=s['scales'].float().unsqueeze(-1)
    outer=s['global_scale'].float()
    if (scales<=0).any() or not outer>0:
        raise ValueError('Unexpected zero or negative saved scale')
    # Check converter input after the actual BF16 storage cast, before its nearest-codebook packing.
    codes=(s['residual'].reshape(-1,140,16)/outer/scales)
    legal=2*codes
    error=float((legal-legal.round()).abs().max())
    if error>1e-4:
        raise ValueError('Decoded residual disagrees with its E2M1 factors')
    codes=legal.round()*.5
    repack=s['residual'].bfloat16().float().reshape_as(codes)/outer/scales
    drift=float((repack-codes).abs().max())
    if drift>=.25:
        raise ValueError('BF16 converter could choose different E2M1 codes')
    weight_before_alpha=(codes*scales).reshape_as(s['residual'])
    smooth=s['smooth'].bfloat16()
    act=nvfp4(rounded(x.float()/smooth.float()),outer='unit',round_scale_first=False)
    residual=(act @ weight_before_alpha.T)*outer
    down=(s['down'].bfloat16().double()/smooth.double()).bfloat16().float()
    lowrank=rounded(x.float() @ down.T) @ rounded(s['up']).T
    target=F.linear(x,weight,bias).float()
    return residual,lowrank,target,drift


def predict(residual,lowrank,bias,alpha):
    return rounded(rounded(rounded(residual*alpha)+bias.float())+lowrank)


def analyze(residual,lowrank,target,bias,spans,outer):
    base=predict(residual,lowrank,bias,1.)
    arms={'unit':1.}
    for label in LABELS:
        dot=norm=0.
        for i in range(8):
            ix=spans['fit',i,label]
            r=residual[ix].double()
            dot+=((target[ix]-base[ix]).double()*r).mean().item()
            norm+=r.square().mean().item()
        # Exact LS increment for Y_base + (alpha-1) R, with equal prompt mass.
        arms[label]=float(np.float32(1+dot/norm))
    # Nunchaku receives the product wtscale * multiplier as a native float.
    actual={k:float(np.float32(outer*v)) for k,v in arms.items()}
    scored={}
    for arm,wtscale in actual.items():
        y=predict(residual,lowrank,bias,wtscale/outer)
        error=(target-y).double().square().mean(1)
        scored[arm]={split:{label:[float(error[spans[split,i,label]].mean()) for i in range(8)]
                           for label in LABELS} for split in SPLITS}
    return dict(unit_wtscale=outer,multiplier=arms,proposed_wtscale=actual,prompt_mse=scored)


def summarize(layers):
    summary={}
    for fam in ('k','v'):
        members=[v for k,v in layers.items() if k.endswith('to_'+fam)]
        entry={}
        for arm in ('unit',*LABELS):
            alphas=np.array([l['multiplier'][arm] for l in members])
            item=dict(alpha_min_median_max=np.quantile(alphas,[0,.5,1]).tolist(),alpha_above_unit=int(sum(alphas>1)))
            for split in SPLITS:
                item[split]={}
                for label in LABELS:
                    base=np.array([m['prompt_mse']['unit'][split][label] for m in members])
                    new=np.array([m['prompt_mse'][arm][split][label] for m in members])
                    item[split][label]=dict(mse=float(new.mean()),relative_change=float(new.mean()/base.mean()-1),
                        improved_layers=int(sum(new.mean(1)<base.mean(1))),improved_prompts=int(sum(new.mean(0)<base.mean(0))),
                        layer_relative_q0_50_100=np.quantile(new.mean(1)/base.mean(1)-1,[0,.5,1]).tolist())
            entry[arm]=item
        summary[fam]=entry
    return summary


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    cfg=read(CFG)
    state_dir=ROOT/cfg['state_dir']
    coverage=read(MASK/'coverage.json')
    if (cfg['state_fingerprint']!=state_fingerprint(state_dir) or cfg['encoder_provenance']!=embedding_provenance('sana')
            or cfg['encoder_provenance']['sha256']!=coverage['encoder_sha256'] or digest(MODEL)!=coverage['model_sha256']
            or any(digest(ROOT/'src/blackwell_quant'/k)!=v for k,v in cfg['runtime_sha256'].items())):
        raise ValueError('Changed archived model, state fingerprint or encoder')
    sources=[Path(__file__).resolve(),ROOT/'scripts/fid_research/sana_text_mask_coverage.py',
             ROOT/'scripts/fid_research/pixart_text_kv_mask.py',ROOT/'vendor/deepcompressor/deepcompressor/backend/nunchaku/convert.py',
             ROOT/'vendor/deepcompressor/deepcompressor/backend/nunchaku/utils.py',ROOT/'vendor/nunchaku/nunchaku/models/linear.py',
             ROOT/'vendor/nunchaku/src/kernels/zgemm/gemm_w4a4.cuh',ROOT/'vendor/nunchaku/src/kernels/zgemm/gemm_w4a4_launch_impl.cuh']
    with safe_open(MODEL,framework='pt',device='cpu') as model:
        x,spans,records=captions(model,coverage)
        results={}
        for name in NAMES:
            path=state_dir/(name+'.pt')
            s=load(path)
            if s['layer']!=name or s['model']!='sana':
                raise ValueError('Misidentified packed state')
            weight,bias=[model.get_tensor(name+'.'+k).bfloat16() for k in ('weight','bias')]
            r,h,t,drift=project(x,s,weight,bias)
            results[name]=dict(analyze(r,h,t,bias,spans,float(s['global_scale'])),converter_max_code_drift=drift,
                               state_sha256=digest(path))
    result=dict(scope='Decoded CPU approximation with BF16 boundaries and FP32 GEMMs. No GPU/FID measurement.',
        recipe='Per-layer equal-prompt LS increment <R,T-Q_unit>/<R,R>. Multiply only native.wtscale. Score after BF16 residual, bias and output casts.',
        base_sha256=digest(CFG),state_fingerprint=cfg['state_fingerprint'],teacher_sha256=coverage['model_sha256'],
        coverage_sha256=digest(MASK/'coverage.json'),sources={str(p.relative_to(ROOT)):digest(p) for p in sources},
        torch=str(torch.__version__),nunchaku=version('nunchaku'),prompts=records,summary=summarize(results),layers=results)
    OUT.mkdir(parents=True,exist_ok=True)
    store_result(OUT/'result.json',result)
    for fam,values in result['summary'].items():
        for arm,d in values.items():
            print(fam,arm,d['alpha_min_median_max'],{k:round(v['relative_change']*100,4) for k,v in d['heldout'].items()},flush=True)


if __name__=='__main__':
    main()
