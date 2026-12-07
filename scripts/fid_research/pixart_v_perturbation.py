"""Training-only weight, caption-output and image perturbations for five rendered PixArt V gains."""
from itertools import combinations
from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy.stats import rankdata
import torch

import pixart_trajectory_gain as native
from pixart_gain_slope_error import row_secants
from pixart_line_midpoint_posthoc import source_banks
from pixart_physical_line_search import OUT as LINE
from pixart_poll_winner import store_result
from pixart_text_kv_calibrate import OUT as FIT, cache_path
from pixart_text_kv_learning_curve import captions
from pixart_text_kv_mask import STATE, expand_state, load, projected, rounded
from search_fid_features import digest, fid_terms

ROOT=native.ROOT
OUT=LINE.parent/'trajectory_v_perturbation_v1'
GRID=(.25,.3125,.375,.5,.625)
PAIRS=list(combinations(GRID,2))


def correl(x,y):
    x,y=map(lambda a:np.asarray(a).ravel(),(x,y))
    if len(x)!=len(y) or not np.isfinite([x,y]).all() or min(x.ptp() if hasattr(x, 'ptp') else np.ptp(x),np.ptp(y))==0:
        raise ValueError('Undefined correlation')
    return dict(n=len(x),pearson=float(np.corrcoef(x,y)[0,1]),spearman=float(np.corrcoef(rankdata(x),rankdata(y))[0,1]))


def local_outputs(rows,source):
    tags={g:native.CENTER if g==.5 else str(g) for g in GRID}
    points={native.BASE:(0.,0.),**{key:(.5,g) for g,key in tags.items()}}
    packed,alias,hashes=native.packed_weights(points)
    for g,key in tags.items():
        if hashes[key]!=source[g]['physical'] or alias[key]!=key:
            raise ValueError('The physical weight identity disagrees with rendered endpoints')
    captures=native.read(LINE/'fit/execution.json')
    weights=native.read(FIT/'protocol.json')
    teacher=ROOT/'artifacts/models/pixart/transformer/diffusion_pytorch_model.safetensors'
    embed={r['id']:digest(cache_path(r)) for r in rows}
    if (captures['embeddings']!=native.objhash(list(embed.values())) or digest(teacher)!=weights['teacher_sha256']
            or captures['rows']!=[r['id'] for r in rows]):
        raise ValueError('Fit prompts, captions or projection weights changed')
    x,_,ids,counts=captions(rows,teacher,dict(embedding_hashes=embed,encoder_sha256=weights['encoder_sha256']))
    positive=torch.cat([torch.tensor([False]*n+[True]*p) for n,p in counts])
    x,ids=x[positive],ids[positive]
    packer=native.NunchakuWeightPacker(4)
    names=[f'transformer_blocks.{i}.attn2.to_v' for i in range(28)]
    totals={p:[] for p in PAIRS}
    for name in (n.replace('.to_v','.to_k') for n in names):
        if any(not torch.equal(packed[k][name],packed[native.CENTER][name]) for k in tags.values()):
            raise ValueError('A K-projection also changed')
    with safe_open(teacher,framework='pt') as model:
        for name in names:
            path=STATE/(name+'.pt')
            if digest(path)!=weights['state_layer_hashes'][name]:
                raise ValueError('Wrong native base layer '+name)
            state=expand_state(load(path))
            cap={k:model.get_tensor(name+'.'+k).bfloat16() for k in ('weight','bias')}
            base,hidden,_=projected(x,cap,state)
            u={g:packer.unpack_lowrank_weight(packed[tag][name],down=False).contiguous() for g,tag in tags.items()}
            if not all(torch.equal(native.pack_up(u[g]),packed[tag][name]) for g,tag in tags.items()):
                raise ValueError('V weight unpacking failed a bitwise round trip')
            linear={g:hidden @ up.float().T for g,up in u.items()}
            ys={g:rounded(base+l) for g,l in linear.items()}
            for pair in PAIRS:
                a,b=pair
                dw=u[b].double()-u[a].double()
                # For each prompt give equal weight to its active positive tokens and output coordinates.
                delta=(ys[b]-ys[a]).double().square().mean(1)
                delta_lr=(linear[b]-linear[a]).double().square().mean(1)
                def prompt_means(z):
                    return [float(z[ids==i].mean()) for i in range(len(rows))]
                totals[pair].append(dict(layer=name,weight_delta_ss=float(dw.square().sum()),
                    weight_from_ss=float(u[a].double().square().sum()),weight_center_ss=float(u[.5].double().square().sum()),
                    changed=int(torch.count_nonzero(dw)),elements=dw.numel(),prompt_local_mse=prompt_means(delta),
                    prompt_lowrank_mse=prompt_means(delta_lr)))
    return totals,dict(ordered_embedding_sha256=captures['embeddings'],positive_tokens=sum(p for _,p in counts),
                       positive_per_prompt=[p for _,p in counts],teacher_sha256=digest(teacher),fit_calibration=digest(FIT/'completion.json'),
                       state_hashes={n:weights['state_layer_hashes'][n] for n in names})


def compare_rows(rows,real,banks,source,stats):
    result=[]
    for a,b in PAIRS:
        layers=stats[a,b]
        diff=float(source[b]['recorded_fid']-source[a]['recorded_fid'])
        # 2*h = 1 makes this the FID difference, without gain-distance normalization.
        signed,n,err=row_secants(banks[a],banks[b],real,.5,diff)
        terminal=np.linalg.norm(banks[b]-banks[a],axis=1)
        local=np.sqrt(np.mean([l['prompt_local_mse'] for l in layers],axis=0))
        lr=np.sqrt(np.mean([l['prompt_lowrank_mse'] for l in layers],axis=0))
        ws=sum(l['weight_delta_ss'] for l in layers)
        result.append(dict(v_from=a,v_to=b,distance=b-a,fid_change=diff,
            weight_relative_center=float(np.sqrt(ws/sum(l['weight_center_ss'] for l in layers))),
            weight_relative_from=float(np.sqrt(ws/sum(l['weight_from_ss'] for l in layers))),
            changed_weight_fraction=sum(l['changed'] for l in layers)/sum(l['elements'] for l in layers),
            mean_lowrank_rms=float(lr.mean()),mean_local_rms=float(local.mean()),mean_inception_l2=float(terminal.mean()),
            within_pair_local_l2=correl(local,terminal),within_pair_local_signed_fid=correl(local,signed),
            fid_attribution_nodes=n,fid_attribution_sum_error=err,
            prompts=[dict(id=r['id'],lowrank_rms=float(lo),local_rms=float(x),inception_l2=float(y),signed_fid_contribution=float(z))
                     for r,lo,x,y,z in zip(rows,lr,local,terminal,signed,strict=True)],
            layers=[dict(layer=l['layer'],weight_relative_center=np.sqrt(l['weight_delta_ss']/l['weight_center_ss']),
                    mean_local_rms=float(np.sqrt(l['prompt_local_mse']).mean())) for l in layers]))
    return result


def associations(measured):
    series=lambda name:np.array([v[name] for v in measured])
    local,l2,signed=[np.array([[r[k] for r in p['prompts']] for p in measured]) for k in ('local_rms','inception_l2','signed_fid_contribution')]
    center=lambda x:x-x.mean(axis=1,keepdims=True)
    pair_covariates=('distance','weight_relative_center','mean_lowrank_rms','mean_local_rms')
    targets=('mean_local_rms','mean_inception_l2','fid_change')
    return dict(across_pairs={f'{x}_vs_{y}':correl(series(x),series(y)) for x in pair_covariates for y in targets if x!=y},
                pooled_local_l2=correl(local,l2),pooled_local_signed=correl(local,signed),
                within_pair_centered_local_l2=correl(center(local),center(l2)),within_pair_centered_local_signed=correl(center(local),center(signed)))


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    rows,real,banks,source,context=source_banks()
    if sorted(banks)!=list(GRID) or len(rows)!=40:
        raise ValueError('Unexpected fits')
    for v in GRID:
        if abs(fid_terms(banks[v],real)['fid']-source[v]['recorded_fid'])>1e-7:
            raise ValueError('Frozen terminal FID differs')
    stats,cache=local_outputs(rows,source)
    pairs=compare_rows(rows,real,banks,source,stats)
    result=dict(posthoc_fit_only=True,n=40,real_n=len(real),fixed_k=.5,points=[dict(v=v,**source[v]) for v in GRID],
        source=context,cache=cache,code={p.name:digest(p) for p in [Path(__file__),*[Path(__file__).with_name(n) for n in
            ('pixart_line_midpoint_posthoc.py','pixart_trajectory_gain.py','pixart_text_kv_mask.py','pixart_text_kv_learning_curve.py','pixart_gain_slope_error.py')]]},
        local='CPU BF16 caption projection; decoded unchanged FP4 residual and bias, approximate BF16 rank32 activation, five exact BF16 packed V factors. Local RMS separately for positive tokens of each prompt across 28 projection outputs.',
        signed='Higher V minus lower V. Per-row FID contribution integrates the empirical FID cotangent along the straight segment connecting two terminal feature matrices.',
        caveat='Ten pairs share five deterministic-down fit endpoints; every pair reuses the same 40 prompts and real reference. Descriptive correlations, no independence-based p-values.',
        pairs=pairs,associations=associations(pairs))
    store_result(OUT/'result.json',result)
    print([(p['distance'],round(p['mean_local_rms'],6),round(p['mean_inception_l2'],4),round(p['fid_change'],4)) for p in pairs])
    print(result['associations']['across_pairs']['mean_local_rms_vs_mean_inception_l2'])


if __name__=='__main__':
    main()
