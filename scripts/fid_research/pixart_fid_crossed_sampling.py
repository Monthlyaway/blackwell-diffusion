"""Cross generated and real stratified subsamples of the five measured PixArt FID40 configurations."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import pixart_gain_fid_context as source
from pixart_last_step_fit import read
from pixart_terminal_gradient import digest,record
from search_fid_features import fid_terms


OUT=source.BASE/'trajectory_gain_sampling_v1'
ARMS=('center',*source.PROBES)
SEED=2026120702
N=64
AUDITS=((0,0),(1,17),(7,31),(15,47),(23,63),(32,10),(43,25),(63,51))


def draws(rows,per_category,stream):
    categories=sorted({r['category'] for r in rows})
    gen=np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED,stream])))
    groups=[np.asarray([i for i,r in enumerate(rows) if r['category']==c]) for c in categories]
    if len(groups)!=10 or len(set(map(len,groups)))!=1 or len({r['id'] for r in rows})!=len(rows):
        raise ValueError('Expected ten balanced categories and distinct row IDs')
    return [np.sort(np.concatenate([gen.choice(g,per_category,replace=False) for g in groups])).tolist() for _ in range(N)]


def register():
    gpath,rpath=source.TRAJECTORY/'fit.json',source.REAL/'manifest.json'
    gen,real=read(gpath),read(rpath)
    if (len(gen),len(real))!=(40,2500) or {r['id'] for r in gen}&{r['id'] for r in real}:
        raise ValueError('Incorrect or overlapping training panels')
    files=[gpath,rpath,source.PHYSICAL/'fit/completion.json',source.TRAJECTORY/'fit/completion.json',
           source.TRAJECTORY/'fit_center_features.json',source.PHYSICAL/'protocol.json',
           source.REAL/'protocol.json',source.OUT/'design.json']
    plan=dict(arms=list(ARMS),primary='v_minus minus center',secondary=['rank of every arm within each cell',
            '(k_plus-k_minus)/(2h) and (v_plus-v_minus)/(2h)', 'all 40 generated with each R100', 'each G20 with all 2500 real'],
        design='All 64 x 64 Cartesian pairs. Each side has its own PCG64 stream. Each draw selects without replacement '
               'within category, independently across draws. Shared row indices across the five native forward configurations.',
        seed=SEED,generated_stream=0,real_stream=1,draws=N,generated_per_category=2,real_per_category=10,
        gen_indices=draws(gen,2,0),real_indices=draws(real,10,1),probe_h=.125,brute_cells=[list(x) for x in AUDITS],
        variance='Uniform descriptive two-way ANOVA on the crossed grid. Denominator G*R (population convention). '
                 'Generated=Var_g(E_r delta), real=Var_r(E_g delta), interaction=mean((delta-mean_g-mean_r+grand)^2).',
        ranks='Smallest FID wins. Competition ranks with equality retained; report strict minimum separately.',
        scope='Post-FID40 diagnostic, prior to computing these subsampling statistics; no deployment weight selection. '
              'The real and generated anchor pools are disjoint, shares and subset size fix this conditional design. '
              'Independent reference subsampling does not reproduce matched-prompt validation.',
        source={str(p.relative_to(source.ROOT)):digest(p) for p in files})
    path=OUT/'design.json'
    if path.exists():
        if read(path)['plan']!=plan:
            raise ValueError('Frozen crossed sampling plan differs')
    else:
        if (OUT/'result.json').exists():
            raise ValueError('Cannot register after the crossed measurements')
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),plan=plan),immutable=True)
    return plan


def cached_grams(banks,real):
    x=np.stack([banks[a] for a in ARMS]).astype(np.float64)
    r=np.asarray(real,dtype=np.float64)
    return x@x.transpose(0,2,1), x@r.T, r


def score_panels(grams,generated_sets,reference_sets):
    xx,xr,r=grams
    n_arms=len(xx)
    scores=np.empty((len(generated_sets),len(reference_sets),n_arms))
    relative=np.empty_like(scores)
    ref_bias=[]
    for ri in reference_sets:
        y=r[ri]
        mu=y.mean(0)
        mean_sq=float(mu@mu)
        ref_bias.append(mean_sq + (np.einsum('ij,ij->',y,y)-len(y)*mean_sq)/(len(y)-1))
    for i,gi in enumerate(generated_sets):
        n=len(gi)
        gg=xx[:,gi,:][:,:,gi]
        mean_sq=gg.mean((1,2))
        bias=mean_sq+(gg.trace(axis1=1,axis2=2)-n*mean_sq)/(n-1)
        prod=xr[:,gi,:]
        for j,ri in enumerate(reference_sets):
            m=len(ri)
            cross=prod[:,:,ri]
            mean=cross.mean((1,2),keepdims=True)
            centered=cross-cross.mean(1,keepdims=True)-cross.mean(2,keepdims=True)+mean
            roots=np.linalg.svd(centered,compute_uv=False).sum(-1)/np.sqrt((m-1)*(n-1))
            arm_part=bias-2*mean[:,0,0]-2*roots
            scores[i,j]=arm_part+ref_bias[j]
            relative[i,j]=arm_part-arm_part[0]
    return scores,relative


def univariate(values):
    return dict(mean=float(values.mean()),sd=float(values.std()),minimum=float(values.min()),maximum=float(values.max()),
                quantiles_05_50_95=np.quantile(values,[.05,.5,.95]).tolist(),
                negative=int((values<0).sum()),equal_zero=int((values==0).sum()),positive=int((values>0).sum()))


def decompose(values):
    grand=values.mean()
    gen=values.mean(1,keepdims=True)-grand
    real=values.mean(0,keepdims=True)-grand
    resid=values-grand-gen-real
    parts=dict(generated=float(np.mean(gen*gen)),reference=float(np.mean(real*real)),interaction=float(np.mean(resid*resid)))
    total=float(values.var())
    if not np.isclose(sum(parts.values()),total,atol=1.e-13,rtol=1.e-12):
        raise ArithmeticError('Crossed variance decomposition did not close')
    return dict(total=total,variance=parts,sd_components={k:float(np.sqrt(v)) for k,v in parts.items()},
                fractions={k:v/total if total else None for k,v in parts.items()},
                generated_to_reference_variance=parts['generated']/parts['reference'] if parts['reference'] else None)


def describe(relative,h):
    flat=relative.reshape(-1,len(ARMS))
    # Shared real terms cancel exactly in these differences, rankings, and slopes.
    ranks=1+(flat[:,:,None]>flat[:,None,:]).sum(axis=2)
    n=len(flat)
    v=ARMS.index('v_minus')
    delta=relative[:,:,v]
    result=dict(cells=n,v_minus_minus_center=univariate(delta),
                rank_counts={name:[int((ranks[:,i]==j).sum()) for j in range(1,len(ARMS)+1)] for i,name in enumerate(ARMS)},
                v_minus_strict_best_count=int(np.all(flat[:,v,None]<np.delete(flat,v,axis=1),axis=1).sum()),
                unique_best_cells=int(((ranks==1).sum(axis=1)==1).sum()),
                v_minus_beats_center_fraction=float((delta<0).mean()), mean_rank=dict(zip(ARMS,ranks.mean(0).tolist(),strict=True)))
    result['v_minus_strict_best_fraction']=result['v_minus_strict_best_count']/n
    result['slopes']={}
    for k in ('k','v'):
        s=(relative[:,:,ARMS.index(k+'_plus')]-relative[:,:,ARMS.index(k+'_minus')])/(2*h)
        result['slopes'][k]=univariate(s)
        if min(s.shape)>1:
            result['slopes'][k]['components']=decompose(s)
    if min(delta.shape)>1:
        result['primary_variance_components']=decompose(delta)
    return result


def analyze():
    plan=register()
    import torch
    torch.set_num_threads(1)
    spec,rows,_=source.register()
    center,endpoints,fit=source.physical_banks(spec,rows)
    real=source.training_reference(rows)
    if source.array_sha(real)!=fit['real_features'] or spec['h']!=plan['probe_h']:
        raise ValueError('Real feature reference or physical radius changed')
    banks={'center':center,**endpoints}
    grams=cached_grams(banks,real)
    gg=np.asarray(plan['gen_indices'])
    rr=np.asarray(plan['real_indices'])
    all_g=np.arange(len(center))[None,:]
    all_r=np.arange(len(real))[None,:]
    complete,relative=score_panels(grams,all_g,all_r)
    expected=np.array([fit['center_fid'],*(fit['endpoint_fids'][a] for a in source.PROBES)])
    full_error=float(np.max(np.abs(complete[0,0]-expected)))
    if full_error>1.e-7:
        raise ArithmeticError('Cached Gram FID failed to recover observed FID40/2500')
    scores,cross=score_panels(grams,gg,rr)
    audits=[]
    for i,j in plan['brute_cells']:
        actual=np.array([fid_terms(banks[name][gg[i]],real[rr[j]])['fid'] for name in ARMS])
        err=float(np.max(np.abs(scores[i,j]-actual)))
        pair_err=float(np.max(np.abs(cross[i,j]-(actual-actual[0]))))
        if max(err,pair_err)>1.e-7:
            raise ArithmeticError(f'Brute-force FID check failed at cell {(i,j)}')
        audits.append(dict(generated_draw=i,reference_draw=j,max_abs_fid_error=err,max_abs_paired_error=pair_err))
    fixed_g,fixed_g_delta=score_panels(grams,all_g,rr)
    fixed_r,fixed_r_delta=score_panels(grams,gg,all_r)
    result=dict(design=digest(OUT/'design.json'),code=digest(Path(__file__)),physical_fit=digest(source.PHYSICAL/'fit/completion.json'),
        gen_manifest=digest(source.TRAJECTORY/'fit.json'),reference_manifest=digest(source.REAL/'manifest.json'),
        feature_hashes={a:source.array_sha(mat) for a,mat in banks.items()},reference_features=fit['real_features'],
        original_scores=dict(zip(ARMS,expected.tolist(),strict=True)),full_panel_max_abs_error=full_error,
        brute_force_checks=audits,crossed_g20_r100=describe(cross,plan['probe_h']),
        fixed_g40_vary_r100=describe(fixed_g_delta,plan['probe_h']),vary_g20_fixed_r2500=describe(fixed_r_delta,plan['probe_h']),
        full_g40_r2500=describe(relative,plan['probe_h']),arms=list(ARMS),
        crossed_fid=scores.tolist(),fixed_g40_r100_fid=fixed_g[0].tolist(),g20_fixed_r2500_fid=fixed_r[:,0].tolist(),
        grids='crossed_fid[generated_draw][reference_draw][arm]; fixed panels follow the same design indices and arm order.',
        limitations=plan['scope'])
    record(OUT/'result.json',result,immutable=True)
    return result


if __name__=='__main__':
    out=analyze()
    print(out['crossed_g20_r100']['primary_variance_components'],flush=True)
