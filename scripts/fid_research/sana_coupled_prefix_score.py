"""Measure marginal image-FID variation with matched and complementary native prefixes."""
import argparse
import fcntl

import numpy as np
import torch

from blackwell_quant.evaluation import ImageEvaluator
from flux_error_grid_score import scoring_policy
from sana_budget_fid_math import FixedReference
from sana_coupled_prefix import (OUT, ROOT, digest, head, inventory, output, read, require, seal,
                                verify_generation)
from verify_deployment_table import gaussian_fid


ENDPOINTS = ('a_stock','b_stock','a_candidate','b_candidate')
SEED = 20261208120


def bank(stage):
    rows,_,inv=inventory()
    run=digest(OUT/'inventory.json')
    generate=OUT/'generated.json'
    require(read(generate)==verify_generation(rows,inv,run), 'Incomplete physical B-head replay')
    policy=scoring_policy()
    ids=[r['id'] for r in rows]
    npz=OUT/'features.npz'
    seal_path=OUT/'features.json'
    sources=dict(inventory=run, generated=digest(generate), scorer=policy,
                 policy_input=digest(ROOT/'results/fid_protocol/real_fit2500/protocol.json'))
    if stage=='extract' and not seal_path.exists():
        torch.set_num_threads(policy['threads'])
        evaluator=ImageEvaluator(device='cpu',batch_size=policy['batch_size'])
        paths={k:[ROOT/a[k]['path'] for a in inv['ordered']] for k in ('a_stock','b_stock','a_candidate','ref')}
        paths['b_candidate']=[output(r) for r in rows]
        values={k:evaluator.fid_features(p) for k,p in paths.items()}
        require(all(x.shape==(120,2048) and x.dtype==np.float32 and np.isfinite(x).all() for x in values.values()),
                'Wrong CPU Inception quartet')
        head.old.save_bank(npz,ids=np.asarray(ids),**values)
        seal(seal_path,dict(**sources,npz=digest(npz)))
    require(read(seal_path)==dict(**sources,npz=digest(npz)), 'Changed extracted feature sources')
    with np.load(npz,allow_pickle=False) as saved:
        require(saved['ids'].tolist()==ids and set(saved)==set(ENDPOINTS+('ref','ids')), 'Wrong bank')
        return {k:saved[k] for k in ENDPOINTS+('ref',)}


def distribution(forward, reverse):
    draws=len(forward)
    reference_mean=float(np.mean([forward,reverse]))
    def summarize(values):
        return dict(n_orientations=len(values),mean=float(np.mean(values)),sd=float(np.std(values,ddof=1)),
                    signed_quantiles=np.quantile(values,[.025,.25,.5,.75,.975]).tolist(),
                    absolute_quantiles=np.quantile(np.abs(values),[.025,.25,.5,.75,.975]).tolist(),
                    sign_flips_vs_orientation_mean=int(np.sum(np.sign(values)!=np.sign(reference_mean))))
    return dict(forward=summarize(forward),all_orientations=summarize(np.concatenate((forward,reverse))),
                independent_draws=draws)


def evaluate(values, draws=128, seed=SEED):
    real=values['ref']
    n=len(real)
    require(all(v.shape==(n,real.shape[1]) for v in values.values()), 'Unpaired rows')
    x=np.vstack([values[k] for k in ENDPOINTS])
    kernel=FixedReference(real).bind(x)
    idx=np.arange(n)
    endpoint={k:gaussian_fid(values[k],real) for k in ENDPOINTS}
    for i,k in enumerate(ENDPOINTS):
        require(abs(kernel.fid(idx+n*i)-endpoint[k])<1e-7,'Incorrect full endpoint image FID')
    rng=np.random.Generator(np.random.PCG64(seed))
    masks=rng.integers(2,size=(draws,n),dtype=np.uint8).astype(bool)
    fid=[]
    for i,mask in enumerate(masks):
        b=idx+(~mask)*n
        c=idx+mask*n
        selected=(b,c,b+2*n,c+2*n)
        scores=[kernel.fid(indices) for indices in selected]
        if i==0:
            require(all(abs(s-gaussian_fid(x[j],real))<1e-7 for s,j in zip(scores,selected,strict=True)),
                    'Quartet indexing or kernel disagrees with direct ordinary-image FID')
        fid.append(scores)
    f_s,r_s,f_c,r_c=np.asarray(fid).T
    mf,mr=f_c-f_s,r_c-r_s
    uf,ur=f_c-r_s,r_c-f_s
    residual=float(np.max(np.abs((mf+mr)/2-(uf+ur)/2)))
    require(residual<1e-10,'Antithetic mean identity failed')
    matched=distribution(mf,mr)
    opposite=distribution(uf,ur)
    def norm_summary(delta):
        return np.quantile(np.linalg.norm(delta,axis=1),[.025,.25,.5,.75,.975]).tolist()
    a0,b0,a1,b1=[values[k].astype(np.float64) for k in ENDPOINTS]
    return dict(seed=seed,n=n,draws=draws,endpoint_fid=endpoint,
                quantile_levels=[.025,.25,.5,.75,.975],matched=matched,complementary=opposite,
                sd_ratio_matched_to_complementary={k:matched[k]['sd']/opposite[k]['sd'] if opposite[k]['sd']>0 else None
                                                   for k in ('forward','all_orientations')},
                antithetic_max_absolute_mean_residual=residual,
                mask_selected_a_counts=masks.sum(1).tolist(),fid_order=['stock_M','stock_complement','head_M','head_complement'],
                orientations_fid=fid,per_prompt_feature_l2_quantiles={
                    'A_head_minus_stock':norm_summary(a1-a0),'B_head_minus_stock':norm_summary(b1-b0),
                    'B_stock_minus_A_stock':norm_summary(b0-a0),'B_head_minus_A_head':norm_summary(b1-a1),
                    'head_effect_B_minus_A':norm_summary((b1-b0)-(a1-a0))})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('extract','score'))
    stage=parser.parse_args().stage
    with (OUT/'.study.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        values=bank(stage)
        if stage=='score':
            result=evaluate(values)
            seal(OUT/'result.json',dict(features=digest(OUT/'features.json'),**result))
            print(result['matched'], result['complementary'], flush=True)
