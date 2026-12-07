"""Trace the effect of the real reference bank from image features to the same physical native weights."""
from pathlib import Path

import numpy as np
import torch

from pixart_large_real_fit import OUT, PARENT
from pixart_last_step_fit import read
from pixart_shrunk_fid import direction
from pixart_terminal_gradient import checked_checkpoint, digest, record

SEED = 20261207 + 83


def cos(a,b):
    denom=a.norm()*b.norm()
    if not denom>0:
        raise ValueError('Undefined gradient cosine')
    return float((a*b).sum()/denom)


def main():
    rows=read(PARENT/'fit_manifest.json')
    parents=[PARENT,OUT]
    runs=[digest(p/'design.json') for p in parents]
    vals=[[],[]]
    moments=[]
    for row in rows:
        data=[checked_checkpoint(p/'gradients'/(row['filename']+'.pt'),dict(run=r,id=row['id']))
              for p,r in zip(parents,runs,strict=True)]
        if (data[0]['capture_sha256']!=data[1]['capture_sha256'] or
                data[0]['original_up_sha256']!=data[1]['original_up_sha256'] or
                not torch.equal(data[0]['second_moment'],data[1]['second_moment'])):
            raise ValueError('Two physical VJPs used different native inputs')
        for dest,item in zip(vals,data,strict=True):
            dest.append(item['gradient'])
        moments.append(data[0]['second_moment'])
    old,big=[torch.stack(part).double() for part in vals]
    moment=torch.stack(moments).double().mean(0)
    a,sa=direction(old,moment,1.)
    b,sb=direction(big,moment,1.)
    eig,v=torch.linalg.eigh(moment)
    root=(v*eig.clamp_min(0).sqrt())@v.T
    summed=[x.sum(0) for x in (old,big)]
    row_cos=[cos(x,y) for x,y in zip(old,big,strict=True)]
    labels=np.array([r['category'] for r in rows])
    groups=[np.flatnonzero(labels==l) for l in sorted(set(labels))]
    rng=np.random.default_rng(SEED)
    grams=[]
    for g in (old,big):
        flat=g.flatten(1)
        grams.append((flat@flat.T).numpy())
    balanced=[]
    for _ in range(512):
        half=np.concatenate([rng.choice(g,len(g)//2,replace=False) for g in groups])
        other=np.setdiff1d(np.arange(len(rows)),half)
        out=[]
        for gram in grams:
            denom=np.sqrt(gram[np.ix_(half,half)].sum()*gram[np.ix_(other,other)].sum())
            out.append(float(gram[np.ix_(half,other)].sum()/denom))
        balanced.append(out)
    part=np.array(balanced)
    retained=[np.array(s['shrinkage'])>0 for s in (sa,sb)]
    stats=dict(raw_gradient_cosine=cos(*summed),physical_per_prompt_cosine_p10_p50_p90=np.quantile(row_cos,[.1,.5,.9]).tolist(),
               physical_sum_norms=[float(x.norm()) for x in summed],activation_metric_step_cosine=cos(a@root,b@root),
               retained_columns=[int(x.sum()) for x in retained],retained_in_both=int(np.sum(retained[0]&retained[1])),
               split_gradient_cosine_p10_p50_p90=np.quantile(part,[.1,.5,.9],axis=0).T.tolist(),
               split_gradient_positive_fractions=(part>0).mean(0).tolist())
    record(OUT/'weight_gradient_transfer.json',dict(source_sha256=digest(Path(__file__)),design_sha256=runs,n=len(rows),
           order=['matched_FID400','FID400_real2500'],feature_gradient_cosine=read(OUT/'objective_response.json')['matched_vs_large_gradient_cosine'],
           statistics=stats,scope='Same 400 baseline generations and physical low-rank activations. Each set of '
           'per-prompt VJPs uses its own full-panel FID cotangents. The balanced half sums share each such cotangent; '
           'cosines describe conditional gradient dispersion. No held-out FID or quality selection here.'),immutable=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
