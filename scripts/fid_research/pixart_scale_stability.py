"""Test reliability weighting for native E4M3 scale steps using complementary FID gradient contributions."""
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from blackwell_quant.evaluation import load_manifest
from pixart_last_step_fit import read,sha_tensor
from pixart_scale_fit import OUT
from pixart_terminal_gradient import checked_checkpoint,digest
from pixart_terminal_scale import step_scales
from search_flux_gains import save


def scores(g,second,n,ulp_down,ulp_up):
    moves=np.where(g>0,ulp_down,ulp_up)
    raw=np.maximum(-(g*moves),0.)
    estimated_var=(n/(n-1))*np.maximum(second-g*g/n,0)
    weight=np.maximum(0,1-estimated_var/np.maximum(g*g,1.e-30))
    return moves,raw,raw*weight


def main():
    freeze=read(OUT/'fit_selection.json')
    design=digest(OUT/'design.json')
    rows=load_manifest(OUT/'fit_manifest.json')
    grads=[]
    for row in rows:
        p=OUT/'gradients'/(row['filename']+'.pt')
        data=checked_checkpoint(p,dict(id=row['id'],run=design))
        grads.append(data['gradient'].flatten().numpy())
    g=np.stack(grads).astype(np.float64)
    scale=load_file(str(OUT/'frozen_scales.safetensors'),device='cpu')['original_scales']
    if sha_tensor(scale)!=freeze['training'][0]['weight']:
        raise ValueError('Unexpected original scales')
    ones=torch.ones(scale.shape)
    down=(step_scales(scale,ones,1.).float()-scale.float()).flatten().numpy()
    up=(step_scales(scale,-ones,1.).float()-scale.float()).flatten().numpy()
    if not (np.all(down<=0) and np.all(up>=0)):
        raise ValueError('Native ULP directions changed')
    labels=np.array([r['category'] for r in rows])
    rng=np.random.default_rng(20261207)
    masks=np.zeros((128,len(g)))
    for c in sorted(set(labels)):
        ids=np.flatnonzero(labels==c)
        order=rng.random((len(masks),len(ids))).argsort(1)
        masks[np.arange(len(masks))[:,None],ids[order[:,:len(ids)//2]]]=1
    # Use batches to avoid materializing all 256 by 331776 float64 score arrays.
    masks=np.concatenate([masks,1-masks])
    n=int(masks[0].sum())
    sq=np.square(g)
    full=g.sum(0)
    records={str(p):[] for p in (.01,.10)}
    for start in range(0,len(masks),8):
        subset=masks[start:start+8]
        summed=subset@g; variances=subset@sq
        for left,second in zip(summed,variances,strict=True):
            held=full-left
            moves,raw,shrunk=scores(left,second,n,down,up)
            for fraction in (.01,.10):
                k=min(int(fraction*len(raw)),np.count_nonzero(shrunk))
                if k==0: raise ValueError('No feasible reliable physical updates')
                i=np.argpartition(raw,-k)[-k:]
                j=np.argpartition(shrunk,-k)[-k:]
                records[str(fraction)].append(dict(changed=int(k),raw_heldout_improvement=float(-held[i]@moves[i]),
                    weighted_heldout_improvement=float(-held[j]@moves[j]),
                    overlap=float(len(np.intersect1d(i,j,assume_unique=True))/k)))
    summary={}
    for p,draws in records.items():
        a,b=[np.asarray([d[k] for d in draws]) for k in ('raw_heldout_improvement','weighted_heldout_improvement')]
        summary[p]=dict(raw_mean=float(a.mean()),weighted_mean=float(b.mean()),raw_positive_fraction=float(np.mean(a>0)),
            weighted_positive_fraction=float(np.mean(b>0)),paired_fraction_better=float(np.mean(b>a)),
            median_shared_set_fraction=float(np.median([d['overlap'] for d in draws])))
    save(OUT/'scale_stability.json',dict(summary=summary,draws=records,source_sha256=digest(Path(__file__)),
        fit_sha256=digest(OUT/'fit_selection.json'),scope='128 balanced complementary splits (both directions) of the 100 '
        'original scale gradients with shared FID100 cotangents. Match changed groups in each comparison. Numbers are '
        'first-order on opposite-half gradient contributions, not measured FID or generalization confidence intervals.'))


if __name__=='__main__':
    main()
