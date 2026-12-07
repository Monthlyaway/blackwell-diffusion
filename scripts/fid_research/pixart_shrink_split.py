"""Measure how much PixArt gradient shrinkage depends on the particular prompt half."""
from pathlib import Path

import numpy as np
import torch

from blackwell_quant.evaluation import load_manifest
from pixart_fullpanel_fit import OUT as PARENT
from pixart_last_step_fit import read
from pixart_shrunk_fid import OUT
from pixart_terminal_gradient import checked_checkpoint,digest
from pixart_up_fit import RIDGE
from search_flux_gains import save


def main():
    run=digest(PARENT/'design.json')
    manifest=load_manifest(PARENT/'fit_manifest.json')
    items=[checked_checkpoint(PARENT/'gradients'/(r['filename']+'.pt'),dict(id=r['id'],run=run)) for r in manifest]
    g=torch.stack([x['gradient'] for x in items]).double()
    e,v=torch.linalg.eigh(torch.stack([x['second_moment'] for x in items]).double().mean(0))
    z=(g@v).permute(2,0,1).contiguous()
    gram=(z@z.transpose(1,2)).numpy()
    energy=np.diagonal(gram,axis1=1,axis2=2)
    basis=e.numpy()
    precond=1/(basis+RIDGE*basis.mean())
    rng=np.random.default_rng(20261207)
    m=np.zeros((512,len(manifest)))
    categories=np.array([r['category'] for r in manifest])
    for c in np.unique(categories):
        ids=np.flatnonzero(categories==c)
        order=rng.random((len(m),len(ids))).argsort(1)
        m[np.arange(len(m))[:,None],ids[order[:,:len(ids)//2]]]=1
    left=np.concatenate([m,1-m])
    right=1-left
    n=int(left[0].sum())
    weighted=left@gram
    lhs=(weighted*left).sum(2).T
    cross=(weighted*right).sum(2).T
    var=n/(n-1)*(left@energy.T-lhs/n)
    frac=np.maximum(0,1-var/np.maximum(lhs,1.e-30))
    results={}
    for key,keep in [('unshrunk',np.ones_like(frac)),('shrunk',frac)]:
        rms=np.sqrt((lhs*(keep*precond)**2*basis).sum(1)/g.shape[1])
        benefit=(cross*keep*precond).sum(1)/rms
        results[key]=dict(positive_fraction=float(np.mean(benefit>0)),
                          p10_p50_p90=np.quantile(benefit,[.1,.5,.9]).tolist(),
                          average=float(benefit.mean()))
    selected=frac>0
    a,b=selected[:len(m)],selected[len(m):]
    jaccard=(a&b).sum(1)/(a|b).sum(1)
    save(OUT/'split_reproducibility.json',dict(seed=20261207,balanced_bipartitions=len(m),directions=len(left),
        parent_sha256=run,shrinkage_design_sha256=digest(OUT/'design.json'),implementation_sha256=digest(Path(__file__)),
        half_retained_count_p10_p50_p90=np.quantile(selected.sum(1),[.1,.5,.9]).tolist(),
        half_retained_jaccard_p10_p50_p90=np.quantile(jaccard,[.1,.5,.9]).tolist(),
        retained_frequency_per_activation_direction=selected.mean(0).tolist(),heldout_linear_benefit_per_unit_output_rms=results,
        scope='Recompute the shrinkage weights from half the training contributions, then evaluate the linear loss '
              'decrease on the other half at equal activation-output RMS. Both use full FID400 cotangents and '
              'the full training activation moment, so this measures conditional direction consistency only.'))


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
