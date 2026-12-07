"""Resolve the finite endpoint displacement terms in measured FID along the frozen PixArt update."""
from pathlib import Path

import numpy as np

from pixart_fid_cotangent import fid_cotangent
from pixart_fullpanel_fit import OUT as FIT, prepare
from pixart_last_step_fit import read,sha_tensor
from pixart_scale_fit import checked_prefixes
from pixart_terminal_gradient import checked_checkpoint,digest
from pixart_validated_step import OUT as VALIDATION
from search_fid_features import fid_terms
from search_flux_gains import save


def decompose(x,y,r):
    # F(X)=||mu_X-mu_R||² + ||A_X||² + ||B||² - 2 ||A_X B^T||_*.
    # The first two terms have exact quadratic remainders in the feature displacement.
    original,cot=fid_cotangent(x,r)
    values=fid_terms(y,r)
    diff=np.asarray(y,dtype=np.float64)-np.asarray(x,dtype=np.float64)
    avg=diff.mean(0)
    mean_quad=float(avg@avg)
    sample_quad=float(np.square(diff-avg).sum()/(len(x)-1))
    predicted=float((cot*diff).sum())
    delta=values['fid']-original
    cross_remainder=(mean_quad+sample_quad+predicted-delta)/2
    if cross_remainder < -1.e-6:
        raise ValueError('Nuclear-norm convexity violated')
    return dict(delta=delta,linear_endpoint=predicted,quadratic_mean=mean_quad,
                quadratic_centered=sample_quad,cross_nuclear_remainder=cross_remainder,
                total_curvature=delta-predicted)


def main():
    rows,train,rank,real=prepare()
    parent=digest(FIT/'design.json')
    validated=digest(VALIDATION/'design.json')
    search=read(FIT/'fit_selection.json')
    step=read(VALIDATION/'selection.json')
    if search['design_sha256']!=parent or step['design_sha256']!=validated:
        raise ValueError('Inputs differ')
    output={}
    for label,ids,trials in [('fit',train,search['training']),('validation',rank,step['validation'])]:
        entries=checked_prefixes(rows,ids,parent)
        x=np.stack([entries[i][2] for i in ids])
        stats=[]
        for j,arm in enumerate(trials):
            origin=FIT if (label=='fit' or j==search['fit_winner_index']) else VALIDATION
            if j:
                needed=parent if origin==FIT else validated
                y=np.stack([checked_checkpoint(origin/'features'/arm['weight']/entries[i][0].name,dict(
                    run=needed,id=rows[i]['id'],weight=arm['weight'],capture_sha256=entries[i][1]))['feature'].numpy()
                    for i in ids])
            else:
                y=x
            rec=decompose(x,y,real[ids])
            if abs(rec['delta']-(arm['fid']-trials[0]['fid']))>1.e-7:
                raise ValueError('Locked FID delta changed')
            stats.append(dict(fraction=arm['fraction'],**rec))
        output[label]=stats
    save(VALIDATION/'endpoint_curvature.json',dict(panels=output,fit_sha256=digest(FIT/'fit_selection.json'),
         step_sha256=digest(VALIDATION/'selection.json'),source_sha256=digest(Path(__file__)),
         definition='Exact empirical FID delta = endpoint first-order prediction + squared delta mean + '
         'squared Frobenius norm of centered/scaled delta features - 2*nuclear-norm remainder. '
         'This is an identity on physical generated endpoints, with no interpolated image used for selection.'))


if __name__=='__main__':
    main()
