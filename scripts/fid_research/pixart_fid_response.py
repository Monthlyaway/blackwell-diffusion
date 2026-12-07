"""Separate the realized PixArt FID change into the endpoint response and the local FID prediction."""
import argparse
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from scipy.stats import spearmanr
import torch

from blackwell_quant.evaluation import load_manifest
from pixart_fid_cotangent import fid_cotangent
from pixart_fullpanel_fit import OUT as PARENT, prepare
from pixart_last_step_fit import read, sha_tensor
from pixart_scale_fit import OUT as SCALES, checked_prefixes
from pixart_shrunk_fid import OUT as SHRUNK
from pixart_terminal_gradient import checked_checkpoint, digest
from radius_fid_supervisor import components, decompose
from search_fid_features import fid_terms
from search_flux_gains import save


def correlation(a,b):
    if np.std(a)==0 or np.std(b)==0:
        return None
    return float(spearmanr(a,b).statistic)


def analyze(fit,rerank):
    rows, train, rank, real = prepare()
    lock = read(fit/'fit_selection.json')
    design_id = digest(fit/'design.json')
    if lock['design_sha256']!=design_id:
        raise ValueError('Fit source identity changed')
    index = {r['id']:i for i,r in enumerate(rows)}
    if fit==SCALES:
        train = [index[r['id']] for r in load_manifest(fit/'fit_manifest.json')]
    selection = read(fit/'selection.json') if rerank else None
    ids = rank if rerank else train
    entries = checked_prefixes(rows,ids,digest(PARENT/'design.json'))
    original = np.vstack([entries[i][2] for i in ids])
    f0,cot = fid_cotangent(original,real[ids])
    base = components(fid_terms(original,real[ids]))
    if abs(f0-base['fid'])>1.e-7:
        raise ValueError('FID scoring and differentiation disagree')
    winner = lock['fit_winner_index']
    trials = lock['training']
    # Physical tensors let us compare the prompt-wise weight VJP against the endpoint feature response.
    key = 'scales' if fit==SCALES else 'up'
    path = fit/('frozen_'+key+'.safetensors')
    weights = load_file(str(path),device='cpu')
    reference,chosen = weights['original_'+key], weights['logical_'+key]
    if (digest(path)!=lock['checkpoint_sha256'] or sha_tensor(reference)!=trials[0]['weight']
            or sha_tensor(chosen)!=trials[winner]['weight']):
        raise ValueError('Frozen physical update changed')
    change = chosen.double()-reference.double()
    gradroot = SCALES if fit==SCALES else PARENT
    records = []
    for j in ([winner] if rerank else range(len(trials))):
        trial=trials[j]
        if trial['weight']==trials[0]['weight']:
            feature = original
        else:
            feature = np.stack([checked_checkpoint(fit/'features'/trial['weight']/entries[i][0].name,
                dict(run=design_id,id=rows[i]['id'],weight=trial['weight'],capture_sha256=entries[i][1]))['feature'].numpy()
                for i in ids])
        actual = components(fid_terms(feature,real[ids]))
        expected = selection['rerank_fid'] if rerank else trial['fid']
        if abs(actual['fid']-expected)>1.e-7:
            raise ValueError('Actual feature bank disagrees with locked FID')
        terms = decompose(base,actual,base['rho'])
        displacement = feature.astype(np.float64)-original
        contribution = (cot*displacement).sum(1)
        rec=dict(trial=j,fid=actual['fid'],delta=terms['delta_fid'],mean=terms['mean'],
                 radius=terms['radius'],shape=terms['shape'],generated_trace=actual['s']**2,
                 feature_first_order=float(contribution.sum()), feature_rms=float(np.mean(displacement**2)**.5),
                 feature_first_order_error=float(terms['delta_fid']-contribution.sum()),
                 negative_prompt_fraction=float(np.mean(contribution<0)))
        if not rerank and j==winner:
            predicted,gradnorm = [],[]
            for i in ids:
                grad=checked_checkpoint(gradroot/'gradients'/entries[i][0].name,
                      dict(run=digest(gradroot/'design.json'), id=rows[i]['id'],capture_sha256=entries[i][1]))['gradient'].double()
                predicted.append(float((grad*change).sum()))
                gradnorm.append(float(grad.norm()))
            linear = sum(predicted)
            if 'linear_prediction' in trial and abs(linear-trial['linear_prediction'])>1.e-6:
                raise ValueError('Per-prompt VJP does not reproduce the recorded prediction')
            rec.update(weight_first_order=linear, endpoint_vs_weight_spearman=correlation(predicted,contribution),
                       gradnorm_vs_displacement_spearman=correlation(gradnorm,np.linalg.norm(displacement,axis=1)),
                       per_prompt=[dict(id=rows[i]['id'],param_linear=p,endpoint_linear=float(c))
                                   for i,p,c in zip(ids,predicted,contribution,strict=True)])
        records.append(rec)
    source=fit/('selection.json' if rerank else 'fit_selection.json')
    save(fit/('response_rerank.json' if rerank else 'response_fit.json'),dict(
         scope='Descriptive decomposition of actual locked candidates, no change to selection or holdout decisions.',
         source_sha256=digest(source), implementation_sha256=digest(Path(__file__)),n=len(ids),original=base,trials=records))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('method',choices=('up','scale','shrink'))
    p.add_argument('--rerank',action='store_true')
    a=p.parse_args()
    analyze({'up':PARENT,'scale':SCALES,'shrink':SHRUNK}[a.method],a.rerank)
