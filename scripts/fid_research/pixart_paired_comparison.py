"""Compare measured terminal optimizers on identical native prefixes and a common FID160 reference."""
from pathlib import Path

import numpy as np
from scipy.stats import t

from benchmark_paired_objectives import PairedKID
from paired_fid_sensitivity import paired_sensitivity
from pixart_fullpanel_fit import OUT as PLANE,prepare
from pixart_last_step_fit import ANCHOR,BANK,draw,read
from paired_fid_sensitivity import feature_data
from pixart_scale_fit import OUT as SCALE,checked_prefixes
from pixart_shrunk_fid import OUT as SHRINK
from pixart_terminal_gradient import checked_checkpoint,digest
from pixart_validated_step import OUT as VALIDATION
from search_fid_features import fid_terms
from search_flux_gains import save


def load_panels():
    rows,train,rank,real=prepare()
    entries=checked_prefixes(rows,rank,digest(PLANE/'design.json'))
    reference=real[rank]
    matrices={'SVD32':np.stack([entries[i][2] for i in rank])}
    scores={'SVD32':fid_terms(matrices['SVD32'],reference)['fid']}
    sources={}
    for role,folder in [('FID400',PLANE),('shrunk_FID400',SHRINK),('physical_scale_FID100',SCALE),('validation_step',VALIDATION)]:
        freeze=read(folder/'selection.json')
        if folder==VALIDATION:
            i=freeze['winner_index']
            wid=freeze['validation'][i]['weight']
            origin=PLANE if i==read(PLANE/'selection.json')['fit_winner_index'] else folder
        else:
            i=freeze['fit_winner_index']
            wid=freeze['training'][i]['weight']
            origin=folder
        design=digest(origin/'design.json')
        if freeze['design_sha256']!=digest(folder/'design.json'):
            raise ValueError('Selection design changed')
        if i:
            y=np.stack([checked_checkpoint(origin/'features'/wid/entries[k][0].name,
                       dict(run=design,weight=wid,id=rows[k]['id'],capture_sha256=entries[k][1]))['feature'].numpy() for k in rank])
        else:
            y=matrices['SVD32']
        matrices[role]=y
        scores[role]=fid_terms(y,reference)['fid']
        if abs(scores[role]-freeze['rerank_fid'])>1.e-7:
            raise ValueError('Selected candidate FID changed')
        sources[role]=digest(folder/'selection.json')
    # Use disjoint SVD32/real anchor rows. Never use a selected candidate's training features as anchors.
    ix=draw(rows,'pixart-panel-transfer-reference-v1',40,{rows[i]['id'] for i in train+rank})
    path=BANK/'anchor/bias_+0.0000/features.npz'
    archive_ids,bank,_=feature_data(path)
    source=read(PLANE.parent/'last_step_replay_v2/design.json')
    if (digest(path)!=source['base_bank_sha256'] or archive_ids.tolist()!=[r['id'] for r in rows]
            or digest(ANCHOR)!=source['anchor_manifest_sha256']):
        raise ValueError('Disjoint paired-KID anchors changed')
    return matrices,reference,scores,sources,bank[ix],real[ix],digest(path)


def main():
    matrices,reference,scores,sources,anchor_b,anchor_r,bank_hash=load_panels()
    results={}
    for j,(k,x) in enumerate(matrices.items()):
        for b in list(matrices)[:j]:
            stats=paired_sensitivity(x,matrices[b],reference,8,20261207)
            results[k+' minus '+b]=dict(delta=stats['full']['difference'],approximate_t95=stats['approximate_t95'])
    kid={}; kid_intervals={}
    all_rows=np.arange(len(reference))
    groups=np.random.default_rng(20261207).permutation(len(reference)).reshape(8,-1)
    for k,x in matrices.items():
        metric=PairedKID(x.astype(np.float64),matrices['SVD32'].astype(np.float64),anchor_b.astype(np.float64),
                         anchor_r.astype(np.float64))
        kid[k]=metric(all_rows)
        minus=np.asarray([metric(np.setdiff1d(all_rows,g)) for g in groups])
        radius=t.ppf(.975,7)*np.sqrt(7/8*np.square(minus-minus.mean()).sum())
        kid_intervals[k]=[kid[k]-radius,kid[k]+radius]
    save(PLANE.parent/'terminal_optimizer_comparison160.json',dict(
        n=len(reference),scores=scores,contrasts=results,selection_sha256=sources,program_sha256=digest(Path(__file__)),
        descriptive_paired_kid_delta=kid,fixed_anchor_kid_t95=kid_intervals,anchor_count=len(anchor_r),anchor_source_sha256=bank_hash,
        scope='Identical realized last-step inputs, ordinary clean FID on 160 rows. The validation-step arm was selected '
        'on these rows. The shrinkage rule was registered using fit400 only, before FID160 results. '
        'All intervals are paired descriptive delete-group t intervals without multiple-comparison adjustment.'))


if __name__=='__main__':
    main()
