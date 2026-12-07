"""Rescore the actual nine FLUX.1-dev search configurations against the 2,500-reference bank."""
from pathlib import Path

import numpy as np

import flux_dev_final5000 as original
from flux_dev_pooled_panel import BASE, OUT, PANELS, SOURCE, register
from pixart_poll_winner import store_result
from pixart_trajectory_metric import training_reference
from search_fid_features import digest, fid_terms
from search_flux_gains import optimize

read = original.read


def best_adjustment(scores):
    if len(scores)<2 or tuple(scores[0]['gains'])!=BASE:
        raise ValueError('Expected original official weights first and some measured adjustments')
    if len({tuple(row['gains']) for row in scores})!=len(scores) or not np.isfinite([s['fid128_real2500'] for s in scores]).all():
        raise ValueError('Duplicate physical setting or nonfinite FID')
    return min(scores[1:],key=lambda q:q['fid128_real2500'])


def screen():
    plan=register()
    design=read(SOURCE/'design.json')
    rows=read(Path(design['search']['path']))[:128]
    large=training_reference(rows+read(OUT/'new_fit128.json')+read(Path(design['confirm']['path'])))
    real_hash=read(PANELS/'real_fit2500/real_fit2500.json')['sha256']
    if real_hash!=plan['real_features']:
        raise ValueError('Fixed reference cache changed')
    paired,refhash=original.reference(SOURCE,design,'search',rows)
    measured=[]
    banks={}
    def query(point):
        p=tuple(point)
        folder=SOURCE/'official/search'/original.label(p)
        score=read(folder/'fid.json')
        bank=original.verified_features(SOURCE,design,'search',p,rows,score,paired,refhash)
        banks[p]=bank
        measured.append(dict(gains=list(p),fid128_matched=score['fid'],fid128_real2500=fid_terms(bank,large)['fid'],
                             features_sha256=score['features_sha256'],score_receipt=digest(folder/'fid.json')))
        return score

    def check_round(i,data):
        if read(SOURCE/'rounds'/f'{i}.json')!=data:
            raise ValueError('Reconstructed original FID search differs')
    matched,_=optimize(query,design['rounds'],design['initial_step'],check_round)
    if len(measured)!=9:
        raise ValueError('Expected both original four-query rounds')
    challenger=best_adjustment(measured)
    receipt=dict(protocol=digest(OUT/'protocol.json'),rounds=[digest(SOURCE/'rounds'/f'{i}.json') for i in (0,1)],
                 design=digest(SOURCE/'design.json'),new_fit_manifest=plan['new_manifest'],real2500=real_hash,
                 n=128,reference_n=2500,matched_winner=list(matched),lowest_with_unit=min(measured,key=lambda q:q['fid128_real2500'])['gains'],
                 challenger=challenger['gains'],points=measured,new_images=0)
    store_result(OUT/'challenger.json',receipt)
    return read(OUT/'challenger.json'),banks,large


if __name__=='__main__':
    result,_,_=screen()
    print('Large-reference challenger', result['challenger'],'best including unit',result['lowest_with_unit'],flush=True)
