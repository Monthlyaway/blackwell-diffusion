"""Lock FID800 direction predictions derived from FID160, then compare to the actually completed endpoints."""
import argparse
from datetime import datetime,timezone
from pathlib import Path

import numpy as np

from benchmark_paired_objectives import PairedKID
from paired_size_fid import extrapolate,half_splits
from pixart_paired_comparison import PLANE,load_panels
from pixart_last_step_fit import read
from pixart_terminal_gradient import digest,record
from radius_fid_supervisor import components,decompose
from search_fid_features import fid_terms

OUT=PLANE.parent/'terminal_forecast800'
VERIFY={'shrunk_FID400':PLANE.parent/'shrunk_up_confirm800_v1',
        'validation_step':PLANE.parent/'validated_fid_step_confirm800_v1'}
SEED=20261207+432


def register():
    lock=OUT/'predictions.json'
    if lock.exists():
        existing=read(lock)
        if existing['design']['source_sha256']!=digest(Path(__file__)):
            raise ValueError('Forecast implementation changed')
        return
    if any((folder/'fid.json').exists() or (folder/'features').exists() for folder in VERIFY.values()):
        raise ValueError('Lock forecasts before any FID800 features or score')
    mats,real,scores,sources,ab,ar,bank_hash=load_panels()
    base=mats['SVD32']
    indices=np.arange(len(real))
    halves=half_splits(indices,np.random.default_rng(SEED))
    rho=components(fid_terms(ab,ar))['rho']
    b=components(fid_terms(base,real))
    br=components(fid_terms(base,ar))
    half_b=[fid_terms(base[h],real[h])['fid'] for h in halves]
    predictions={}
    for name in VERIFY:
        x=mats[name]
        matched=decompose(b,components(fid_terms(x,real)),rho)
        fixed=decompose(br,components(fid_terms(x,ar)),rho)
        small=[fid_terms(x[h],real[h])['fid']-y for h,y in zip(halves,half_b,strict=True)]
        kid=PairedKID(x.astype(np.float64),base.astype(np.float64),ab.astype(np.float64),ar.astype(np.float64))(indices)
        predictions[name]=dict(query_FID=matched['delta_fid'],radius=matched['corrected_delta'],
            fixed_real_FID=fixed['delta_fid'],fixed_real_radius=fixed['corrected_delta'],
            sample_size=extrapolate(matched['delta_fid'],small,len(real),800),KID_sign=int(np.sign(kid)),KID_raw=kid)
    design=dict(source_sha256=digest(Path(__file__)),query_selection_sha256=sources,anchor_source_sha256=bank_hash,
        reference_count=len(ar),query_count=len(real),target_count=800,seed=SEED,forecast=predictions,
        validation_preregistrations={k:digest(v/'preregistration.json') for k,v in VERIFY.items()},
        scope='Forecasts fixed after existing FID160 measurements and selection. Partial FID800 image generation '
        'has begun; no FID800 feature bank or score exists at registration. Compare each predicted sign to paired '
        'and ordinary FID800 after completion, report all rules, no selector reweighting or generator changes. '
        'KID uses its own units; compare sign only. Historical PixArt baseline/reference anchors contain 400 rows.')
    record(lock,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=design),immutable=True)


def evaluate():
    file=OUT/'predictions.json'
    design=read(file)['design']
    for name,folder in VERIFY.items():
        if not (folder/'completion.json').exists():
            continue
        end=read(folder/'completion.json')
        if (end['status']!='measured' or end['rendered_triples']!=800
                or end['preregistration_sha256']!=design['validation_preregistrations'][name]
                or end['fid_sha256']!=digest(folder/'fid.json')):
            raise ValueError('Confirmation identity differs from the locked forecast')
        data=read(folder/'fid.json')
        outcomes={}
        for arm in ('paired_last_step','ordinary_last_step'):
            observed=data['scores'][arm]['fid']-data['scores']['original']['fid']
            measures={}
            for key,value in design['forecast'][name].items():
                if key=='KID_raw':
                    continue
                detail=dict(direction_agrees=bool(np.sign(value)==np.sign(observed)))
                if key!='KID_sign':
                    detail['absolute_error']=abs(value-observed)
                measures[key]=detail
            outcomes[arm]=dict(observed=observed,predictions=measures)
        record(OUT/(name+'_result.json'),dict(predictions_sha256=digest(file),completion_sha256=digest(folder/'completion.json'),
               measured=outcomes),immutable=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('register','evaluate'))
    a=parser.parse_args()
    if a.mode=='register':
        register()
    else:
        evaluate()
