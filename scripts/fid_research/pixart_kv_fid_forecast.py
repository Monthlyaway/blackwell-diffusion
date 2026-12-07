"""Forecast the selected K/V update's FID800 contrast from search and shared native feature banks."""
import argparse
from datetime import datetime,timezone
from pathlib import Path

import numpy as np

from audit_next_round_data import lexical
from pixart_kv_fid_search import OUT as GRID,BASE
from pixart_last_step_fit import ANCHOR,BANK,OLD,read
from pixart_terminal_gradient import digest,read_bank,record
from radius_fid_supervisor import components,decompose
from search_fid_features import fid_terms

OUT=GRID.parent/'masked_kv_fid_forecast800'
SEED=184127
BACKGROUND=600


def freeze():
    lock=OUT/'forecast.json'
    if lock.is_file():
        if read(lock)['source_sha256']!=digest(Path(__file__)):
            raise ValueError('Forecast source changed')
        return
    if (GRID/'confirm/features').exists() or (GRID/'confirmation.json').exists():
        raise ValueError('The prospective forecast requires an unscored confirmation')
    rows,query=read(ANCHOR),read(GRID/'search200.json')
    if (len(rows)!=1000 or len(query)!=200 or {r['id'] for r in rows}&{r['id'] for r in query}
            or {lexical(r['prompt']) for r in rows}&{lexical(r['prompt']) for r in query}):
        raise ValueError('Unexpected background/search overlap')
    gen=BANK/'anchor/bias_+0.0000'
    apaths={'baseline':gen/'features.npz','reference':BANK/'anchor/real.npz'}
    origin=read(OLD/'design.json')
    if (digest(apaths['baseline'])!=origin['generated_bank_sha256'] or digest(apaths['reference'])!=origin['reference_bank_sha256']
            or read(gen/'config.json')['strength']!=0.):
        raise ValueError('Historical native feature identity changed')
    a=read_bank(apaths['baseline'],rows,[gen/'images'/(r['filename']+'.png') for r in rows],'pixart native',digest(gen/'config.json'))
    ar=read_bank(apaths['reference'],rows,[Path(r['reference_image']) for r in rows],'MJHQ')
    sel=read(GRID/'selection.json')
    source=GRID/'search/features'
    def bank(arm):
        path=source/(arm+'.npz')
        if digest(path)!=sel['feature_sha256'][arm]:
            raise ValueError('Changed completed search features')
        with np.load(path,allow_pickle=False) as f:
            if f['ids'].tolist()!=[r['id'] for r in query]:
                raise ValueError('Mismatched physical output order')
            return f['features']
    b,c,r=bank(BASE),bank(sel['winner']),bank('reference')
    sb,sc=components(fid_terms(b,r)),components(fid_terms(c,r))
    if max(abs(sb['fid']-sel['scores'][BASE]['fid']),abs(sc['fid']-sel['scores'][sel['winner']]['fid']))>1e-7:
        raise ValueError('Search FID differs')
    by_cat=[[i for i,row in enumerate(rows) if row['category']==cat] for cat in sorted({row['category'] for row in rows})]
    rng=np.random.default_rng(SEED)
    context=[]
    for _ in range(8):
        ix=np.concatenate([rng.choice(group,60,replace=False) for group in by_cat])
        if len(ix)!=BACKGROUND:
            raise ValueError('Expected 600 distinct reference and original native feature pairs')
        fake=np.vstack((b,a[ix]))
        cand=np.vstack((c,a[ix]))
        real=np.vstack((r,ar[ix]))
        baseline=fid_terms(fake,real)['fid']
        new=fid_terms(cand,real)['fid']
        context.append(dict(background=[rows[i]['id'] for i in ix],baseline=baseline,candidate=new,
                            mixed_delta=new-baseline,scaled_delta=(new-baseline)*len(real)/len(r)))
    rho=components(fid_terms(a,ar))['rho']
    decomposition=decompose(sb,sc,rho)
    if (GRID/'confirm/features').exists():
        raise ValueError('Confirmation scoring began during forecast construction')
    record(lock,dict(registered_utc=datetime.now(timezone.utc).isoformat(),source_sha256=digest(Path(__file__)),
                  selection_sha256=digest(GRID/'selection.json'),search_features=sel['feature_sha256'],
                  anchor_features={k:digest(v) for k,v in apaths.items()},native_anchor_count=len(rows),
                  confirm_generation_receipts=len(list((GRID/'confirm/rows').glob('*.json'))),
                  predictions=dict(direct=decomposition['delta_fid'],radius_adjusted=decomposition['corrected_delta'],
                                   shared_context=float(np.mean([s['scaled_delta'] for s in context]))),
                  rho_anchor=rho,search_decomposition=decomposition,context=context,
                  target='Ordinary selected minus original FID800 on the registered confirmation. No respecification of selection.',
                  scope='Direct FID uses the 200 search queries. Radius correction substitutes the normalized covariance '
                        'overlap from 1000 independent baseline/real pairs only in the radial sensitivity. Shared context '
                        'adds the same 600 category-balanced native baseline/real rows to both arms. Scale its delta by '
                        '800/200 as a first-order population effect estimate. The eight backgrounds overlap. All three '
                        'forecasts inherit selection on the same 200 queries and do not remove winner selection bias.'),immutable=True)
    print(read(lock)['predictions'],flush=True)


def compare():
    lock=OUT/'forecast.json'
    f=read(lock)
    c=read(GRID/'confirmation.json')
    if c['selection_sha256']!=f['selection_sha256'] or c['n']!=800 or f['source_sha256']!=digest(Path(__file__)):
        raise ValueError('Mismatched forecast endpoint')
    actual=c['scores'][c['roles']['fid']]['fid']-c['scores'][c['roles'][BASE]]['fid']
    record(OUT/'outcome.json',dict(forecast=digest(lock),confirmation=digest(GRID/'confirmation.json'),
           actual=actual,predictions=f['predictions'],absolute_error={k:abs(v-actual) for k,v in f['predictions'].items()}),immutable=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['freeze','compare'])
    freeze() if parser.parse_args().stage=='freeze' else compare()
