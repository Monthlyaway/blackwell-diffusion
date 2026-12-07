"""Distinguish FID sample-count effects from development-to-verification transfer on frozen native endpoints."""
from collections import Counter
from pathlib import Path

import numpy as np

from paired_fid_sensitivity import feature_data
from pixart_last_step_fit import read
from pixart_large_real_fit import real_bank
from pixart_paired_comparison import load_panels
from pixart_shrunk_confirm import OUT
from pixart_terminal_gradient import digest, record
from real_fit_reference import OUT as REAL, CACHE
from reference_bank_fid import FixedRealBank
from search_fid_features import fid_terms
from selector_rank_audit import OnQuery

SEED=20261207+563


def indexers(control, candidate, real, big):
    rr = real@real.T
    scorers = []
    for x in (control,candidate):
        query, fixed = OnQuery(x,real,rr), FixedRealBank(x,big)
        ix = np.arange(31)
        for a,b in [(query(ix)['fid'],fid_terms(x[ix],real[ix])['fid']),
                    (fixed.terms(ix)['fid'],fid_terms(x[ix],big)['fid'])]:
            if abs(a-b)>1.e-6:
                raise ArithmeticError('Subpanel score failed its direct FID check')
        scorers.append((query,fixed))
    return scorers


def deltas(scorers, ix):
    a,b = scorers
    return dict(matched=b[0](ix)['fid']-a[0](ix)['fid'],
                fixed_real2500=b[1].terms(ix)['fid']-a[1].terms(ix)['fid'])


def main():
    end = read(OUT/'completion.json')
    quality = read(OUT/'fid.json')
    rows = read(OUT/'manifest.json')
    if end['status']!='measured' or end['fid_sha256']!=digest(OUT/'fid.json'):
        raise ValueError('Need complete unmodified confirmation')
    mats = {}
    for arm in ['original','paired_last_step','ordinary_last_step','reference']:
        path=OUT/'features'/(arm+'.npz')
        ids,x,provenance=feature_data(path)
        if (digest(path)!=quality['feature_sha256'][arm] or ids.tolist()!=[r['id'] for r in rows]
                or provenance['run']!=end['run'] or provenance['source']!=arm):
            raise ValueError('Unmatched frozen feature panel')
        mats[arm]=x.astype(np.float64)
    big=real_bank(read(REAL/'manifest.json')).astype(np.float64)
    dev,dev_real,_,sources,_,_,_=load_panels()
    dev_scores=indexers(dev['SVD32'].astype(np.float64),dev['shrunk_FID400'].astype(np.float64),
                        dev_real.astype(np.float64),big)
    development=deltas(dev_scores,np.arange(len(dev_real)))
    categories=np.array([r['category'] for r in rows])
    if sorted(Counter(categories.tolist()).values())!=[80]*10:
        raise ValueError('Imbalanced source')
    groups=[np.flatnonzero(categories==c) for c in sorted(set(categories))]
    rng=np.random.default_rng(SEED)
    draws=[np.stack([rng.permutation(g) for g in groups]) for _ in range(48)]
    arms={}
    for arm in ['paired_last_step','ordinary_last_step']:
        scores=indexers(mats['original'],mats[arm],mats['reference'],big)
        full=deltas(scores,np.arange(len(rows)))
        if abs(full['matched']-quality['contrasts'][arm]['full']['delta']['fid'])>1.e-6:
            raise ValueError('Wrong complete FID800 contrast')
        data={}
        for n in [160,400]:
            values=[deltas(scores,order[:,:n//10].ravel()) for order in draws]
            summary={}
            for key in full:
                v=np.array([item[key] for item in values]); old=development[key]
                summary[key]=dict(mean=float(v.mean()),q05_q50_q95=np.quantile(v,[.05,.5,.95]).tolist(),
                                  fraction_below_zero=float(np.mean(v<0)),fraction_at_or_below_development=float(np.mean(v<=old)))
            data[str(n)]=dict(draws=values,summary=summary)
        arms[arm]=dict(full=full,subsets=data)
    record(OUT/'sample_size_transfer.json',dict(implementation=digest(Path(__file__)), completion=digest(OUT/'completion.json'),
           training_real_sha256=digest(CACHE),development_selections=sources,development160=development,
           seed=SEED,arms=arms,scope='Post-confirmation diagnosis of one frozen update. Every subset keeps prompt, seed '
                 'and two physical weights paired. Balance categories, jointly resample references for matched FID, '
                 'hold 2500 independent MJHQ training references fixed for the second score. The ordinary arm uses '
                 'independent native prefixes; development used shared prefixes. Quantiles concern overlapping '
                 'conditional redraws of a fixed 800-prompt panel.'),immutable=True)


if __name__=='__main__':
    main()
