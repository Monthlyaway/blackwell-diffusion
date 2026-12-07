"""Compare same-prefix weight effects to ordinary trajectory variability on completed PixArt panels."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import t

from benchmark_paired_objectives import PairedKID, kernel
from paired_fid_sensitivity import feature_data
from pixart_last_step_fit import read
from pixart_last_step_paired2000 import groups, objhash, paired_estimates
from pixart_paired_comparison import load_panels
from pixart_shrunk_confirm import OUT as SHRUNK
from pixart_terminal_gradient import digest, record
from pixart_validated_step import VERIFY


def interval(statistic, labels):
    ix = np.arange(len(labels))
    full = statistic(ix)
    deleted = np.array([statistic(ix[labels!=g]) for g in np.unique(labels)])
    n = len(deleted)
    se = np.sqrt((n-1)/n*np.square(deleted-deleted.mean()).sum())
    radius = t.ppf(.975,n-1)*se
    return dict(delta=full, approximate_t95=[full-radius,full+radius])


def summarize(folder):
    rows = read(folder/'manifest.json')
    complete = read(folder/'completion.json')
    quality = read(folder/'fid.json')
    labels = groups(rows)
    spec = read(folder/'preregistration.json')['design']
    if (len(rows)!=800 or complete['status']!='measured' or quality['run']!=complete['run']
            or complete['fid_sha256']!=digest(folder/'fid.json') or objhash(labels.tolist())!=spec['deletion_groups_sha256']):
        raise ValueError('Confirmation panel changed')
    mats = {}
    for name in ['original','paired_last_step','ordinary_last_step','reference']:
        cache = folder/'features'/(name+'.npz')
        ids, x, src = feature_data(cache)
        if (digest(cache)!=quality['feature_sha256'][name] or ids.tolist()!=[r['id'] for r in rows]
                or src['run']!=complete['run'] or src['source']!=name):
            raise ValueError('Wrong frozen feature bank')
        mats[name] = x.astype(np.float64)
    _,_,_,_,ab,ar,anchor_signature = load_panels()
    ab,ar = ab.astype(np.float64),ar.astype(np.float64)
    real = mats['reference']
    outputs = {}
    for left,right,key in [('paired_last_step','original','shared_prefix_weight'),
                           ('ordinary_last_step','original','ordinary_deployment'),
                           ('ordinary_last_step','paired_last_step','same_weight_different_prefix')]:
        x,y = mats[left],mats[right]
        d = np.linalg.norm(x-y,axis=1)
        def offdiag(k):
            return (k.sum()-k.trace())/(len(k)*(len(k)-1))
        gg = kernel(x,x)-kernel(y,y)
        gr = kernel(x,real)-kernel(y,real)
        def delta_kid(ix):
            sel = np.ix_(ix,ix)
            return float(offdiag(gg[sel])-2*gr[sel].mean())
        # For a shared anchor the linear terms subtract. Both quadratic terms
        # are measured relative to the same original (not a re-anchored y).
        l = PairedKID(x,mats['original'],ab,ar)
        r = PairedKID(y,mats['original'],ab,ar)
        fid = quality['contrasts'][left] if right=='original' else paired_estimates(x,y,real,labels)
        outputs[key] = dict(fid_delta=fid['full']['delta']['fid'], fid_interval=fid['intervals']['fid']['approximate_t95'],
                            feature_L2_p10_p50_p90=np.quantile(d,[.1,.5,.9]).tolist(),
                            feature_rms_L2=float(np.sqrt(np.mean(d*d))),
                            same_panel_KID=interval(delta_kid,labels),
                            anchored_KID=interval(lambda ix:l(ix)-r(ix),labels))
    record(folder/'execution_dispersion.json',dict(completion_sha256=digest(folder/'completion.json'),
        source_sha256=digest(Path(__file__)),anchor_signature=anchor_signature,contrasts=outputs,
        scope='Descriptive fixed native weights and prompts. Ordinary and replayed candidate share physical weights '
              'but start from independently computed prefixes. The paired KID reuses the same 400 independent '
              'training anchors as development160. All intervals condition on the realized inference noise. '
              'Category and alternating execution order coincide on this panel.'),immutable=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study', choices=('shrink','step'))
    args=p.parse_args()
    summarize(SHRUNK if args.study=='shrink' else VERIFY)
