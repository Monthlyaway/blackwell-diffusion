"""Replay one additional physical query chosen by interpolating measured FID or generated features."""
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import svdvals

from pixart_last_step_fit import read
from search_fid_features import ROOT, digest, fid_terms
from search_gains import record

OUT = ROOT/'results/reports/physical_fid_proposals'
TRACE = ROOT/'results/reports/direct_fid_query_cost/trace.json'
PIX = ROOT/'results/pixart/trajectory_query_map_v1/result.json'


def feature(path, expected, rows=None):
    if digest(path)!=expected:
        raise ValueError(f'Feature file changed at {path}')
    with np.load(path,allow_pickle=False) as f:
        ids = f['ids'].tolist()
        x = f['features'].astype(np.float64)
    if (rows is not None and ids!=rows) or x.shape!=(len(ids),2048) or not np.isfinite(x).all():
        raise ValueError(f'Invalid physical feature bank at {path}')
    return ids,x


def inputs(model):
    points,banks,scores = [],[],[]
    if model=='pixart':
        obs=read(PIX)
        origin=ROOT/'results/pixart/trajectory_gain_fid_v1/search/features/reference.npz'
        ids,real=feature(origin,obs['reference_sha256'])
        for entry in obs['points'].values():
            points.append(entry['gains'])
            scores.append(entry['scores']['matched100'])
            banks.append(feature(ROOT/entry['source'],entry['feature_sha256'],ids)[1])
    else:
        trace=read(TRACE)['models'][model]['trace']
        base=ROOT/('results/flux_dev' if model=='dev' else 'results/flux')/'direct_fid_gains_v1'
        origin=base/'search/real.npz'
        src=trace[0]['source']
        refhash=read(ROOT/src['folder']/'fid.json')['ref_features_sha256']
        ids,real=feature(origin,refhash)
        for row in trace:
            points.append(row['gains'])
            scores.append(row['measured_fid'])
            src=row['source']
            banks.append(feature(ROOT/src['folder']/'features.npz',src['sha256']['features.npz'],ids)[1])
    actual=np.array([fid_terms(x,real)['fid'] for x in banks])
    if len(points)!=9 or not np.allclose(actual,scores,atol=1e-7,rtol=0):
        raise ValueError(f'{model} requires nine verified image queries')
    return np.array(points),np.stack(banks),real,actual


class InterpolatedFID:
    """Exact ordinary FID of a weighted sum of paired feature rows, via precomputed small Gram matrices."""
    def __init__(self,banks,real):
        means=banks.mean(1)
        rmean=real.mean(0)
        self.dmu=means-rmean
        z=(banks-means[:,None,:])/np.sqrt(len(real)-1)
        r=(real-rmean)/np.sqrt(len(real)-1)
        self.trace=z.reshape(len(z),-1)@z.reshape(len(z),-1).T
        self.real_trace=float(np.vdot(r,r))
        self.cross=z@r.T

    def __call__(self, w):
        m=w@self.dmu
        cross=np.tensordot(w,self.cross,axes=1)
        return float(m@m+w@self.trace@w+self.real_trace-2*svdvals(cross,check_finite=False).sum())


def replay(points, banks, real, actual):
    grid=(points-points.min(0))/np.ptp(points,axis=0)
    distances=np.square(grid[:,None]-grid[None,:]).sum(2)
    if len(np.unique(points,axis=0))!=len(points):
        raise ValueError('Duplicate physical coordinate')
    interp=InterpolatedFID(banks,real)
    if not np.allclose([interp(w) for w in np.eye(len(points))],actual,rtol=0,atol=1e-7):
        raise ValueError('Gram and original FID disagree')
    policies=('scalar','feature')
    experiments=[]
    for sample in combinations(range(1,len(points)),4):
        seen=np.array((0,*sample))
        unobserved=np.array(sorted(set(range(len(points)))-set(seen)))
        predictions={p:[] for p in policies}
        for i in unobserved:
            w=np.zeros(len(points))
            inv=1/distances[i,seen]
            w[seen]=inv/inv.sum()
            predictions['scalar'].append(float(w@actual))
            predictions['feature'].append(interp(w))
        best=actual[unobserved].min()
        current=actual[seen].min()
        result=dict(seen=seen.tolist(), candidates=unobserved.tolist(), current=float(current))
        for p in policies:
            y=np.array(predictions[p])
            pick=int(unobserved[np.argmin(y)])
            result[p]=dict(picked=pick, predicted=y.tolist(), actual=float(actual[pick]),
                           mae=float(np.abs(y-actual[unobserved]).mean()), regret=float(actual[pick]-best),
                           gain=float(max(0,current-actual[pick])))
        result['random']=dict(regret=float((actual[unobserved]-best).mean()),
                              gain=float(np.maximum(0,current-actual[unobserved]).mean()))
        experiments.append(result)
    return dict(coordinates=points.tolist(), measured_fid=actual.tolist(), n=len(real),
                mean={p:{m:float(np.mean([r[p][m] for r in experiments])) for m in experiments[0][p] if m in ('mae','regret','gain')}
                      for p in (*policies,'random')}, cases=experiments)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    plan=dict(models=['pixart','schnell','dev'], inputs={str(p.relative_to(ROOT)):digest(p) for p in (PIX,TRACE)},
              script=digest(Path(__file__)), experiment='Retrospective replay of all 70 subsets containing base and four of eight probes. '
              'Choose one of four unseen parameter locations by normalized inverse squared distance between coordinates. Normalize each axis '
              'by its range over the finite available design. Apply precisely the same nonnegative weights either to the five scalar FIDs '
              'or to the five paired feature banks, calculating exact ordinary FID for that prediction. Reveal the actual score of just the selected next point. '
              'Compare error, regret to the best unused query, and realized gain over the five observed points, including the exact uniform-random expectation.',
              limits='Locations were measured by preceding adaptive studies. Folds share data and a single realization per point. '
              'The target is search-set physical FID; this replay does not estimate deployment FID or an independent statistical significance.')
    record(OUT/'design.json',plan,immutable=True)
    for model in plan['models']:
        result=replay(*inputs(model))
        record(OUT/(model+'.json'),dict(design_sha256=digest(OUT/'design.json'),**result),immutable=True)
        print(model,result['mean'],flush=True)
