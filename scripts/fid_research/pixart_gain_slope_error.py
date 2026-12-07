"""Decompose the error of image-FID gain slopes using the two actually rendered physical perturbations."""
import argparse
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import torch

import pixart_gain_finite_difference as fd
from compare_flux_supervisors import read_feature
from pixart_fid_cotangent import fid_cotangent
from pixart_trajectory_metric import training_reference
from pixart_trajectory_panel import load
from pixart_terminal_gradient import digest,record

OUT=fd.parent.OUT.parent/'trajectory_gain_slope_error_v1'
HORIZONS=(1,2,4,8,12,16,20)


def register():
    spec,panels=load()
    path=OUT/'design.json'
    plan=dict(parent=digest(fd.parent.OUT/'protocol.json'),finite=digest(fd.OUT/'protocol.json'),
        source=digest(Path(__file__)),fit=spec['panels']['fit']['manifest'],real=spec['real2500'],
        h=fd.H,horizons=list(HORIZONS),
        attribution='For each physical +/− axis, integrate the feature derivative of FID along the straight line between the '
                    'two actual endpoint feature matrices. The dot with each row displacement divided by 2h assigns the total '
                    'finite FID slope to prompts. Check sum vs exact FID endpoints. Compare this attribution with a single '
                    'center FID cotangent applied to the same finite physical feature secant, and with each truncated center STE. '
                    'Separate STE-minus-projected feature slope from projected-minus-physical slope; all steps/axes reported. '
                    'These are finite-perturbation comparisons at h=.125, not predictions at infinitesimal step size. '
                    'Every row uses the same finite-sample FID40/2500 dataset; no held-out selection or weights are changed.')
    if path.exists():
        if fd.read(path)['plan']!=plan:
            raise ValueError('Slope-error analysis changed')
    else:
        if (fd.OUT/'fit/execution.json').exists() or (fd.parent.OUT/'fit/execution.json').exists():
            raise ValueError('Register before either FID40 fit')
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),plan=plan),immutable=True)
    return spec,panels['fit']


def row_secants(minus,plus,reference,h,expected):
    v=plus.astype(np.float64)-minus
    for n in (8,16,32,64):
        nodes,weights=np.polynomial.legendre.leggauss(n)
        attribution=np.zeros(len(v))
        for t,w in zip((nodes+1)/2,weights/2,strict=True):
            _,grad=fid_cotangent(minus+t*v,reference)
            attribution+=w*np.einsum('ij,ij->i',grad,v)/(2*h)
        error=abs(attribution.sum()-expected)
        if error <= 1.e-5*max(1.,abs(expected)):
            return attribution,n,float(error)
    raise ArithmeticError('Feature attribution does not reconstruct the observed physical slope')


def comparison(predicted,exact):
    p=np.asarray(predicted,dtype=np.float64)
    y=np.asarray(exact,dtype=np.float64)
    if p.shape!=y.shape or p.ndim!=2 or p.shape[1]!=2 or not np.isfinite([p,y]).all():
        raise ValueError('Expected two finite gain slopes per prompt')
    def cosine(a,b):
        length=np.linalg.norm(a)*np.linalg.norm(b)
        return float(np.dot(a,b)/length) if length else None
    overall=p.sum(0)
    target=y.sum(0)
    angles=[cosine(a,b) for a,b in zip(p,y,strict=True)]
    valid=[v for v in angles if v is not None]
    return dict(summed=overall.tolist(),target=target.tolist(),signed_sum_error=(overall-target).tolist(),
                summed_cosine=cosine(overall,target),summed_l2_error=float(np.linalg.norm(overall-target)),
                per_row_l2_rmse=float(np.sqrt(np.mean(np.sum((p-y)**2,axis=1)))),
                per_row_cosine_median=float(np.median(valid)) if valid else None,
                per_row_nonzero=len(valid),both_coordinates_same_sign=int(np.all(np.sign(p)==np.sign(y),axis=1).sum()))


def analyze():
    spec,rows=register()
    fit=fd.parent.OUT/'fit/completion.json'
    peers=fd.OUT/'fit/completion.json'
    summary=fd.read(peers)
    center_receipt=fd.read(fd.parent.OUT/'fit_center_features.json')
    center,_=read_feature(fd.parent.OUT/'fit_center_features.npz',rows,center_receipt['archive_sha256'],center_receipt['source'])
    if fd.sha_tensor(torch.from_numpy(center))!=fd.read(fit)['features'] or fd.read(fit)['features']!=summary['center_features']:
        raise ValueError('Center features differ')
    r=training_reference(rows)
    f0,cot=fid_cotangent(center,r)
    if (abs(f0-summary['center_fid'])>1e-7 or fd.sha_tensor(torch.from_numpy(cot))!=summary['cotangent_sha256']
            or fd.sha_tensor(torch.from_numpy(r))!=summary['real_features']):
        raise ValueError('Changed empirical FID or cotangents')
    steps=[]
    for row,d in zip(rows,cot,strict=True):
        rec=fd.read(fd.parent.OUT/'fit/gradients'/(row['filename']+'.json'))
        if rec['id']!=row['id'] or rec['cotangent']!=fd.sha_tensor(torch.from_numpy(d)):
            raise ValueError('Mismatched per-prompt STE')
        steps.append(rec['trajectory_audit']['per_step_gains'])
    steps=np.array(steps,dtype=np.float64)
    if steps.shape!=(40,20,2) or not np.isfinite(steps).all():
        raise ValueError('Incomplete center trajectory gradients')
    exact,projected,diagnostics=[],[],[]
    ex=fd.read(fd.OUT/'fit/execution.json')
    arrays={}
    for arm in fd.PROBES:
        key=ex['aliases'][arm]
        archive=fd.OUT/'fit/features'/(key+'.npz')
        arrays[arm],_=read_feature(archive,rows,summary['endpoint_archives'][arm],dict(run=summary['run'],source=key,
                physical_sha256=summary['physical'][arm],ordered_receipts_sha256=summary['ordered_receipts_sha256'],**spec['scorer']))
        if fd.sha_tensor(torch.from_numpy(arrays[arm]))!=summary['endpoint_features'][arm]:
            raise ValueError('Physical endpoint differs')
    for i,(minus,plus) in enumerate(zip(fd.PROBES[::2],fd.PROBES[1::2],strict=True)):
        truth=summary['fid_secant']['components'][i]
        g,n,error=row_secants(arrays[minus],arrays[plus],r,fd.H,truth)
        exact.append(g)
        delta=(arrays[plus].astype(np.float64)-arrays[minus])/(2*fd.H)
        projected.append(np.einsum('ij,ij->i',cot,delta))
        diagnostics.append(dict(axis=['K','V'][i],quadrature_nodes=n,reconstruction_error=error))
    y=np.stack(exact,axis=1)
    q=np.stack(projected,axis=1)
    if not np.allclose(q.sum(0),summary['projected_feature_secant']['components'],atol=1e-6):
        raise ValueError('Center feature secant mismatch')
    stats={}
    for horizon in HORIZONS:
        truncated=steps[:,-horizon:,:].sum(axis=1)
        stats[str(horizon)]=dict(versus_physical=comparison(truncated,y),
                                 versus_center_feature_secant=comparison(truncated,q))
    record(OUT/'result.json',dict(design=digest(OUT/'design.json'),parent_fit=digest(fit),physical_fit=digest(peers),
        horizon_stats=stats,feature_metric_linearization=comparison(q,y),quadrature=diagnostics,
        ids=[row['id'] for row in rows],physical_attribution=y.tolist(),center_feature_attribution=q.tolist(),
        elapsed_scope='CPU analysis of fixed physical images and already computed STEs.'),immutable=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('register','analyze'))
    register() if p.parse_args().stage=='register' else analyze()
