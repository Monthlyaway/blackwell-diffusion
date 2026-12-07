"""Conditional ordinary-deployment FID5000 for the previously chosen static PixArt K/V gains."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, eigvalsh
from scipy.stats import t
import torch

from audit_next_round_data import lexical
from compare_flux_supervisors import read_feature
from flux_final5000 import MANIFEST, final_rows
from paired_fid_sensitivity import _psd_eigenvalues
import pixart_kv_fid_search as study
from pixart_kv_fid_panel import register
import pixart_text_kv_calibrate as fit
from pixart_terminal_gradient import digest, record
from pixart_last_step_fit import read

OUT = study.OUT.parent/'masked_kv_final5000_v1'
BASE,MIXED = study.BASE,study.MIXED
ROLES = [BASE,'fid',MIXED]
PAIRS = [('fid',BASE),('fid',MIXED),(BASE,MIXED)]


def prepare():
    parent,query,confirm = register()
    rows = final_rows()
    fit_plan = read(fit.OUT/'protocol.json')
    split_hash = {}
    previous = query+confirm
    for key in ('fit','diagnostic'):
        path = fit.OUT/(key+'_manifest.json')
        split_hash[key] = digest(path)
        if split_hash[key] != fit_plan[key+'_manifest_sha256']:
            raise ValueError('Changed K/V fit or diagnostic panel')
        previous += read(path)
    ids = {r['id'] for r in rows}
    if ids.intersection(r['id'] for r in previous) or {lexical(r['prompt']) for r in rows}.intersection(lexical(r['prompt']) for r in previous):
        raise ValueError('Final prompts overlap the K/V training or screening data')
    labels = study.groups(rows)
    if any(sorted(Counter(r['category'] for r,l in zip(rows,labels) if g==l).values()) != [50]*10 for g in range(10)):
        raise ValueError('Expected ten balanced 500-row deletion groups')
    paths = [Path(__file__).resolve(), Path(study.__file__), Path(fit.__file__), Path(__file__).with_name('flux_final5000.py'),
             study.ROOT/'scripts/paired_fid_sensitivity.py',study.ROOT/'scripts/search_fid_features.py']
    spec = dict(n=5000,model='PixArt-Σ',settings=parent['settings'],scorer=parent['scorer'],roles=ROLES,
        candidates=parent['candidates'],final_manifest_sha256=digest(MANIFEST),ordered_ids_sha256=study.objhash([r['id'] for r in rows]),
        labels_sha256=study.objhash(labels.tolist()),archive_sha256=parent['archive_sha256'],
        parent_protocol_sha256=digest(study.OUT/'protocol.json'),parent_implementation_sha256=digest(study.OUT/'implementation.json'),
        calibration_protocol_sha256=digest(fit.OUT/'protocol.json'),calibration_manifests_sha256=split_hash,
        gate='Frozen FID200 winner has different packed native weights from SVD32, FID800 winner minus SVD32 is strictly negative, '
             'and winner median latency is at most 1.05 times SVD32. No final images on nonpromotion.',
        deployment='Generate all three arms afresh at batch 1 with the original matched seeds, frozen weights, and common 5000 MJHQ references. '
                   'Baseline and selected models use 280 native projections; text K/V BF16 control uses 224 native projections.',
        timing='Alternate all three installed arms on final prompts [:13] using the registered randomized warmup and timed orders. '
               'Three warmups, ten separate synchronized ordinary calls per arm, exclude weight installation and PNG I/O.',
        uncertainty='Exact plug-in clean FID from 2048-D float64 feature covariances and one shared symmetric PSD reference square root per panel. '
                    'Recompute all three FIDs on ten balanced paired omissions of 50 rows per category; two-sided t(9) intervals, fixed seeds.',
        sources={str(p.relative_to(study.ROOT)):digest(p) for p in paths})
    lock = OUT/'protocol.json'
    if lock.exists():
        saved=read(lock)
        spec['registration']=saved['registration']
        if saved!=spec:
            raise ValueError('Final K/V registration changed')
    else:
        blocked=[study.OUT/'search/features',study.OUT/'selection.json',study.OUT/'confirm/execution.json',
                 study.OUT/'completion.json',OUT/'selection.json',OUT/'execution.json']
        if any(p.exists() for p in blocked):
            raise ValueError('Register before any FID200 scoring, final selection or independent generation')
        spec['registration']=dict(utc=datetime.now(timezone.utc).isoformat(),
            calibration_complete=(fit.OUT/'completion.json').is_file(),search_generation_started=(study.OUT/'search/execution.json').is_file(),
            completed_search_prompt_receipts=len(list((study.OUT/'search/rows').glob('*.json'))),
            search_scoring_started=False,search_winner_available=False,confirmation_generation_started=False)
        record(lock,spec,immutable=True)
    return spec,rows,query,confirm


def gate(distinct, selected, baseline, selected_seconds, baseline_seconds):
    if not np.isfinite([selected,baseline,selected_seconds,baseline_seconds]).all() or min(selected_seconds,baseline_seconds)<=0:
        raise ValueError('Invalid matched FID or latency')
    return bool(distinct and selected<baseline and selected_seconds<=1.05*baseline_seconds)


def fit_weights():
    done = read(fit.OUT/'completion.json')
    if (done['status']!='measured' or done['native_layer_count']!=56 or done['diagnostic_count']!=60
            or any(done[k]!=digest(fit.OUT/f) for k,f in [('protocol_sha256','protocol.json'),('fit_sha256','fit.json'),
                      ('checkpoint_sha256','weights.safetensors'),('native_contract_sha256','native_contract.json')])):
        raise ValueError('Changed calibration checkpoint or completion')
    vals = fit.load_calibration()
    return study.candidate_weights({k:v[0] for k,v in vals.items()},{k:v[1] for k,v in vals.items()})


def verify_parent(stage, rows, arms, report, spec, physical, aliases):
    folder = study.OUT/stage
    run = digest(folder/'execution.json')
    ex = read(folder/'execution.json')
    parent = read(study.OUT/'protocol.json')
    if (stage!=ex['stage'] or ex['arms']!=arms or ex['protocol_sha256']!=spec['parent_protocol_sha256']
            or ex['implementation_sha256']!=spec['parent_implementation_sha256'] or ex['fit_sha256']!=digest(fit.OUT/'completion.json')
            or ex['archive_sha256']!=spec['archive_sha256'] or ex['manifest_sha256']!=parent[stage+'_manifest_sha256']
            or ex['reference_sha256']!=parent[stage+'_reference_ordered_sha256'] or ex['native_config_sha256']!=digest(study.CONFIG)
            or ex['aliases']!=aliases or ex['packed_weights']!=physical or '5090' not in ex['gpu']
            or ex['matmul_tf32']!=spec['settings']['generation_matmul_tf32'] or ex['cudnn_tf32']!=spec['settings']['generation_cudnn_tf32']):
        raise ValueError('K/V search or gate conditions changed')
    _, actual = study.measure(folder,rows,arms,run,spec['scorer'])
    if (any(report[k]!=v for k,v in actual.items() if k!='scores') or set(actual['scores'])!=set(report['scores'])
            or any(abs(report['scores'][a]['fid']-row['fid'])>1e-7 for a,row in actual['scores'].items())):
        raise ValueError('Gate is inconsistent with the frozen generated images')
    return ex


def freeze(spec,query,confirm):
    weights,aliases,physical=fit_weights()
    sel = read(study.OUT/'selection.json')
    scored = read(study.OUT/'confirmation.json')
    ending = read(study.OUT/'completion.json')
    timing = read(study.OUT/'latency.json')
    verify_parent('search',query,list(weights),sel,spec,physical,aliases)
    winner = min(study.POINTS,key=lambda a:sel['scores'][aliases[a]]['fid'])
    chosen = aliases[winner]
    roles={BASE:BASE,'fid':chosen,MIXED:MIXED}
    arms=list(dict.fromkeys(roles.values()))
    ex = verify_parent('confirm',confirm,arms,scored,spec,physical,aliases)
    run=digest(study.OUT/'confirm/execution.json')
    parent_files={f:digest(study.OUT/(f+'.json')) for f in ('selection','confirmation','latency','completion')}
    if (sel['selected']!=winner or sel['winner']!=chosen or sel['aliases']!=aliases or sel['physical_sha256']!=physical
            or sel['gains']!=list(study.POINTS[winner]) or scored['roles']!=roles or scored['median_seconds']!=timing['median_seconds']
            or ending['status']!='measured' or ending['n']!=800 or ending['run']!=scored['run'] or ending['unique_arms']!=len(arms)
            or ending['selection_sha256']!=scored['selection_sha256'] or ex['selection_sha256']!=parent_files['selection']
            or ending['selection_sha256']!=parent_files['selection'] or ending['confirmation_sha256']!=parent_files['confirmation']
            or ending['latency_sha256']!=scored['latency_sha256'] or ending['latency_sha256']!=parent_files['latency']):
        raise ValueError('K/V winner or matched gate changed')
    study.validate_timing(timing,arms,confirm,run,study.timing_order(confirm,arms))
    f,s=[{r:values[a] for r,a in roles.items()} for values in
         ({a:v['fid'] for a,v in scored['scores'].items()},timing['median_seconds'])]
    advance=gate(physical[chosen]!=physical[BASE],f['fid'],f[BASE],s['fid'],s[BASE])
    decision=dict(advance=advance,roles=roles,winner=winner,gains=sel['gains'],fid800=f,seconds800=s,delta=f['fid']-f[BASE],
        latency_ratio=s['fid']/s[BASE],weights_sha256={a:physical[a] for a in dict.fromkeys(roles.values()) if a!=MIXED},
        fit_checkpoint_sha256=digest(fit.OUT/'weights.safetensors'),protocol_sha256=digest(OUT/'protocol.json'),
        parent_files_sha256=parent_files)
    return decision,weights


def gaussian_scores(banks,real,rows):
    """Exact sample-covariance FID for all arms using the same feature-space reference root."""
    r=real[rows].astype(np.float64,copy=False)
    mu_r=r.mean(0)
    z=(r-mu_r)/np.sqrt(len(r)-1)
    cov=z.T@z
    val,vec=eigh(cov,check_finite=False)
    root=(vec*np.sqrt(_psd_eigenvalues(val)))@vec.T
    result={}
    for name,bank in banks.items():
        x=bank[rows].astype(np.float64,copy=False)
        mu=x.mean(0)
        xc=(x-mu)/np.sqrt(len(x)-1)
        cx=xc.T@xc
        sandwich=root@cx@root
        eig=eigvalsh((sandwich+sandwich.T)*.5,check_finite=False)
        means=float(np.square(mu-mu_r).sum())
        covariance=float(cx.trace()+cov.trace()-2*np.sqrt(_psd_eigenvalues(eig)).sum())
        result[name]=dict(fid=means+covariance,mean_squared_distance=means,covariance_distance=covariance)
    return result


def estimates(banks,real,labels,roles):
    sizes=Counter(labels.tolist())
    if len(labels)!=len(real) or set(sizes)!=set(range(10)) or len(set(sizes.values()))!=1 or any(len(v)!=len(real) for v in banks.values()):
        raise ValueError('Unmatched final feature arrays or delete groups')
    full=gaussian_scores(banks,real,slice(None))
    drop=[gaussian_scores(banks,real,labels!=g) for g in range(10)]
    contrasts={}
    for a,b in PAIRS:
        ca,cb=roles[a],roles[b]
        delta=full[ca]['fid']-full[cb]['fid']
        d=np.asarray([v[ca]['fid']-v[cb]['fid'] for v in drop])
        se=float(np.sqrt(.9*np.square(d-d.mean()).sum()))
        width=float(t.ppf(.975,9))*se
        contrasts[a+'_minus_'+b]=dict(candidate=ca,control=cb,delta=delta,delete_group_deltas=d.tolist(),se=se,
                                       approximate_t95=[delta-width,delta+width])
    return dict(scores=full,deleted_scores=drop,contrasts=contrasts)


def banks_for(rows,arms,run,scorer,deployment=None):
    folder=OUT/'ordinary'
    order=study.orders(rows,arms,'masked-kv/final5000')
    receipts=[]
    pngs={a:[] for a in arms}
    for i,r in enumerate(rows):
        receipts.append(study.row_images(folder,r,order[r['id']],run,deployment))
        saved=read(folder/'rows'/(r['filename']+'.json'))['images']
        for a in arms:
            pngs[a].append(saved[a])
        if deployment is not None and (i+1)%100==0:
            print('K/V final',i+1,'/',len(rows),flush=True)
    receipt=study.objhash(receipts)
    ev=study.ImageEvaluator(device='cuda',batch_size=8) if deployment is not None else None
    banks,hashes={},{}
    for a in ['reference',*arms]:
        files=[Path(r['reference_image']) if a=='reference' else folder/'images'/a/(r['filename']+'.png') for r in rows]
        h=[digest(p) for p in files] if a=='reference' else pngs[a]
        meta=dict(run=run,source=a,ordered_receipts_sha256=receipt)
        path=folder/'features'/(a+'.npz')
        if ev is not None:
            with study.score_precision():
                study.cache_features(path,ev,rows,files,scorer,meta)
        hashes[a]=digest(path)
        banks[a],_=read_feature(path,rows,hashes[a],dict(scorer,**meta,image_hashes=h))
    return banks,dict(ordered_receipts_sha256=receipt,order_sha256=study.objhash(order),feature_sha256=hashes)


def measured(spec,rows,decision,weights):
    if torch.cuda.get_device_capability()!=(12,0) or '5090' not in torch.cuda.get_device_name():
        raise ValueError('Native K/V final requires an RTX 5090')
    study.exclusive()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=spec['settings']['generation_matmul_tf32']
    torch.backends.cudnn.allow_tf32=spec['settings']['generation_cudnn_tf32']
    # Revalidate the exact native source states and model bytes at final installation.
    parent,_,_=register()
    if study.bind(parent)!=spec['parent_implementation_sha256'] or study.complete_references(rows)!=spec['archive_sha256']:
        raise ValueError('Final native source or MJHQ archive changed')
    cache=study.encode_manifest('pixart',rows,encoder_override=str(study.T5))
    roles=decision['roles']
    arms=list(roles.values())
    if len(set(arms))!=3:
        raise ValueError('Final promotion requires distinct fitted weights')
    deployment=study.Deployment({a:weights[a] for a in arms if a!=MIXED},mixed=True)
    record(OUT/'execution.json',dict(protocol_sha256=digest(OUT/'protocol.json'),selection_sha256=digest(OUT/'selection.json'),
           gpu=torch.cuda.get_device_name(),roles=roles,arms=arms,weights_sha256=decision['weights_sha256'],
           embeddings_sha256=study.objhash([digest(cache/(study.encoder_cache_key(r)+'.pt')) for r in rows]),
           references_sha256=study.objhash([digest(Path(r['reference_image'])) for r in rows])),immutable=True)
    run=digest(OUT/'execution.json')
    banks,proof=banks_for(rows,arms,run,spec['scorer'],deployment)
    times=study.benchmark(OUT,deployment,rows,arms,run)
    ref=banks.pop('reference')
    summary=estimates(banks,ref,study.groups(rows),roles)
    record(OUT/'confirmation.json',dict(n=len(rows),run=run,roles=roles,**proof,**summary,median_seconds=times,
           selection_sha256=digest(OUT/'selection.json'),latency_sha256=digest(OUT/'latency.json')),immutable=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare',action='store_true')
    args=p.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec,rows,query,confirm=prepare()
        if args.prepare:
            return
        decision,weights=freeze(spec,query,confirm)
        record(OUT/'selection.json',decision,immutable=True)
        end=dict(protocol_sha256=digest(OUT/'protocol.json'),selection_sha256=digest(OUT/'selection.json'),
                 status='not_advanced',n=0)
        if decision['advance']:
            measured(spec,rows,decision,weights)
            end.update(status='measured',n=len(rows),run=digest(OUT/'execution.json'),
                       confirmation_sha256=digest(OUT/'confirmation.json'),latency_sha256=digest(OUT/'latency.json'))
        record(OUT/'completion.json',end,immutable=True)


if __name__=='__main__':
    main()
