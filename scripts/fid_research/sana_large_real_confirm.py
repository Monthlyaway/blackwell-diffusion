"""Evaluate the frozen SANA FID128/2500 gain choice on the original matched 256-prompt deployment panel."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from audit_next_round_data import lexical
from fit_stable_search import ieee_scoring, measure
import gain_real_reference as training
from paired_fid_sensitivity import paired_sensitivity
from sana_radius_holdout import validate_time
import sana_radius_supervisor as original
from search_fid_features import digest, fid_terms
from search_flux_gains import BASE, ROOT, exclusive, load_manifest, save
from search_gains import Experiment

OUT = ROOT/'results/sana/large_real_supervisor_confirm256_v1'
SELECTORS = training.OUT/'selectors.json'
CANDIDATE = 'FID128_2500'
CONTROLS = ['query_FID','baseline','anchored_KID_U']
SEED = 20261206


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare():
    read = original.read
    selector = read(SELECTORS)
    measured = selector['results']['sana']
    verification = read(original.OUT/'confirmation.json')
    source = read(original.SOURCE/'source.json')
    rows,search = load_manifest(original.CONFIRM),load_manifest(original.SEARCH)
    bank_rows = read(training.REAL/'manifest.json')
    target = training.real_bank(bank_rows)
    features,_,matched,proof = training.inputs('sana')
    points = list(features)
    large = [fid_terms(features[p],target)['fid'] for p in points]
    chosen = points[int(np.argmin(large))]
    e = read(original.OUT/'selection.json')
    old = read(original.SOURCE/'design.json')
    require(proof==measured['source_sha256'] and digest(Path(training.__file__))==selector['source_sha256'] and
            digest(training.CACHE)==selector['training_real_sha256'] and target.shape==(2500,2048) and
            measured['points']==[list(k) for k in points] and np.allclose(np.array(large)-large[0],measured['full_reference_delta'],atol=1.e-6,rtol=0) and
            list(chosen)==measured['fresh_reference_winner']==[1.,1.0625] and
            measured['matched_reference_winner']==list(min(matched,key=matched.get))==e['winners']['query_FID'],
            'Realized training FID or the physical winner differs from its frozen measurement')
    require(verification['complete'] and verification['rows_sha256']==original.row_hash(rows) and
            verification['count']==len(rows)==256 and len(search)==128 and
            digest(original.CONFIRM)==old['confirmation_sha256'] and digest(original.SEARCH)==old['search_sha256'] and
            verification['selection_sha256']==digest(original.OUT/'selection.json') and
            all(digest(ROOT/p)==h for p,h in e['source_proofs'].items()), 'Changed SANA search or development controls')
    for name in ('id','prompt'):
        canon = lexical if name=='prompt' else str
        q = {canon(r[name]) for r in rows}
        require(len(q)==len(rows) and not q & {canon(r[name]) for r in search+bank_rows},'Development overlaps training')
    roles = {CANDIDATE:list(chosen), 'query_FID':e['winners']['query_FID'], 'baseline':list(BASE),'anchored_KID_U':e['winners']['anchored_KID_U']}
    require(verification['roles']==dict(baseline=original.label(BASE),**{k:original.label(v) for k,v in e['winners'].items()}) and
            len(set(map(tuple,roles.values())))==4,'Expected four distinct physical deployments')
    require(verification['original_confirmation_sha256']==digest(original.SOURCE/'confirmation.json') and
            verification['original_latency_sha256']==digest(original.SOURCE/'latency.json'),'Changed earlier confirmation')
    real,refsha = original.real_features('confirm',rows,source['feature_policy'])
    require(refsha==verification['real_features_sha256'],'Confirmation references changed')
    matrices,scores = {},{}
    for role in CONTROLS:
        point = roles[role]
        key = original.label(point)
        old_arm = verification['scores'][key]
        origin = original.OUT if role=='anchored_KID_U' else original.SOURCE
        require(ROOT/old_arm['source']==origin and digest(origin/'source.json')==digest(original.SOURCE/'source.json'), 'Changed baseline source')
        features,terms,score = original.candidate_features(origin,'confirm',rows,point,real)
        require(old_arm['gains']==point and score['features_sha256']==old_arm['features_sha256'] and
                abs(terms['fid']-old_arm['fid'])<1e-7,'Changed control score')
        matrices[role] = features
        scores[role] = dict(**old_arm,cache=str((origin/'confirm'/key/'features.npz').relative_to(ROOT)))
    manifest = OUT/'protocol.json'
    initial = OUT/'initial_protocol.json'
    spec = dict(model='SANA-1.6B',resolution=1024,steps=20,guidance=4.5,batch_size=1,roles=roles,
        search128_rows_sha256=original.row_hash(search),search_real_bank_sha256=digest(training.CACHE),search_winner_sha256=digest(SELECTORS),
        holdout_manifest_sha256=digest(original.CONFIRM),holdout_rows_sha256=original.row_hash(rows),control_source_sha256=digest(original.SOURCE/'source.json'),
        controls_confirmation_sha256=digest(original.OUT/'confirmation.json'),controls_selection_sha256=digest(original.OUT/'selection.json'),
        scores_reused=scores,reference_features_sha256=refsha,feature_policy=source['feature_policy'],training_fid=large,
        primary='Standard FID256 of the FID128/2500 choice minus the matched FID128/128 choice. Also report candidate minus SVD32 and anchored KID.',
        timing='Paired prompt blocks in all four ordinary native configurations on the same first 13 search rows. Three warmups and ten '
            'synchronized batch-one calls per setting. Cached embeddings, denoising, VAE and PIL; exclude PNG write, scoring and gain packing.',
        uncertainty='Eight equal paired delete-groups, PCG64(20261206), t(7) sensitivity interval on candidate minus each comparator. Fixed diffusion seeds.',
        scope='Existing three development control scores were known before registration. The fourth physical checkpoint is frozen by training FID128/2500. '
              'Validation takes the exact same ordered 256 rows, seeds and 256 real MJHQ images as the controls. There is no fit on these rows.',
        packages={name:version(name) for name in ('torch','triton','nunchaku','numpy','scipy','pillow','diffusers','clean-fid')},
        registration_history=dict(initial_sha256=digest(initial), amendment='Before rendering, replace the stable-search package list with the actual ordinary-deployment software versions.') if initial.exists() else None,
        implementation={p.name:digest(p) for p in (Path(__file__),Path(original.__file__),Path(training.__file__),
            Path(__file__).with_name('fit_stable_search.py'),Path(__file__).with_name('pilot_deterministic_down.py'),Path(__file__).with_name('search_gains.py'),
            ROOT/'scripts/search_fid_features.py',ROOT/'scripts/paired_fid_sensitivity.py')})
    if manifest.exists():
        require(read(manifest)['design']==spec,'Changed SANA large-real confirmation design')
    else:
        key = original.label(chosen)
        require(not any((r/'confirm'/key).exists() for r in (OUT,original.SOURCE,original.OUT)) and
                not (OUT/'latency.json').exists(),'Register before measuring this candidate on the development set')
        save(manifest,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=spec),immutable=True)
    return spec,rows,search,real,matrices,scores


def run(spec,rows,search,real,matrices,scores):
    exclusive()
    require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name() and
            torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32, 'Changed SANA hardware or generation precision')
    source = original.read(original.SOURCE/'source.json')
    protocol_hash = digest(OUT/'protocol.json')
    exp = Experiment('sana',OUT,Path(source['source']))
    require(len(exp.layers)==200 and digest(OUT/'source.json')==spec['control_source_sha256'], 'New deployment differs from SVD32 source')
    point = spec['roles'][CANDIDATE]
    folder = OUT/'confirm'/original.label(point)
    marker = folder/'deployment.json'
    require(marker.exists() or not (folder/'images').is_dir() or not any((folder/'images').iterdir()),'Unregistered candidate PNGs')
    save(marker,dict(protocol_sha256=protocol_hash,source_sha256=spec['control_source_sha256'],gains=point,count=len(rows)),immutable=True)
    with ieee_scoring(exp):
        exp.run('confirm',rows,point,real)
    matrix,terms,score = original.candidate_features(OUT,'confirm',rows,point,real)
    matrices[CANDIDATE] = matrix
    scores[CANDIDATE] = dict(fid=terms['fid'],features_sha256=score['features_sha256'],source=str(OUT.relative_to(ROOT)),
                             gains=point,cache=str((folder/'features.npz').relative_to(ROOT)))
    tp = OUT/'latency.json'
    if not tp.exists():
        values = measure(exp,spec['roles'].values(),search)
        save(tp,dict(protocol_sha256=protocol_hash,warmup=3,repeats=10,
             measurements={role:values[original.label(g)] for role,g in spec['roles'].items()}),immutable=True)
    benchmark = original.read(tp)
    require(benchmark['protocol_sha256']==protocol_hash and benchmark['warmup']==3 and benchmark['repeats']==10 and
            set(benchmark['measurements'])==set(spec['roles']),'Changed SANA timing assignments')
    times = {k:validate_time(v,search) for k,v in benchmark['measurements'].items()}
    contrasts = {}
    for ctrl in CONTROLS:
        stats = paired_sensitivity(matrices[CANDIDATE],matrices[ctrl],real,8,SEED)
        stats.pop('omitted_indices')
        require(abs(stats['full']['difference']-(scores[CANDIDATE]['fid']-scores[ctrl]['fid']))<1.e-7, 'Paired FID disagrees with cached scores')
        contrasts[ctrl] = stats
    result = dict(complete=True, count=len(rows), design_sha256=protocol_hash,selection_sha256=spec['search_winner_sha256'],
         rows_sha256=original.row_hash(rows),roles=spec['roles'],scores=scores,primary_control='query_FID',paired_candidate_minus=contrasts,
         real_features_sha256=spec['reference_features_sha256'],latency_sha256=digest(tp),
         median_seconds={role:v['median_seconds'] for role,v in times.items()})
    save(OUT/'confirmation.json',result,immutable=True)
    print('SANA',scores[CANDIDATE],{k:(v['full']['difference'],v['approximate_t95']) for k,v in contrasts.items()},flush=True)


if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--prepare',action='store_true')
    prepared = args.parse_args().prepare
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(4)
        data = prepare()
        if prepared:
            print('CPU-verified',OUT/'protocol.json',data[0]['roles'],flush=True)
        else:
            run(*data)
