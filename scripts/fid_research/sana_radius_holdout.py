"""Verify frozen SANA search128 gain selectors against SVD32 and I3 on MJHQ2000.

Use the stable-search Triton 3.4 overlay first on PYTHONPATH. --prepare checks
input identity on CPU and freezes the design before looking for any FID2000 arm.
"""
import argparse
from collections import Counter
import fcntl
import gc
import json
import os
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import t
import torch

from audit_next_round_data import lexical
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import encode_manifest, encoder_cache_key
from fit_stable_search import (BASE, SOURCES, contents_hash, evaluate, ieee_scoring, make_plan,
                               measure, tag)
from sana_radius_supervisor import OUT as SEARCH_RUN, SOURCE, candidate_features, picture_features
from search_fid_features import cache_features
from search_flux_gains import ROOT, digest, exclusive, fid_terms, load_manifest, save, scoring_precision
from search_gains import Experiment, record
from single_image_io import SingleImageTimings


PARENT = ROOT/'results/sana/stable_search400'
OUT = ROOT/'results/sana/radius_supervisor_verification2000_v1'
PROTOCOL = ROOT/'results/fid_protocol'
SPLIT = 'verification2000/native'
I3 = 'i3_output_mse'
SEED = 20261207


def read(path):
    return json.loads(path.read_text())


def prepare():
    parent = read(PARENT/'design.json')
    if make_plan(parent['data']) != parent:
        raise ValueError('Stable native deployment, software, precision or checkpoints differ')
    selection = read(SEARCH_RUN/'selection.json')
    if any(digest(ROOT/k)!=v for k,v in selection['source_proofs'].items()):
        raise ValueError('Frozen search128 selection changed')
    protocol = read(PROTOCOL/'protocol.json')
    path = PROTOCOL/'verification2000.json'
    verify, timing_panel = load_manifest(path),load_manifest(PROTOCOL/'search400.json')
    if (digest(PROTOCOL/'protocol.json')!=parent['data']['protocol_sha256']
            or protocol['panels']['verification2000']!=dict(n=2000,sha256=digest(path))
            or digest(path)!=parent['data']['panels']['verification2000']['sha256']
            or digest(PROTOCOL/'search400.json')!=parent['data']['panels']['search400']['sha256']
            or (len(verify),len(timing_panel))!=(2000,400)):
        raise ValueError('Verification or timing manifest changed')
    query = load_manifest(ROOT/'artifacts/data/search.json')
    confirm = load_manifest(ROOT/'artifacts/data/search_confirm256.json')
    history_file = ROOT/'artifacts/data/test5000.json'
    anchor_protocol_file = ROOT/'results/flux/prospective_supervisors_v1/protocol.json'
    if (digest(history_file)!=selection['anchor']['manifest_sha256']
            or digest(anchor_protocol_file)!=selection['anchor']['protocol_sha256']):
        raise ValueError('Historical anchor source changed')
    history = load_manifest(history_file)
    anchors = [history[i] for i in read(anchor_protocol_file)['anchor_indices']]
    avoided = query+confirm+anchors+timing_panel
    for field in ('id','prompt'):
        def unique(rows):
            return {lexical(r[field]) if field=='prompt' else r[field] for r in rows}
        if unique(verify)&unique(avoided) or len(unique(verify))!=len(verify):
            raise ValueError('Verification overlaps model selection data')
    if (set(Counter(r['category'] for r in verify).values())!={200} or any(r['split']!='verification2000' for r in verify)
            or contents_hash([digest(Path(r['reference_image'])) for r in verify])
            !=parent['data']['panels']['verification2000']['ordered_reference_content_sha256']):
        raise ValueError('Verification references differ from registered archive bytes')
    source = read(SOURCE/'source.json')
    policy = source['feature_policy']
    if (policy['extractor_sha256']!=parent['inception_sha256'] or policy['evaluation_sha256']!=digest(ROOT/'src/blackwell_quant/evaluation.py')
            or (policy['device'],policy['mode'],policy['tf32'],policy['batch_size'])!=('cuda','clean',False,8)
            or source['config_sha256']!=parent['sources']['svd']['config_sha256'] or len(source['layers'])!=200):
        raise ValueError('Original query native source or scorer changed')
    wins = selection['winners']
    roles = {'svd':tag(BASE),'i3':I3,**{k:tag(v) for k,v in wins.items()}}
    points = {tag(v):{'source':'svd','gains':list(v)} for v in [BASE,*wins.values()]}
    points[I3] = {'source':'i3','gains':list(BASE)}
    if (set(wins)!={'query_FID','anchored_KID_U','radius_corrected_FID'}
            or set(points)!={tag(BASE),tag((.9375,1.)),tag((1.0625,1.)),I3}
            or contents_hash([r['id'] for r in anchors])!=selection['anchor']['ids_sha256']):
        raise ValueError('Unexpected frozen gain/anchor roles')
    plan = dict(model='SANA-1.6B',steps=20,resolution=1024,guidance=4.5,batch_size=1,device=parent['hardware'],
        roles=roles,configurations=points,selection_sha256=digest(SEARCH_RUN/'selection.json'),
        parent_design_sha256=digest(PARENT/'design.json'),source_configurations=parent['sources'],
        verification_sha256=digest(path),verification_rows_sha256=contents_hash(verify),count=len(verify),
        reference_ordered_sha256=parent['data']['panels']['verification2000']['ordered_reference_content_sha256'],
        timing_manifest_sha256=digest(PROTOCOL/'search400.json'),feature_policy=policy,
        generation_tf32=parent['tf32_generation'],packages=parent['packages'],
        code={str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__),Path(__file__).with_name('sana_radius_supervisor.py'),
              Path(__file__).with_name('fit_stable_search.py'),ROOT/'scripts/search_fid_features.py',ROOT/'scripts/single_image_io.py')},
        primary='FID2000 of paired-KID choice minus FID2000 of query-FID choice. Use the frozen gains whatever the secondary FID256 shows.',
        contrasts='Also compare the three selectors to SVD32 and I3 native, and SVD32 to I3. Negative favors the first arm. Identical native checkpoints and gains alias the same realization.',
        uncertainty='10 equal PCG64(20261207) prompt delete-groups shared across arms, t(9) sensitivity conditional on fixed seeds. No between-seed uncertainty or plug-in bias correction.',
        reuse='Only original native verification2000 deployments from stable_search400 with the same source, weights, precision, embeddings and prompt/seed rows qualify. No deterministic-down search renders enter the endpoint.',
        latency='Ordinary native, 1024px and 20 steps, batch 1, cached text. Three warmups and ten timed rows from the same search400 list as stable_search400; missing SVD timings are interleaved with unit gains.',
        boundary='Search128 winners predate this design; two FID256 arms were public at selector transfer, and FID256 measurements are secondary. No candidate updates based on FID256 or FID2000.')
    save(OUT/'protocol.json',plan,immutable=True)
    return plan,parent,verify,timing_panel


def source_identity(name, plan):
    meta = plan['source_configurations'][name]
    expected = read(SOURCE/'source.json')
    return {**expected,'source':str(SOURCES[name].resolve()),'config_sha256':meta['config_sha256'],
            'state_fingerprint':meta['state_fingerprint']}


def stable_arms(parent, plan):
    path = PARENT/'selection.json'
    if not path.exists():
        return set(), None
    decision = read(path)
    if decision['design_sha256']!=plan['parent_design_sha256'] or set(decision['supervisors'])!={'native','deterministic'}:
        raise ValueError('Stable search selection is not bound to the expected design')
    keys = {tag(BASE),I3}
    for record_ in decision['supervisors'].values():
        scores = record_['realized_search']
        if ([s['gains'] for s in scores]!=parent['candidate_gains']
                or min(scores,key=lambda s:s['fid'])['gains']!=record_['chosen']):
            raise ValueError('Stable search choice does not match its realized FID400')
        keys.add(tag(record_['chosen']))
    return keys, digest(path)


def stable_marker(name,point,boundary,plan):
    return dict(gains=list(point),count=2000,source=name,design_sha256=plan['parent_design_sha256'],
                down_backend='native',selection_sha256=boundary)


def validate_real(path,rows,plan):
    sha=digest(path)
    matrix=picture_features(path,rows,sha,dict(plan['feature_policy'],source='real MJHQ'),
                            [Path(r['reference_image']) for r in rows])
    return matrix,sha


def import_partial(origin, destination, rows):
    """Hard-link only registered native PNGs with complete, matched per-row receipts."""
    dest_receipts = SingleImageTimings(destination/'samples.jsonl')
    image_dir = destination/'images'
    image_dir.mkdir(exist_ok=True)
    # A foreign JSONL may end in a truncated append. Read it without repairing the original file.
    raw = (origin/'samples.jsonl').read_bytes().splitlines(keepends=True)
    entries = {}
    for i,line in enumerate(raw):
        try:
            entry=json.loads(line)
        except json.JSONDecodeError:
            if i==len(raw)-1 and not line.endswith(b'\n'):
                break
            raise
        if entry['filename'] in entries:
            raise ValueError('Duplicate native render receipt')
        entries[entry['filename']]=entry
    count=0
    for row in rows:
        name=row['filename']
        path=origin/'images'/(name+'.png')
        dest=image_dir/(name+'.png')
        entry=entries.get(name)
        if (not entry or not path.is_file() or entry.get('seed')!=row['seed'] or entry.get('includes_capture_hooks') is not False
                or not np.isfinite(entry['seconds']) or entry['seconds']<=0 or dest.exists()):
            continue
        os.link(path,dest)
        dest_receipts.record(entry)
        count+=1
    return count


def validate_time(entry,rows):
    samples=entry['samples']
    times=[s['seconds'] for s in samples]
    if ([(r['id'],r['seed']) for r in samples]!=[(r['id'],r['seed']) for r in rows[3:13]]
            or not all(np.isfinite(times)) or min(times)<=0 or median(times)!=entry['median_seconds']):
        raise ValueError('Invalid search400 synchronized timing')
    return entry


def run(plan,parent,rows,timing_rows):
    exclusive()
    if torch.cuda.get_device_capability()!=(12,0) or '5090' not in torch.cuda.get_device_name():
        raise ValueError('Require RTX 5090 SM120')
    physical=plan['configurations']
    plan_hash=digest(OUT/'protocol.json')
    # Parent embeds search400 then verification2000 before either search backend runs.
    encdir=encode_manifest('sana',timing_rows+rows)
    embeds=dict(count=len(rows)+len(timing_rows),encoder_sha256=parent['encoder_sha256'],
                ordered_file_sha256=contents_hash([digest(encdir/(encoder_cache_key(r)+'.pt')) for r in timing_rows+rows]))
    save(OUT/'embeddings.json',embeds,immutable=True)
    compatible,boundary=stable_arms(parent,plan)
    parent_receipt=PARENT/'embeddings.json'
    can_reuse=parent_receipt.exists() and read(parent_receipt)==embeds
    if not can_reuse:
        compatible=set()
    oldtiming={}
    if compatible and (PARENT/'latency.json').exists():
        tp=read(PARENT/'latency.json')
        if (tp['selection_sha256']!=boundary or tp['design_sha256']!=plan['parent_design_sha256']
                or (tp['samples_per_configuration'],tp['warmup_per_configuration'])!=(10,3)):
            raise ValueError('Stable timing identity mismatch')
        oldtiming=tp['measurements']
    refpath=PARENT/'svd/reference/verification2000/real.npz'
    # Pin source choices on the first evaluation (after the CPU-only registration).
    # A resumed arm must keep the same realization if the other study has progressed.
    route_file=OUT/'inputs_at_execution.json'
    if not route_file.exists():
        routes={}
        for key,c in physical.items():
            directory=PARENT/c['source']/SPLIT/tag(c['gains'])
            valid=key in compatible and (directory/'deployment.json').is_file()
            full=valid and (directory/'fid.json').is_file() and (directory/'features.npz').is_file()
            routes[key]=dict(adopt_native_pngs=valid and not full,stable_full=full,
                stable_score_sha256=digest(directory/'fid.json') if full else None,
                stable_timing=valid and key in oldtiming)
        save(route_file,dict(protocol_sha256=plan_hash,embeddings_sha256=digest(OUT/'embeddings.json'),
            stable_selection_sha256=boundary if compatible else None,
            real_sha256=digest(refpath) if can_reuse and refpath.is_file() else None,arms=routes),immutable=True)
    inputs=read(route_file)
    if (inputs['protocol_sha256']!=plan_hash or inputs['embeddings_sha256']!=digest(OUT/'embeddings.json')
            or set(inputs['arms'])!=set(physical)
            or (inputs['stable_selection_sha256'] and inputs['stable_selection_sha256']!=boundary)):
        raise ValueError('Execution input identity changed')
    if inputs['real_sha256']:
        if digest(refpath)!=inputs['real_sha256']:
            raise ValueError('Changed reused real feature cache')
    else:
        refpath=OUT/'reference/real.npz'
        with scoring_precision():
            cache_features(refpath,ImageEvaluator(device='cuda',batch_size=8),rows,[Path(r['reference_image']) for r in rows],
                           plan['feature_policy'],{'source':'real MJHQ'})
    real,refsha=validate_real(refpath,rows,plan)
    names, evidence, timings, deleted={}, {}, {}, {}
    labels=np.empty(len(rows),dtype=int)
    labels[np.random.default_rng(SEED).permutation(len(rows))]=np.repeat(np.arange(10),len(rows)//10)
    for name in ('svd','i3'):
        own=OUT/name
        exp=None
        def model():
            nonlocal exp
            if exp is None:
                exp=Experiment('sana',own,SOURCES[name])
                if read(own/'source.json')!=source_identity(name,plan):
                    raise ValueError('New generation differs from frozen native source')
            return exp
        own_times=OUT/'timings'/(name+'.json')
        if own_times.exists() and read(own_times)['protocol_sha256']!=plan_hash:
            raise ValueError('New timings use a changed protocol')
        missing_times=[]
        for key,config in physical.items():
            if config['source']!=name:
                continue
            point=tuple(config['gains'])
            peer=PARENT/name
            foreign=peer/SPLIT/tag(point)
            route=inputs['arms'][key]
            avail=route['stable_full'] or route['adopt_native_pngs'] or route['stable_timing']
            if avail and (key not in compatible or read(foreign/'deployment.json')!=stable_marker(name,point,boundary,plan)
                          or read(peer/'source.json')!=source_identity(name,plan)):
                raise ValueError(f'Stable native configuration changed at {foreign}')
            if route['stable_full']:
                if digest(foreign/'fid.json')!=route['stable_score_sha256']:
                    raise ValueError('Stable score changed since verification was started')
                origin=peer
            else:
                origin=own
                destination=own/SPLIT/tag(point)
                identity=dict(source=name,design_sha256=plan_hash,down_backend='native',selection_sha256=plan['selection_sha256'])
                marker=destination/'deployment.json'
                if not marker.exists() and (destination/'images').is_dir() and any((destination/'images').iterdir()):
                    raise ValueError(f'Existing PNGs without a registered deployment at {destination}')
                record(marker,dict(gains=list(point),count=len(rows),**identity),immutable=True)
                if route['adopt_native_pngs'] and (foreign/'samples.jsonl').is_file():
                    if read(foreign/'manifest.json')!=rows or read(foreign/'gains.json')!=list(point):
                        raise ValueError('Partial stable rows or gains changed')
                    count=import_partial(foreign,destination,rows)
                    print('Adopted registered native PNGs',key,count,flush=True)
                if not ((destination/'fid.json').exists() and (destination/'features.npz').exists()):
                    current=model()
                    with ieee_scoring(current):
                        evaluate(current,SPLIT,rows,point,real,identity)
                    del current
                if read(own/'source.json')!=source_identity(name,plan):
                    raise ValueError('Cached new run source mismatch')
            matrix,terms,score=candidate_features(origin,SPLIT,rows,point,real)
            if origin==peer and (PARENT/'verification.json').exists():
                original_report=read(PARENT/'verification.json')
                if (original_report['design_sha256']!=plan['parent_design_sha256'] or original_report['selection_sha256']!=boundary
                        or original_report['deployment_backend']!='native' or original_report['scores'][key]!=score):
                    raise ValueError('Stable published score disagrees with native arm')
            directory=origin/SPLIT/tag(point)
            cache=OUT/'moments'/(key+'.json')
            provenance=dict(protocol_sha256=plan_hash,features_sha256=score['features_sha256'],reference_sha256=refsha,
                            groups_sha256=contents_hash(labels.tolist()))
            if not cache.exists():
                by_group=[fid_terms(matrix[labels!=g],real[labels!=g])['fid'] for g in range(10)]
                save(cache,dict(**provenance,delete_group_fid=by_group),immutable=True)
            item=read(cache)
            if not all(item[k]==v for k,v in provenance.items()) or len(item['delete_group_fid'])!=10 or not np.isfinite(item['delete_group_fid']).all():
                raise ValueError('Cached delete-group provenance differs')
            deleted[key]=np.array(item['delete_group_fid'])
            names[key]=terms
            evidence[key]=dict(source=name,gains=list(point),reuse='stable' if origin==peer else 'local',
                features=str((directory/'features.npz').relative_to(ROOT)),features_sha256=score['features_sha256'],
                deployment_sha256=digest(directory/'deployment.json'),source_sha256=digest(origin/'source.json'),
                moments_sha256=digest(cache))
            if route['stable_timing']:
                timings[key]=dict(source=str((PARENT/'latency.json').relative_to(ROOT)),source_sha256=digest(PARENT/'latency.json'),
                                  **validate_time(oldtiming[key],timing_rows))
            else:
                missing_times.append(point)
        if missing_times:
            options=list(dict.fromkeys([BASE,*missing_times]))
            if not own_times.exists():
                save(own_times,dict(protocol_sha256=plan_hash,gains=[list(p) for p in options],
                     measurements=measure(model(),options,timing_rows)),immutable=True)
            new=read(own_times)
            for point in missing_times:
                key=tag(point) if name=='svd' else I3
                timings[key]=dict(source=str(own_times.relative_to(ROOT)),source_sha256=digest(own_times),
                                  **validate_time(new['measurements'][tag(point)],timing_rows))
        del exp
        gc.collect()
        torch.cuda.empty_cache()
    roles=plan['roles']
    pairs=[('anchored_KID_U','query_FID'),('radius_corrected_FID','query_FID'),('svd','i3')]
    pairs += [(arm,ref) for arm in ('query_FID','anchored_KID_U','radius_corrected_FID') for ref in ('svd','i3')]
    contrasts={}
    for a,b in pairs:
        left,right=roles[a],roles[b]
        delta=names[left]['fid']-names[right]['fid']
        values=deleted[left]-deleted[right]
        se=float(np.sqrt(.9*np.square(values-values.mean()).sum()))
        width=float(t.ppf(.975,9)*se)
        contrasts[a+'_minus_'+b]=dict(left=left,right=right,difference=delta,identical_configuration=(left==right),
            delete_group_delta=values.tolist(),delete_group_se=se,approximate_t95=[delta-width,delta+width])
    report=dict(complete=True,protocol_sha256=plan_hash,roles=roles,count=len(rows),scores=names,evidence=evidence,
        deployed_latency=timings,contrasts=contrasts,reference=str(refpath.relative_to(ROOT)),reference_sha256=refsha,
        embedding_receipt_sha256=digest(OUT/'embeddings.json'),groups=10,seed=SEED,
        inputs_at_execution_sha256=digest(route_file),stable_selection_sha256=inputs['stable_selection_sha256'],
        primary=contrasts['anchored_KID_U_minus_query_FID'])
    save(OUT/'confirmation.json',report,immutable=True)
    print('FID2000', {k:v['fid'] for k,v in names.items()}, 'primary',report['primary'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(4)
        data=prepare()
        print('Frozen 2000-prompt roles',data[0]['roles'],flush=True)
        if not args.prepare:
            run(*data)
