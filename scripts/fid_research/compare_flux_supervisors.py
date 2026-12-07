"""Prospectively compare paired KID and full FID as FLUX.1-schnell selectors.

Reuse precisely five measured FID-search candidates, then evaluate both selectors
on a separate 2000-prompt panel through the same native implementation. The CPU
--plan-only mode registers the design before source round 0 becomes available.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from audit_next_round_data import lexical
from benchmark_paired_objectives import PairedKID
from paired_fid_sensitivity import feature_data, paired_sensitivity
from search_flux_gains import (BASE, ROOT, SCHNELL, Campaign, digest, encode_manifest, exclusive,
                               fid_terms, load_manifest, save, source_metadata)


DATA = ROOT/'artifacts/data'
PROTOCOL = ROOT/'results/fid_protocol'
SEARCH = DATA/'search.json'
VERIFY = PROTOCOL/'verification2000.json'
CUSTOM = ROOT/'results/flux/search1024/custom_svd_iter_r32/config.json'
AUDIT = ROOT/'results/reports/historical5000_fid_sensitivity'
ANCHORS = ('flux_custom_svd_iter_r32', 'mjhq')
POINTS = (BASE, (.9375, 1.), (1.0625, 1.), (1., .9375), (1., 1.0625))
SPLIT = 'verification2000'


def read(path):
    return json.loads(path.read_text())


def label(point):
    return 'a%.9f_f%.9f' % tuple(point)


def row_hash(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def build_protocol(source_path):
    search, verify = load_manifest(SEARCH), load_manifest(VERIFY)
    if len(search) != 128 or len(verify) != 2000 or digest(VERIFY) != read(PROTOCOL/'protocol.json')['panels'][SPLIT]['sha256']:
        raise ValueError('Changed search or verification manifest')
    excluded_rows = search + verify + load_manifest(DATA/'search_confirm256.json')
    for field in ('id', 'prompt'):
        def field_set(rows):
            return {lexical(r[field]) if field == 'prompt' else r[field] for r in rows}
        # The old confirm256 contains duplicates of neither the search nor verification panel.
        if len(field_set(excluded_rows)) != len(excluded_rows):
            raise ValueError(f'Existing panels repeat {field}')
    history = load_manifest(DATA/'test5000.json')
    seen_ids = {r['id'] for r in excluded_rows}
    seen_text = {lexical(r['prompt']) for r in excluded_rows}
    anchor = []
    for i in np.random.default_rng(20261207).permutation(len(history)):
        row, i = history[i], int(i)
        caption = lexical(row['prompt'])
        if row['id'] in seen_ids or caption in seen_text:
            continue
        anchor.append(i)
        seen_ids.add(row['id'])
        seen_text.add(caption)
        if len(anchor) == 1499:
            break
    if len(anchor) != 1499:
        raise ValueError('Too few distinct historical anchors')
    anchor_meta = {name: read(AUDIT/(name+'.json')) for name in ANCHORS}
    anchor_config = ROOT/'results/flux/test5000/custom_svd_iter_r32/config.json'
    hist, cur = read(anchor_config), read(CUSTOM)
    if (digest(anchor_config) != anchor_meta[ANCHORS[0]]['source']['config_sha256'] or
            any(cur[k] != hist[k] for k in ('model','denoising_steps','resolution','execution_kind',
                'state_fingerprint','encoder_provenance','native_checkpoint_sha256','runtime_sha256'))):
        raise ValueError('Historical SVD anchor does not match search model')
    files = (Path(__file__), Path(__file__).with_name('benchmark_paired_objectives.py'),
             Path(__file__).with_name('search_flux_gains.py'), ROOT/'scripts/paired_fid_sensitivity.py',
             ROOT/'scripts/search_fid_features.py', ROOT/'scripts/audit_next_round_data.py')
    protocol = dict(model='FLUX.1-schnell', source_search=str(source_path.resolve()),
        candidates=[list(p) for p in POINTS], search_count=len(search), search_manifest_sha256=digest(SEARCH),
        search_rows_sha256=row_hash(search), verification_count=len(verify), verification_manifest_sha256=digest(VERIFY),
        verification_rows_sha256=row_hash(verify), steps=4, resolution=1024, native_checkpoint_sha256=cur['native_checkpoint_sha256'],
        custom_config_sha256=digest(CUSTOM), official_config_sha256=digest(SCHNELL), anchor_count=len(anchor),
        anchor_indices=anchor, anchor_ids_sha256=row_hash([history[i]['id'] for i in anchor]),
        historical_manifest_sha256=digest(DATA/'test5000.json'), anchor_sources=anchor_meta,
        selectors=['query_FID','anchored_KID_U'], anchor_selection='First 1499 distinct rows in PCG64(20261207) historical permutation. Exclude normalized text and ID across search128, old confirm256 and verification2000.',
        decision='Minimum measured score, first candidate wins ties. Each selector sees identical five realized query panels. Never access source confirmation outputs.',
        primary='FID2000(KID-selected custom) minus FID2000(FID-selected custom), lower favors KID. If winners coincide, reuse their single fresh panel and report exact zero contrast.',
        secondary='Each winner vs live custom SVD32 and official Nunchaku NVFP4 at equal 4 steps and guidance 0. Same prompt/seed/reference in all arms.',
        uncertainty='Ten equal random delete-groups applied jointly to each pair and the corresponding references, t interval conditional on fixed generation seeds.',
        timing='Synchronized single 1024px image, cached embeddings, 3 warmups and 10 timed generations. Each unique custom winner alternates with baseline; measure official separately.',
        code_sha256={str(p.relative_to(ROOT)):digest(p) for p in files})
    return protocol, search, verify, history


def read_feature(path, rows, expected, provenance_fields):
    if digest(path) != expected:
        raise ValueError(f'Feature checksum mismatch at {path}')
    ids, features, provenance = feature_data(path)
    if ids.tolist() != [r['id'] for r in rows] or any(provenance.get(k) != v for k,v in provenance_fields.items()):
        raise ValueError(f'Feature rows or extraction policy mismatch at {path}')
    return features, provenance


def freeze_selection(output, origin, spec, search, history):
    source = read(origin/'design.json')
    info = source_metadata('schnell', CUSTOM)
    if (source['source'] != info or source['model'] != 'schnell' or source['train_base'] != 'custom'
            or source['search']['selected_rows_sha256'] != spec['search_rows_sha256']
            or source['search']['sha256'] != spec['search_manifest_sha256'] or source['search']['count'] != len(search)
            or (source['initial_step'],source['steps'],source['guidance'],source['text_length'],source['resolution'],source['batch_size'])
            != (.0625,4,0.,256,1024,1)):
        raise ValueError('Source native FID campaign differs from preregistered first round')
    for path, sha in source['source_sha256'].items():
        if digest(ROOT/path) != sha:
            raise ValueError(f'Changed source generator {path}')
    for pkg, ver in source['package_versions'].items():
        if importlib.metadata.version(pkg) != ver:
            raise ValueError(f'Changed package {pkg}')
    feature_policy = source['feature_policy']
    if feature_policy['mode'] != 'clean' or feature_policy['tf32'] or feature_policy['batch_size'] != 8:
        raise ValueError('Expected clean IEEE FP32 extraction at batch eight')
    round_path = origin/'rounds/0.json'
    first = read(round_path)
    observed = first['realized_search_scores']
    if (first['iteration'] != 0 or tuple(first['incumbent']) != BASE or first['radius'] != .0625 or
            [tuple(s['gains']) for s in observed] != list(POINTS)):
        raise ValueError('Unexpected directions in source round 0')
    query_real, real_prov = read_feature(origin/'search/real.npz', search, observed[0]['ref_features_sha256'],
                                         dict(feature_policy,source='real MJHQ'))
    if real_prov['image_hashes'] != [digest(Path(r['reference_image'])) for r in search]:
        raise ValueError('Changed reference bytes')
    anchor_features = []
    for name in ANCHORS:
        a = spec['anchor_sources'][name]
        mat, _ = read_feature(ROOT/a['cache'], history, a['sha256'], dict(label=name,device='cpu',
            manifest_sha256=spec['historical_manifest_sha256'], weights_sha256=feature_policy['extractor_sha256']))
        anchor_features.append(mat[spec['anchor_indices']].astype(np.float64))
    measured = []
    baseline = None
    source_digest = digest(origin/'design.json')
    for p, score in zip(POINTS, observed):
        d = origin/'custom/search'/label(p)
        config = read(d/'config.json')
        if (config['design_sha256'] != source_digest or config['control'] != 'custom' or config['gains'] != list(p)
                or config['sample_count'] != len(search) or read(d/'manifest.json') != search or read(d/'fid.json') != score
                or score['ref_features_sha256'] != observed[0]['ref_features_sha256']):
            raise ValueError(f'Candidate provenance mismatch for {p}')
        c, prov = read_feature(d/'features.npz', search,score['features_sha256'],dict(feature_policy,config_sha256=digest(d/'config.json')))
        if prov['image_hashes'] != [digest(d/'images'/(r['filename']+'.png')) for r in search]:
            raise ValueError('Candidate image bytes changed')
        c = c.astype(np.float64)
        if baseline is None:
            baseline = c
        fid = fid_terms(c, query_real)['fid']
        if not np.isclose(fid,score['fid'],rtol=0,atol=1e-7):
            raise ValueError(f'Failed to reproduce source FID for {p}')
        kid = PairedKID(c, baseline, *anchor_features)(np.arange(len(search)))
        measured.append(dict(gains=list(p), query_FID=fid, anchored_KID_U=kid,
                             features_sha256=score['features_sha256'],image_config_sha256=digest(d/'config.json')))
    winners = {name:min(measured,key=lambda r:r[name])['gains'] for name in spec['selectors']}
    if winners['query_FID'] != first['selected'] or abs(measured[0]['anchored_KID_U']) > 1e-14:
        raise ValueError('FID baseline selection or paired zero identity failed')
    selection = dict(winners=winners, realized=measured, protocol_sha256=digest(output/'protocol.json'),
                     first_round_sha256=digest(round_path), source_design_sha256=source_digest)
    save(output/'selection.json', selection, immutable=True)
    design = dict(model='schnell',source=info,steps=4,guidance=0.,text_length=256,resolution=1024,
                  feature_policy=feature_policy,selection_sha256=digest(output/'selection.json'),
                  protocol_sha256=selection['protocol_sha256'])
    save(output/'design.json',design,immutable=True)
    return design, winners, source


def evaluate(output, spec, search, verify, design, winners, source):
    exclusive()
    if torch.cuda.get_device_capability() != (12,0) or '5090' not in torch.cuda.get_device_name():
        raise ValueError('Require RTX 5090 SM120')
    if source['generator_tf32'] != {'cudnn':torch.backends.cudnn.allow_tf32, 'matmul':torch.backends.cuda.matmul.allow_tf32}:
        raise ValueError('Generation precision differs from source search')
    from os import environ
    if design['feature_policy']['blas_thread_environment'] != {k:environ.get(k) for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')}:
        raise ValueError('Set BLAS/OMP thread counts to match the source feature policy')
    for file, sha in source['base_component_hashes'].items():
        if digest(ROOT/'artifacts/models/flux'/file) != sha:
            raise ValueError(f'Changed scheduler or VAE at {file}')
    save(output/'device.json',dict(gpu=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
                                  torch_cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version()), immutable=True)
    torch.set_num_threads(4)
    encode_manifest('flux',verify)
    args = SimpleNamespace(output=output,model='schnell')
    names = {'custom_svd':label(BASE), 'official':'official', **{name:label(p) for name,p in winners.items()}}
    scores, paths, timings = {}, {}, {}
    for ctrl in ('custom', 'official'):
        points = list(dict.fromkeys([BASE, *(tuple(p) for p in winners.values())])) if ctrl == 'custom' else [BASE]
        exp = Campaign(args,design,design['source'],ctrl)
        for p in points:
            name = label(p) if ctrl=='custom' else 'official'
            scores[name] = exp.score(SPLIT, verify, p)
            paths[name] = output/ctrl/SPLIT/label(p)/'features.npz'
        for p in points[1:] or [BASE]:
            name = label(p) if ctrl=='custom' else 'official'
            timing_path = output/'timings'/(name+'.json')
            if not timing_path.exists():
                save(timing_path, dict(design_sha256=digest(output/'design.json'),control=ctrl,
                                       measurements=exp.benchmark(search,p)),immutable=True)
            item = read(timing_path)
            if item['design_sha256'] != digest(output/'design.json') or item['control']!=ctrl:
                raise ValueError(f'Timing provenance mismatch at {timing_path}')
            timings[name] = item['measurements']
        del exp
        gc.collect()
        torch.cuda.empty_cache()
    ref_path = output/SPLIT/'real.npz'
    real = read_feature(ref_path, verify, scores['official']['ref_features_sha256'],design['feature_policy'])[0]
    features = {k:read_feature(p,verify,scores[k]['features_sha256'],design['feature_policy'])[0] for k,p in paths.items()}
    pairs, contrasts = {}, {}
    roles = [('anchored_KID_U','query_FID'), *((s,c) for s in spec['selectors'] for c in ('custom_svd','official'))]
    for left, right in roles:
        a,b = names[left],names[right]
        if (a,b) not in pairs:
            if a == b:
                pairs[a,b] = dict(difference=0., identical_configuration=True)
            else:
                paired = paired_sensitivity(features[a],features[b],real,groups=10,seed=20261207)
                paired.pop('omitted_indices')
                if not np.isclose(paired['full']['difference'],scores[a]['fid']-scores[b]['fid'], rtol=0,atol=1e-7):
                    raise ArithmeticError('Held-out paired FID failed numeric identity')
                pairs[a,b] = paired
        contrasts[left+'_minus_'+right] = pairs[a,b]
    save(output/'confirmation.json',dict(count=len(verify),selection_sha256=digest(output/'selection.json'),
        roles=names,scores=scores,contrasts=contrasts),immutable=True)
    save(output/'latency.json',dict(count=10,warmup=3,timing=spec['timing'],measurements=timings,
                                     roles=names,design_sha256=digest(output/'design.json')),immutable=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-search',type=Path,default=ROOT/'results/flux/direct_fid_gains_v1')
    p.add_argument('--output',type=Path,default=ROOT/'results/flux/prospective_supervisors_v1')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--plan-only',action='store_true')
    mode.add_argument('--select-only',action='store_true')
    args = p.parse_args()
    spec, search, verify, history = build_protocol(args.source_search)
    save(args.output/'protocol.json',spec,immutable=True)
    if args.plan_only:
        print('Registered', len(POINTS), 'candidates,',len(search),'query rows,',spec['anchor_count'],'anchors,',len(verify),'verification rows')
        return
    design,winners,source = freeze_selection(args.output,args.source_search,spec,search,history)
    print('Frozen prospective selectors',winners,flush=True)
    if not args.select_only:
        evaluate(args.output,spec,search,verify,design,winners,source)


if __name__ == '__main__':
    main()
