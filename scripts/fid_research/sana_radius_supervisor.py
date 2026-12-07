"""Apply frozen FLUX distribution objectives to the five existing SANA gain probes.

select uses only CPU and original search/anchor features. confirm reuses verified
256-image controls and generates only missing winners on a single RTX 5090.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median

import numpy as np
import torch

from audit_next_round_data import lexical
from benchmark_paired_objectives import PairedKID
from blackwell_quant.evaluation import DEFAULT_ASSETS
from compare_flux_supervisors import AUDIT, DATA, PROTOCOL, SEARCH, VERIFY, read, read_feature, row_hash
from paired_fid_sensitivity import paired_sensitivity
from radius_fid_supervisor import components, decompose
from search_flux_gains import BASE, ROOT, digest, exclusive, fid_terms, load_manifest, save, scoring_precision
from search_gains import Experiment


SOURCE = ROOT/'results/sana/direct_fid_v1'
OUT = ROOT/'results/sana/radius_supervisor_v1'
ROLES = ('query_FID', 'anchored_KID_U', 'radius_corrected_FID')
POINTS = (BASE, (1.0625, 1.), (.9375, 1.), (1., 1.0625), (1., .9375))
CONFIRM = DATA/'search_confirm256.json'
HISTORY = DATA/'test5000.json'
ANCHOR_PROTOCOL = ROOT/'results/flux/prospective_supervisors_v1/protocol.json'


def label(point):
    return 'a%.6f_f%.6f' % tuple(point)


def picture_features(path, rows, expected, fields, image_paths):
    features, info = read_feature(path, rows, expected, fields)
    if info['image_hashes'] != [digest(p) for p in image_paths]:
        raise ValueError(f'Changed image bytes at {path}')
    return features


def real_features(split, rows, policy):
    path = SOURCE/split/'real.npz'
    sha = digest(path)
    mat = picture_features(path, rows, sha, dict(policy, source='real MJHQ'),
                           [Path(r['reference_image']) for r in rows])
    return mat, sha


def candidate_features(experiment, split, rows, point, real):
    folder = experiment/split/label(point)
    score = read(folder/'fid.json')
    if (score['gains'] != list(point) or score['count'] != len(rows)
            or read(folder/'gains.json') != list(point) or load_manifest(folder/'manifest.json') != rows):
        raise ValueError(f'Candidate identity mismatch at {folder}')
    fields = dict(read(experiment/'source.json')['feature_policy'],
                  source=digest(experiment/'source.json'), gains=list(point))
    features = picture_features(folder/'features.npz', rows, score['features_sha256'], fields,
                                [folder/'images'/(r['filename']+'.png') for r in rows])
    terms = fid_terms(features, real)
    if any(abs(v - score[k]) > 1e-7 for k, v in terms.items()):
        raise ArithmeticError(f'Failed to reproduce FID components at {folder}')
    return features, terms, score


def anchors(search, policy):
    spec = read(ANCHOR_PROTOCOL)
    history = load_manifest(HISTORY)
    confirm = load_manifest(CONFIRM)
    verify = load_manifest(VERIFY)
    if (digest(HISTORY) != spec['historical_manifest_sha256'] or digest(VERIFY) != spec['verification_manifest_sha256']
            or digest(SEARCH) != spec['search_manifest_sha256'] or row_hash(search) != spec['search_rows_sha256']
            or digest(CONFIRM) != read(PROTOCOL/'protocol.json')['excluded_manifest_sha256']['search_confirm256']):
        raise ValueError('Anchor protocol manifests changed')
    excluded = search + confirm + verify
    seen_ids = {r['id'] for r in excluded}
    seen_text = {lexical(r['prompt']) for r in excluded}
    if len(seen_ids) != len(excluded) or len(seen_text) != len(excluded):
        raise ValueError('Search, original confirmation and verification panels overlap')
    indices = []
    for idx in np.random.default_rng(20261207).permutation(len(history)):
        row = history[idx]
        prompt = lexical(row['prompt'])
        if row['id'] in seen_ids or prompt in seen_text:
            continue
        indices.append(int(idx))
        seen_ids.add(row['id'])
        seen_text.add(prompt)
        if len(indices) == 1499:
            break
    if indices != spec['anchor_indices'] or row_hash([history[i]['id'] for i in indices]) != spec['anchor_ids_sha256']:
        raise ValueError('Wrong anchor rows')
    archive = {}
    matrices = []
    for name in ('sana_svd_iter_r32', 'mjhq'):
        meta = read(AUDIT/(name+'.json'))
        fields = dict(meta['source'], device='cpu', batch_size=8, weights_sha256=policy['extractor_sha256'],
                      evaluation_source_sha256=policy['evaluation_sha256'], manifest_sha256=digest(HISTORY))
        mat, _ = read_feature(ROOT/meta['cache'], history, meta['sha256'], fields)
        matrices.append(mat[indices].astype(np.float64))
        archive[name] = dict(cache=meta['cache'], sha256=meta['sha256'], source=meta['source'])
    return matrices, dict(count=len(indices), ids_sha256=spec['anchor_ids_sha256'], caches=archive,
                          protocol_sha256=digest(ANCHOR_PROTOCOL), manifest_sha256=digest(HISTORY))


def select():
    search = load_manifest(SEARCH)
    source, design = (read(SOURCE/(name+'.json')) for name in ('source', 'design'))
    policy = source['feature_policy']
    config_path = Path(source['source'])/'config.json'
    config = read(config_path)
    historical_path = ROOT/'results/sana/test5000/svd_iter_r32/config.json'
    history_config = read(historical_path)
    fields = ('model','state_fingerprint','runtime_sha256','execution_kind','denoising_steps',
              'resolution','encoder_provenance','torch','diffusers','state_dir','batch_size')
    if (len(search) != 128 or design['train_count'] != len(search) or design['search_sha256'] != digest(SEARCH)
            or design['confirmation_sha256'] != digest(CONFIRM) or design['confirm_count'] != 256
            or design['step'] != .0625 or design['model'] != 'sana'
            or (source['model'], source['resolution'], source['steps']) != ('sana',1024,20)
            or source['config_sha256'] != digest(config_path)
            or source['state_fingerprint'] != config['state_fingerprint'] or config['execution_kind'] != 'native'
            or source['generator_sha256'] != digest(Path(__file__).with_name('search_gains.py'))
            or any(config[k] != history_config[k] for k in fields)
            or (policy['device'],policy['mode'],policy['batch_size'],policy['tf32']) != ('cuda','clean',8,False)
            or policy['evaluation_sha256'] != digest(ROOT/'src/blackwell_quant/evaluation.py')
            or policy['extractor_sha256'] != digest(DEFAULT_ASSETS/'inception-2015-12-05.pt')):
        raise ValueError('SANA source or feature extraction policy changed')
    mats, anchor_info = anchors(search, policy)
    if digest(historical_path) != anchor_info['caches']['sana_svd_iter_r32']['source']['config_sha256']:
        raise ValueError('Historical SANA config mismatch')
    ref_anchor = components(fid_terms(*mats))
    real, real_hash = real_features('search', search, policy)
    original = read(SOURCE/'selection.json')
    old = original['realized_search']
    if [tuple(s['gains']) for s in old] != list(POINTS):
        raise ValueError('Different original search arms')
    scores = []
    for point, recorded in zip(POINTS, old, strict=True):
        f, terms, score = candidate_features(SOURCE,'search',search,point,real)
        if score != recorded:
            raise ValueError('Original selection disagrees with candidate scores')
        moments = components(terms)
        f = f.astype(np.float64)
        if point == BASE:
            baseline, base_moments = f, moments
        parts = decompose(base_moments, moments, ref_anchor['rho'])
        kid = PairedKID(f, baseline, *mats)(np.arange(len(search)))
        scores.append(dict(gains=list(point), query_FID=terms['fid'], anchored_KID_U=kid,
                           radius_corrected_FID=parts['corrected_delta'], query_moments=moments,
                           decomposition=parts, features_sha256=score['features_sha256']))
    winners = {k:min(scores, key=lambda s:s[k])['gains'] for k in ROLES}
    if winners['query_FID'] != original['chosen'] or abs(scores[0]['anchored_KID_U']) > 1e-12:
        raise ValueError('Query FID choice or paired KID identity mismatch')
    files = [Path(__file__), Path(__file__).with_name('radius_fid_supervisor.py'),
             Path(__file__).with_name('benchmark_paired_objectives.py'), Path(__file__).with_name('compare_flux_supervisors.py'),
             Path(__file__).with_name('search_gains.py'), Path(__file__).with_name('search_flux_gains.py'),
             ROOT/'scripts/search_fid_features.py', ROOT/'scripts/paired_fid_sensitivity.py',
             SOURCE/'source.json', SOURCE/'design.json', SOURCE/'selection.json', SEARCH, CONFIRM]
    selection = dict(model='SANA-1.6B 1024px native SVD rank 32, 20 steps', winners=winners, scores=scores,
                     search_count=len(search), search_rows_sha256=row_hash(search), real_features_sha256=real_hash,
                     source_proofs={str(p.relative_to(ROOT)):digest(p) for p in files}, anchor=anchor_info,
                     anchor_moments=ref_anchor,
                     method='Five native gains in original SANA order. Minimize each selector, ties to first measured arm. Radius replaces baseline normalized covariance overlap only in covariance radius term. KID uses paired cubic-kernel U-statistic with independent baseline and real anchors.',
                     confirmation='Original confirm256, paired eight equal random delete-groups, seed 20261206. Reuse matching original configurations, generate every missing winner. Benchmark only missing configurations using the same alternating 3 warmup/10 timed recipe.',
                     scope='Retrospective transfer to an existing five-arm SANA search. The original baseline and query-FID winner confirm256 scores were already public. Fresh images for a previously unevaluated winner can test that fixed gain on these rows; original confirmation outcomes are not fully blinded.')
    save(OUT/'selection.json',selection,immutable=True)
    print('Frozen', winners, flush=True)


def confirm(generate):
    spec = read(OUT/'selection.json')
    if any(digest(ROOT/p) != sha for p, sha in spec['source_proofs'].items()):
        raise ValueError('Selection source changed')
    rows, search = load_manifest(CONFIRM), load_manifest(SEARCH)
    if len(rows) != 256:
        raise ValueError('Require the original 256-row confirmation')
    old = read(SOURCE/'confirmation.json')
    if old['selection_sha256'] != digest(SOURCE/'selection.json'):
        raise ValueError('Original confirmation identity changed')
    old_scores = {tuple(s['gains']):s for s in old['scores']}
    winners = {k:tuple(v) for k,v in spec['winners'].items()}
    points = list(dict.fromkeys([BASE, *winners.values()]))
    missing = [p for p in points if p not in old_scores]
    source = read(SOURCE/'source.json')
    real, real_hash = real_features('confirm', rows, source['feature_policy'])
    exp = None
    if generate and missing:
        exclusive()
        if torch.cuda.get_device_capability() != (12,0) or '5090' not in torch.cuda.get_device_name():
            raise ValueError('Expected RTX 5090 SM120')
        if not torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32:
            raise ValueError('Require SANA source generation precision')
        torch.set_num_threads(4)
        exp = Experiment('sana', OUT, Path(source['source']))
        if digest(OUT/'source.json') != digest(SOURCE/'source.json'):
            raise ValueError('Deployment differs from original search')
        extract = exp.evaluator.fid_features
        def ieee(paths):
            with scoring_precision():
                return extract(paths)
        exp.evaluator.fid_features = ieee
    info, features, timing = {}, {}, {}
    old_time = read(SOURCE/'latency.json')
    for point in points:
        if point in old_scores:
            origin = SOURCE
            measured = old_time['base' if point == BASE else 'chosen']
        else:
            origin = OUT
            time_path = OUT/'timings'/(label(point)+'.json')
            if exp is not None:
                exp.run('confirm',rows,point,real)
                if not time_path.exists():
                    save(time_path, dict(selection_sha256=digest(OUT/'selection.json'),
                         gains=list(point), measurements=exp.benchmark(search,point)), immutable=True)
            if not (origin/'confirm'/label(point)/'fid.json').exists() or not time_path.exists():
                print('Remaining confirmation requires 256 generated images and timing for', point, flush=True)
                continue
            item = read(time_path)
            if item['selection_sha256'] != digest(OUT/'selection.json') or item['gains'] != list(point):
                raise ValueError('Unexpected timing identity')
            measured = item['measurements']['chosen']
        if len(measured['seconds']) != 10 or measured['median_seconds'] != median(measured['seconds']):
            raise ValueError('Invalid original timing')
        if digest(origin/'source.json') != digest(SOURCE/'source.json'):
            raise ValueError('Candidate generation identity changed')
        f, terms, score = candidate_features(origin,'confirm',rows,point,real)
        if point in old_scores and score != old_scores[point]:
            raise ValueError('Original confirm score mismatch')
        features[point] = f
        timing[label(point)] = measured
        info[label(point)] = dict(fid=terms['fid'], features_sha256=score['features_sha256'],
                                  source=str(origin.relative_to(ROOT)), gains=list(point))
    fractions = {}
    for left, right in dict.fromkeys([(p,BASE) for p in points] + [(winners[k],winners['query_FID']) for k in ROLES]):
        if left not in features or right not in features:
            continue
        if left == right:
            contrast = dict(difference=0.,identical_configuration=True)
        else:
            contrast = paired_sensitivity(features[left],features[right],real,8,20261206)
            contrast.pop('omitted_indices')
        fractions[label(left)+'_minus_'+label(right)] = contrast
    complete = len(info) == len(points)
    report = dict(complete=complete, count=len(rows), roles={k:label(v) for k,v in {'baseline':BASE,**winners}.items()},
                  scores=info, paired_contrasts=fractions, synchronized_latency=timing,
                  missing=[list(p) for p in points if p not in features], real_features_sha256=real_hash,
                  rows_sha256=row_hash(rows), original_latency_sha256=digest(SOURCE/'latency.json'),
                  original_confirmation_sha256=digest(SOURCE/'confirmation.json'), selection_sha256=digest(OUT/'selection.json'),
                  scope='Same fixed prompts, seeds and real references, original clean Inception features. Eight-group t intervals describe prompt-conditional sensitivity. CPU anchors and CUDA query features share the original Clean-FID preprocessing and weights.')
    save(OUT/('confirmation.json' if complete else 'existing_confirmation.json'),report,immutable=True)
    print('Complete' if complete else 'Partial', {p:i['fid'] for p,i in info.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('select','reuse','confirm'))
    mode = parser.parse_args().mode
    if mode == 'select':
        select()
    else:
        confirm(generate=mode=='confirm')
