"""Freeze the FLUX radius-corrected FID selector on existing first-round queries or audit historical SANA/FLUX."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmark_paired_objectives import BUDGETS, METHODS, SEED, split_rows
from compare_flux_supervisors import (ANCHORS, AUDIT, DATA, POINTS, ROOT, SEARCH, freeze_selection, label,
                                      load_manifest, read, read_feature, row_hash)
from paired_fid_sensitivity import feature_data
from search_fid_features import digest, fid_terms
from search_flux_gains import save


OUT = ROOT / 'results/flux/radius_supervisor_v1'
PRIOR = ROOT / 'results/flux/prospective_supervisors_v1'
HIST = ROOT / 'results/reports/paired_objectives_historical5000'


def components(value):
    s, r = np.sqrt([value['generated_trace'], value['reference_trace']])
    if min(s, r) <= 0:
        raise ValueError('Normalized covariance overlap requires positive traces')
    rho = value['cross_root_trace'] / (s * r)
    if not -1e-9 <= rho <= 1 + 1e-9:
        raise ValueError('Covariance overlap out of range')
    return {'s': float(s), 'r': float(r), 'rho': float(rho), 'mean': float(value['mean_squared_distance']), 'fid': float(value['fid'])}


def decompose(base, c, rho_a):
    sb, sc, r = base['s'], c['s'], base['r']
    if not np.isclose(r, c['r'], rtol=1e-12, atol=1e-12):
        raise ValueError('The comparison must use a common reference covariance')
    mean = c['mean'] - base['mean']
    radius = (sc - sb) * (sc + sb - 2 * r * base['rho'])
    shape = -2 * r * sc * (c['rho'] - base['rho'])
    delta = c['fid'] - base['fid']
    if abs(mean + radius + shape - delta) > 1e-7:
        raise ArithmeticError('Components do not sum to unmodified FID difference')
    radial_anchor = (sc - sb) * (sc + sb - 2 * r * rho_a)
    corrected = mean + radial_anchor + shape
    return dict(delta_fid=delta, mean=mean, radius=radius, shape=shape,
                anchor_radius=radial_anchor, correction=radial_anchor-radius, corrected_delta=corrected)


def select():
    protocol_file = PRIOR / 'protocol.json'
    spec = read(protocol_file)
    old = read(PRIOR/'selection.json')
    origin = Path(spec['source_search'])
    history, search = load_manifest(DATA/'test5000.json'), load_manifest(SEARCH)
    if (old['protocol_sha256'] != digest(protocol_file) or spec['candidates'] != [list(p) for p in POINTS]
            or spec['search_manifest_sha256'] != digest(SEARCH) or spec['search_rows_sha256'] != row_hash(search)
            or spec['historical_manifest_sha256'] != digest(DATA/'test5000.json')
            or any(digest(ROOT/k) != v for k,v in spec['code_sha256'].items())):
        raise ValueError('Original selector protocol or inputs changed')
    # The previous selector verifies all 640 PNGs, 128 references, generator settings,
    # histories, component fingerprints and every feature cache. Re-run in scratch to
    # avoid any mutation of the existing selector, and only open search/history inputs.
    with TemporaryDirectory() as tmp:
        temp = Path(tmp)
        (temp/'protocol.json').write_bytes(protocol_file.read_bytes())
        _, winners, source = freeze_selection(temp, origin, spec, search, history)
        checked = read(temp/'selection.json')
    for key in ('winners', 'first_round_sha256', 'source_design_sha256', 'protocol_sha256'):
        if checked[key] != old[key]:
            raise ValueError(f'Original selection mismatch for {key}')
    for left, right in zip(checked['realized'], old['realized'], strict=True):
        for key in ('gains', 'image_config_sha256', 'features_sha256'):
            if left[key] != right[key]:
                raise ValueError(f'Original candidate mismatch for {key}')
        if abs(left['anchored_KID_U'] - right['anchored_KID_U']) > 1e-12 or abs(left['query_FID'] - right['query_FID']) > 1e-7:
            raise ValueError('Previous supervision scores could not be reproduced')
    positions = spec['anchor_indices']
    if len(set(positions)) != 1499 or row_hash([history[i]['id'] for i in positions]) != spec['anchor_ids_sha256']:
        raise ValueError('Incorrect 1499 anchor rows')
    anch = []
    for kind in ANCHORS:
        h = spec['anchor_sources'][kind]
        m, _ = read_feature(ROOT/h['cache'], history, h['sha256'], {'manifest_sha256': spec['historical_manifest_sha256'], 'label':kind})
        anch.append(m[positions])
    anchor = components(fid_terms(*anch))
    observed = read(origin/'rounds/0.json')['realized_search_scores']
    root = origin/'custom/search'
    real, _ = read_feature(origin/'search/real.npz', search, observed[0]['ref_features_sha256'], dict(source['feature_policy'], source='real MJHQ'))
    # Computing from PNG-derived feature matrices independently of stored decomposition.
    scores = []
    for point, item, original in zip(POINTS, checked['realized'], observed, strict=True):
        features, _ = read_feature(root/label(point)/'features.npz', search, item['features_sha256'],
                                   dict(source['feature_policy'], config_sha256=item['image_config_sha256']))
        fid = fid_terms(features, real)
        for k,v in fid.items():
            if abs(v - original[k]) > 1e-7:
                raise ValueError('Source FID component mismatch')
        current = components(fid)
        if not scores:
            base = current
        comparison = decompose(base, current, anchor['rho'])
        scores.append({**item, 'query_moments':current, **comparison})
    chosen = min(scores, key=lambda item:item['corrected_delta'])['gains']
    value = dict(chosen=chosen, fid_winner=winners['query_FID'], kid_winner=winners['anchored_KID_U'],
                 scores=scores, anchor=anchor, anchor_count=len(positions), anchor_ids_sha256=spec['anchor_ids_sha256'],
                 evidence={'query_count':len(search), 'search_manifest_sha256':digest(SEARCH), 'search_rows_sha256':row_hash(search),
                           'ref_features_sha256':observed[0]['ref_features_sha256'], 'query_selection_sha256':digest(PRIOR/'selection.json'),
                           'query_protocol_sha256':digest(protocol_file), 'source_design_sha256':old['source_design_sha256'],
                           'first_round_sha256':old['first_round_sha256'], 'historical_manifest_sha256':spec['historical_manifest_sha256'],
                           'anchor_feature_sha256':{k:spec['anchor_sources'][k]['sha256'] for k in ANCHORS},
                           'anchor_features_ordered_sha256':{k:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for k,a in zip(ANCHORS,anch,strict=True)},
                           'script':str(Path(__file__).resolve().relative_to(ROOT)), 'script_sha256':digest(Path(__file__)),
                           'original_verifier_sha256':digest(Path(__file__).with_name('compare_flux_supervisors.py'))},
                 definition='s=sqrt(generated covariance trace), r=sqrt(real covariance trace), rho=cross_root_trace/(sr). Candidate minus baseline: Δmean+(s_c−s_b)(s_c+s_b−2r rho_b)−2r s_c(rho_c−rho_b). Replace only the first rho_b with rho_A from the 1499-row historical baseline/reference bank. Choose minimum score from the five ordered candidates, stable first-candidate ties.',
                 scope='Selector proposed after inspection of the five round-zero search outcomes. Frozen before access by this selector to new confirmation/verification outcomes. No new held-out manifest or image read. Prospective only with respect to subsequent held-out evaluation.')
    save(OUT/'selection.json', value, immutable=True)
    print(json.dumps({'chosen':chosen, 'comparison':[(v['gains'], v['delta_fid'], v['corrected_delta']) for v in scores], 'rho_anchor':anchor['rho']}), flush=True)


def historical():
    old = read(HIST/'summary.json')
    rows = load_manifest(DATA/'test5000.json')
    if old['manifest_sha256'] != digest(DATA/'test5000.json') or digest(Path(__file__).with_name('benchmark_paired_objectives.py')) != old['source_sha256']:
        raise ValueError('Original simulation changed')
    def load(key):
        meta = read(AUDIT/(key+'.json'))
        path = ROOT/meta['cache']
        ix, mat, p = feature_data(path)
        if (digest(path) != old['cache_sha256'][key] or meta['sha256'] != old['cache_sha256'][key] or ix.tolist() != [r['id'] for r in rows]
                or p['manifest_sha256'] != old['manifest_sha256']):
            raise ValueError('Changed historical features')
        return mat
    with (HIST/'queries.csv').open() as stream:
        queries = {(r['model'], int(r['fold']), int(r['repetition']), int(r['q'])):float(r['estimate'])
                   for r in csv.DictReader(stream) if r['metric']=='query_FID'}
    real = load('mjhq')
    report = {}
    for model, (candidate, baseline) in METHODS.items():
        ca, ba = load(model+'_'+candidate), load(model+'_'+baseline)
        audit, vals = [], []
        for fold, (anchor, query, test) in enumerate(split_rows(rows)):
            def idhash(indices):
                return hashlib.sha256('\n'.join(rows[i]['id'] for i in indices).encode()).hexdigest()
            hashes = {k:idhash(ix) for k,ix in zip(('anchor','query','test'), (anchor,query,test), strict=True)}
            if hashes != old['split_ids_sha256'][fold]:
                raise ValueError('Historical split IDs changed')
            ba_a = components(fid_terms(ba[anchor], real[anchor]))
            ba_t = components(fid_terms(ba[test], real[test]))
            ca_t = components(fid_terms(ca[test], real[test]))
            delta_t = ca_t['fid']-ba_t['fid']
            orig = old['models'][model]['folds'][fold]['target']
            if abs(delta_t - orig['full']['difference']) > 1e-6:
                raise ValueError('Original heldout-target FID changed')
            sizes = {n:components(fid_terms(ba[anchor[:n]],real[anchor[:n]]))['rho'] for n in (64,128,256,512,1000)}
            sizes[1499] = ba_a['rho']
            audit.append(dict(anchor_overlap_by_nested_n=sizes, test_baseline_rho=ba_t['rho'], test=orig, hashes=hashes))
            rng = np.random.default_rng(SEED+fold+100)
            for rep in range(old['repetitions']):
                batch = query[rng.choice(len(query), max(BUDGETS), replace=False)]
                for n in BUDGETS:
                    ix = batch[:n]
                    bq, cq = (components(fid_terms(f[ix], real[ix])) for f in (ba,ca))
                    score = decompose(bq,cq,ba_a['rho'])
                    if abs(score['delta_fid'] - queries[model,fold,rep,n]) > 1e-7:
                        raise ArithmeticError('Original raw query-FID simulation changed')
                    vals.append(dict(fold=fold, rep=rep, n=n, target=delta_t, query_base_rho=bq['rho'], **score))
            print(model, fold, delta_t, flush=True)
        summary = {}
        for n in BUDGETS:
            def summarize(subset):
                estimates = {}
                for key in ('delta_fid','corrected_delta'):
                    estimates[key] = dict(same_direction=float(np.mean([v[key]*v['target'] > 0 for v in subset])),
                                          mae=float(np.mean([abs(v[key]-v['target']) for v in subset])),
                                          mean_estimate=float(np.mean([v[key] for v in subset])))
                return dict(count=len(subset), query_baseline_rho_mean=float(np.mean([v['query_base_rho'] for v in subset])),
                            always_zero_mae=float(np.mean([abs(v['target']) for v in subset])), **estimates)
            subset = [v for v in vals if v['n']==n]
            summary[n] = {'all':summarize(subset), 'folds':[summarize([v for v in subset if v['fold']==k]) for k in (0,1)]}
        report[model] = {'folds':audit, 'summary':summary, 'repetitions':vals}
    save(OUT/'historical_validation.json', dict(models=report, selection_sha256=digest(OUT/'selection.json'),
         prior_summary_sha256=digest(HIST/'summary.json'), prior_queries_sha256=digest(HIST/'queries.csv'),
         historical_manifest_sha256=old['manifest_sha256'], cache_sha256=old['cache_sha256'], source_sha256=digest(Path(__file__)),
         scope='Retrospective only. Each model has one historical I3 vs SVD comparison with two opposite 2499-row target panels. The 64 query resamples overlap. The 1499-row baseline anchor is disjoint from its query and target; no candidate enters rho_A. Budgets and row subsets exactly reproduce the previous query-FID simulation. Anchor-size curves use one nested subset path per fold.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('select','historical'))
    mode = parser.parse_args().mode
    if mode == 'select':
        select()
    else:
        historical()
