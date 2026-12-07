"""Recompute a fixed retrospective cohort of physical NVFP4 gain selections on CPU."""
import csv
import hashlib
import itertools
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from verify_deployment_table import gaussian_fid


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results'
OUT = RESULTS / 'reports/direct_fid_transfer_audit_v1'
COMMON = ROOT / 'artifacts/data'
REAL = RESULTS / 'fid_protocol/real_fit2500'
EVALUATOR = 'f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4'
UNIT = [1.0, 1.0]
sources = {}
panels = {}


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=None)
def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source(path, expected=None):
    name = str(path.relative_to(ROOT))
    actual = digest(path)
    require(expected is None or expected == actual, f'Changed input {name}')
    sources[name] = actual
    return actual


def read(path, expected=None):
    source(path, expected)
    return json.loads(path.read_text())


def rows(path, expected=None):
    result = read(path, expected)
    require(len({r['id'] for r in result}) == len(result), f'Repeated ID in {path}')
    return result


def bank(path, manifest, images=None, expected=None):
    source(path, expected)
    with np.load(path, allow_pickle=False) as data:
        require(data['ids'].tolist() == [r['id'] for r in manifest], f'Feature order at {path}')
        values = data['features']
        prov = json.loads(data['provenance'].item())
    require(values.shape == (len(manifest), 2048) and values.dtype == np.float32 and np.isfinite(values).all(),
            f'Feature matrix at {path}')
    weight = prov.get('weights_sha256', prov.get('weights', prov.get('extractor_sha256')))
    require(weight == EVALUATOR and prov['batch_size'] == 8 and (prov.get('mode') == 'clean' or
            prov.get('extractor') == 'Clean-FID clean InceptionV3W 2048D'), f'Different extractor at {path}')
    images_sha = [digest(images / (r['filename'] + '.png') if images else
                         COMMON / 'mjhq_images' / r['category'] / (r['filename'] + '.jpg')) for r in manifest]
    require(images_sha == prov['image_hashes'], f'Image bytes at {path}')
    return values


def stages(setup, base_label, selected_label, summary, interval):
    fit, holdout = setup
    fits, holds = {}, {}
    for name, measurements, output in [('fit', fit, fits), ('holdout', holdout, holds)]:
        panel, ref_n, ref_bank, endpoints = measurements
        panels[summary['study'], name] = {r['id']: r['seed'] for r in panel}
        require(len(panels[summary['study'], name]) == len(panel), 'Duplicate pooled ID')
        output.update(n=len(panel), real_n=ref_n)
        for arm, (features, recorded) in zip(('control', 'candidate'), endpoints, strict=True):
            measured = gaussian_fid(features, ref_bank)
            require(abs(measured - recorded) < 1e-7, f"{summary['study']} {name} {arm} FID")
            output[arm] = recorded
        output['delta'] = output['candidate'] - output['control']
    require(not panels[summary['study'], 'fit'].keys() & panels[summary['study'], 'holdout'].keys(),
            f"Search/holdout overlap in {summary['study']}")
    texts = [{' '.join(r['prompt'].casefold().split()) for r in item[0]} for item in setup]
    require(not texts[0] & texts[1], f"Search/holdout text overlap in {summary['study']}")
    identical = selected_label == base_label
    require((fits['delta'] == 0 and holds['delta'] == 0) if identical else fits['delta'] < 0,
            'Unexpected selected endpoint versus parent')
    if interval:
        require(abs(holds['delta'] - interval['point']) < 1e-7, 'Interval attached to different contrast')
    return dict(**summary, control=base_label, candidate=selected_label, fit=fits, holdout=holds,
                holdout_paired_sensitivity=interval,
                direction='identity' if identical else ('improved' if holds['delta'] < 0 else
                                                        'reversed' if holds['delta'] > 0 else 'tied'))


def random_interval(record):
    return dict(point=record['full']['difference'], interval=record['approximate_t95'],
                groups=record['groups'], method='paired random equal-size deletions', seed=record['seed'])


def global_gain(model, native):
    is_sana = model == 'sana'
    study = RESULTS / model / ('direct_fid_v1' if is_sana else 'direct_fid_gains_v1')
    design = read(study / 'design.json')
    selection = read(study / 'selection.json')
    holdout = read(study / 'confirmation.json')
    source(study / 'selection.json', holdout['selection_sha256'])
    if 'design_sha256' in selection:
        source(study / 'design.json', selection['design_sha256'])
    gains = selection['chosen']
    if is_sana:
        meta = read(study / 'source.json')
        deployment = read(study / 'deployment.json')
        conf = read(Path(meta['source']) / 'config.json', meta['config_sha256'])
        require(conf['execution_kind'] == 'native' and deployment['gains'] == gains and
                deployment['parent_fingerprint'] == meta['state_fingerprint'] and
                deployment['changed_and_packed_equivalence_checked'] > 0, 'SANA native gain deployment')
        source(study / 'selection.json', deployment['selection_sha256'])
    fit_arms = selection['realized_search'] if is_sana else selection['realized_search_scores']
    hold_arms = holdout['scores'] if is_sana else [holdout['controls'][native], holdout['chosen']]
    require(min(fit_arms, key=lambda row: row['fid'])['gains'] == gains, 'Changed fit selection')
    records = []
    for split, arm_data in [('search', fit_arms), ('confirm', hold_arms)]:
        panel = rows(COMMON / ('search.json' if split == 'search' else 'search_confirm256.json'),
                     design['search_sha256' if split == 'search' else 'confirmation_sha256'] if is_sana
                     else design[split]['sha256'])
        selected = [next(r for r in arm_data if r['gains'] == point and
                         (is_sana or r['control'] == native)) for point in [UNIT, gains]]
        real = bank(study / split / 'real.npz', panel, expected=selected[0].get('ref_features_sha256'))
        endpoints = []
        for row in selected:
            label = ('a%.6f_f%.6f' if is_sana else 'a%.9f_f%.9f') % tuple(row['gains'])
            location = (study if is_sana else study / native) / split / label
            require(rows(location / 'manifest.json') == panel and row['count'] == len(panel),
                    'Mismatched ordinary generation manifest')
            if not is_sana:
                config = read(location / 'config.json')
                require(config['gains'] == row['gains'] and config['control'] == native and
                        config['execution_kind'] == 'native' and config['design_sha256'] == selection['design_sha256'],
                        'FLUX native gain deployment')
            require(read(location / 'fid.json') == row, 'Published score disagrees with deployment row')
            require(row.get('ref_features_sha256') == selected[0].get('ref_features_sha256'), 'Different reference')
            endpoints.append((bank(location / 'features.npz', panel, location / 'images',
                                   row['features_sha256']), row['fid']))
        records.append((panel, len(panel), real, endpoints))
    interval = None
    if gains != UNIT:
        receipt = study / ('confirm/sensitivity.json' if is_sana else f'{native}/confirm/paired_delta.json')
        interval = random_interval(read(receipt))
    return stages(records, UNIT, gains, dict(study=f'{model}/global', family='global', model=model,
                  parent='official NVFP4' if native == 'official' else 'custom SVD32',
                  primary=True, fit_compared=len(fit_arms)), interval)


def kv_gain(model):
    pix = model == 'pixart'
    study = RESULTS / model / ('masked_kv_fid_v1' if pix else 'masked_kv_fid_transfer_v1')
    design = read(study / ('protocol.json' if pix else 'design.json'))
    completed = read(study / 'completion.json')
    selected = read(study / 'selection.json', completed['selection_sha256'])
    held = read(study / 'confirmation.json', completed['confirmation_sha256'])
    source(study / 'selection.json', held['selection_sha256'])
    control = 'svd32' if pix else 'k0_v0'
    winner = selected['winner']
    require(min(selected['scores'], key=lambda k: selected['scores'][k]['fid']) == winner and
            held['roles']['fid' if pix else 'selected'] == winner, 'Changed K/V selection')
    records = []
    for split, panel_name, directory, scores in [
        ('search', 'search200' if pix else 'search128', 'search' if pix else 'probes128', selected),
        ('confirm', 'confirm800' if pix else 'confirm400', 'confirm' if pix else 'confirm400', held)
    ]:
        panel = rows(study / (panel_name + '.json'),
                     design[f'{split}_manifest_sha256'] if pix else design['manifests'][split])
        hashes = (scores if pix or split == 'confirm' else selected['reports']['probes'])['feature_sha256']
        stage = study / directory
        run = read(stage / 'execution.json')
        physical = run['packed_weights' if pix else 'physical']
        require(physical[control] != physical[winner] and physical[winner] ==
                (selected['physical_sha256'][winner] if pix else selected['physical_sha256']),
                'K/V checkpoint differs between search and ordinary validation')
        if split == 'confirm':
            source(study / 'selection.json', run['selection_sha256'])
        real = bank(stage / 'features/reference.npz', panel, expected=hashes['reference'])
        endpoints = [(bank(stage / 'features' / (name + '.npz'), panel, stage / 'images' / name, hashes[name]),
                      scores['scores'][name]['fid']) for name in (control, winner)]
        records.append((panel, len(panel), real, endpoints))
    q = held['contrasts']['fid_minus_svd32'] if pix else held['candidate_minus_base']
    interval = dict(point=q['full']['delta']['fid'], interval=q['intervals']['fid']['approximate_t95'],
                    groups=len(q['leave_group_out']), method='paired category-balanced deletions')
    return stages(records, [0, 0], selected['gains'], dict(study=f'{model}/masked_kv', family='masked_kv',
                  model=model, parent='custom SVD32', primary=True, fit_compared=len(selected['scores'])), interval)


def pooled_dev():
    study = RESULTS / 'flux_dev/pooled_fid_v1'
    prior = RESULTS / 'flux_dev/direct_fid_gains_v1'
    design = read(study / 'protocol.json')
    held = read(study / 'completion.json')
    sel = read(study / 'selection.json', held['selection'])
    preliminary = read(study / 'challenger.json', sel['challenger'])
    execution = read(study / 'confirm/execution.json')
    require(execution['ordinary'] and execution['points'] == held['points'], 'Pooled dev ordinary generation')
    source(study / 'selection.json', execution['selection'])
    original = read(prior / 'design.json')
    first = rows(COMMON / 'search.json', original['search']['sha256'])
    extra = rows(study / 'new_fit128.json', sel['manifest'])
    fresh = rows(COMMON / 'search_confirm256.json', original['confirm']['sha256'])
    real_rows = rows(REAL / 'manifest.json', read(REAL / 'protocol.json')['manifest_sha256'])
    require(not {r['id'] for r in real_rows} & {r['id'] for r in first+extra+fresh}, 'Overlapping large reference')
    fit_real = bank(REAL / 'features.npz', real_rows, expected=design['real_features'])
    confirm_real = bank(prior / 'confirm/real.npz', fresh, expected=held['reference'])
    fit_arms, held_arms = [], []
    require(sel['winner'] == min(sel['scores'], key=lambda k: sel['scores'][k]['pooled']) and
            held['points']['pooled'] == sel['gains'] and
            preliminary['challenger'] == sel['points']['challenger'], 'Inconsistent pooled winner')
    for key, hold_key in [('unit', 'unit'), (sel['winner'], 'pooled')]:
        point = sel['points'][key]
        name = 'a%.9f_f%.9f' % tuple(point)
        directory = prior / 'official/search' / name
        first_bank = bank(directory / 'features.npz', first, directory / 'images', sel['first_bank'][key])
        second = study / 'extra128'
        extra_bank = bank(second / 'features' / (key + '.npz'), extra, second / 'images' / key,
                          sel['new_bank']['feature_sha256'][key])
        fit_arms.append((np.concatenate((first_bank, extra_bank)), sel['scores'][key]['pooled']))
        location = ROOT / held['sources'][hold_key]['path']
        image_dir = location.parent / 'images' if key == 'unit' else study / 'confirm/images/pooled'
        held_arms.append((bank(location, fresh, image_dir, held['sources'][hold_key]['sha256']),
                          held['scores'][hold_key]))
    return stages([(first+extra, len(real_rows), fit_real, fit_arms),
                   (fresh, len(fresh), confirm_real, held_arms)], UNIT, sel['gains'],
                  dict(study='flux_dev/pooled', family='global_pooled', model='flux_dev',
                       parent='official NVFP4', primary=False, fit_compared=len(sel['scores'])),
                  random_interval(held['contrasts']['unit']))


def main():
    source(OUT / 'design.md')
    source(Path(__file__).resolve())
    source(Path(gaussian_fid.__code__.co_filename).resolve())
    studies = [global_gain('sana', 'custom'), global_gain('flux', 'custom'), global_gain('flux_dev', 'official'),
               kv_gain('pixart'), kv_gain('sana'), pooled_dev()]
    overlap = []
    for (left, a), (right, b) in itertools.combinations(panels.items(), 2):
        common = a.keys() & b.keys()
        if common:
            overlap.append(dict(left=left, right=right, shared_ids=len(common),
                                shared_ids_and_seeds=sum(a[k] == b[k] for k in common)))
    tally = dict(Counter(s['direction'] for s in studies if s['primary']))
    report = dict(studies=studies, primary_tally=tally, nonzero_panel_overlaps=overlap, sources_sha256=sources)
    (OUT / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    with (OUT / 'measurements.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['study','primary','parent','control','candidate','fit_compared','fit_n','fit_real_n',
                         'fit_control','fit_candidate','fit_delta','holdout_n','holdout_real_n','holdout_control',
                         'holdout_candidate','holdout_delta','holdout_interval_low','holdout_interval_high','direction'])
        for s in studies:
            fit, held = s['fit'], s['holdout']
            ci = s['holdout_paired_sensitivity']
            writer.writerow([s['study'],s['primary'],s['parent'],s['control'],s['candidate'],s['fit_compared'],
                             fit['n'],fit['real_n'],fit['control'],fit['candidate'],fit['delta'],held['n'],
                             held['real_n'],held['control'],held['candidate'],held['delta'],
                             *(ci['interval'] if ci else ['', '']),s['direction']])
    print(tally)


if __name__ == '__main__':
    main()
