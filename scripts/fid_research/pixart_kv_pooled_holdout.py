"""Pool two disjoint ordinary PixArt image cohorts for the same frozen FID200 winner."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import t

from atomic_metadata import atomic_write_text
from audit_next_round_data import lexical
from compare_flux_supervisors import read_feature
from pixart_last_step_paired2000 import groups, objhash
from search_fid_features import digest, fid_terms

ROOT = Path(__file__).resolve().parents[2]
PIX = ROOT / 'results/pixart'
GRID = PIX / 'masked_kv_fid_v1'
TRAJECTORY = PIX / 'trajectory_gain_fid_v1'
JOINT = PIX / 'joint_ordinary400_v1'
OUT = PIX / 'masked_kv_pooled_holdout1200_v1'
BASE, HALF, MIXED = 'svd32', 'half_keys_values', 'svd32_kv_bf16'
ARMS = (BASE, HALF, MIXED)
COMPARISONS = ((HALF, BASE), (MIXED, BASE), (HALF, MIXED))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def distinct_panels(panels):
    for key in ('id', 'filename', 'prompt'):
        seen = set()
        for name, rows in panels.items():
            values = {lexical(r[key]) if key == 'prompt' else r[key] for r in rows}
            require(len(values) == len(rows) and seen.isdisjoint(values), f'Duplicate {key} in {name}')
            seen.update(values)


def read_cohort(folder, manifest, report, scorer, source_half, audit):
    rows = read(manifest)
    n = len(rows)
    counts = Counter(r['category'] for r in rows)
    require(n == report['n'] and len(counts) == 10 and set(counts.values()) == {n // 10},
            'Unexpected MJHQ category balance')
    run = digest(folder / 'execution.json')
    require(report['run'] == run, 'Generation execution does not match feature receipt')
    record_hashes = []
    png_hashes = {a: [] for a in ARMS}
    names = {BASE: BASE, HALF: source_half, MIXED: MIXED}
    if audit:
        for row in rows:
            path = folder / 'rows' / (row['filename'] + '.json')
            receipt = read(path)
            require((receipt['id'], receipt['seed'], receipt['run']) == (row['id'], row['seed'], run),
                    f'Changed prompt/seed/execution for {row["id"]}')
            record_hashes.append(digest(path))
            for arm, source in names.items():
                h = digest(folder / 'images' / source / (row['filename'] + '.png'))
                require(h == receipt['images'][source], f'Changed {arm} image for {row["id"]}')
                png_hashes[arm].append(h)
        require(objhash(record_hashes) == report['ordered_receipts_sha256'], 'Different ordered image receipts')
    banks, image_hashes = {}, {}
    for arm, source in {'reference': 'reference', **names}.items():
        meta = dict(scorer, source=source, run=run, ordered_receipts_sha256=report['ordered_receipts_sha256'])
        matrix, provenance = read_feature(folder / 'features' / (source + '.npz'), rows, report['feature_sha256'][source], meta)
        hashes = provenance['image_hashes']
        require(len(hashes) == n and matrix.shape == (n, 2048) and matrix.dtype == np.float32
                and np.isfinite(matrix).all(), 'Invalid clean Inception bank')
        if audit:
            expected = [digest(Path(r['reference_image'])) for r in rows] if arm == 'reference' else png_hashes[arm]
            require(hashes == expected, 'Feature provenance differs from original images')
        image_hashes[arm] = hashes
        banks[arm] = matrix
    terms = {arm: fid_terms(banks[arm], banks['reference']) for arm in ARMS}
    require(all(abs(terms[a]['fid'] - report['scores'][names[a]]['fid']) < 1e-7 for a in ARMS),
            'A constituent FID does not reproduce')
    return rows, banks, image_hashes, terms


def intervals(banks, labels):
    real = banks['reference']
    terms = {arm: fid_terms(banks[arm], real) for arm in ARMS}
    deleted = [{arm: fid_terms(banks[arm][labels != g], real[labels != g])['fid'] for arm in ARMS}
               for g in range(10)]
    contrasts = {}
    for candidate, control in COMPARISONS:
        delta = terms[candidate]['fid'] - terms[control]['fid']
        omission = np.array([x[candidate] - x[control] for x in deleted])
        se = np.sqrt(.9 * np.square(omission - omission.mean()).sum())
        width = t.ppf(.975, 9) * se
        terms_delta = {k: terms[candidate][k] - terms[control][k] for k in terms[candidate]}
        contrasts[candidate + '_minus_' + control] = dict(delta=delta, se=se, t95=[delta-width, delta+width],
                                                           terms=terms_delta, omissions=omission.tolist())
    return dict(scores=terms, deleted=deleted, contrasts=contrasts)


def measure(audit):
    grid = read(GRID / 'protocol.json')
    parent = read(JOINT / 'protocol.json')
    selection = read(GRID / 'selection.json')
    require(selection['n'] == 200 and selection['winner'] == HALF == min(selection['scores'], key=lambda a: selection['scores'][a]['fid'])
            and selection['gains'] == [.5, .5] and grid['scorer'] == parent['scorer']
            and grid['settings'] == parent['settings'], 'Different selected rule, scorer or generation precision')
    native_config = digest(PIX / 'search1024/svd_iter_r32/config.json')
    grid_ex = read(GRID / 'confirm/execution.json')
    traj_ex = read(TRAJECTORY / 'confirm/execution.json')
    traj_impl = read(TRAJECTORY / 'implementation.json')
    require(grid['source_config_sha256'] == grid_ex['native_config_sha256'] == traj_impl['native_config'] == native_config
            and grid_ex['selection_sha256'] == digest(GRID / 'selection.json') and traj_ex['deterministic_reduction'] is False
            and grid_ex['gpu'] == traj_ex['device'] == 'NVIDIA GeForce RTX 5090'
            and grid_ex['matmul_tf32'] == grid['settings']['generation_matmul_tf32']
            and grid_ex['cudnn_tf32'] == grid['settings']['generation_cudnn_tf32']
            and read(GRID / 'implementation.json')['model_files'] == parent['model_files']
            and traj_impl['state'] == parent['state'], 'Different deployment or arithmetic')
    for arm, other in ((BASE, BASE), (HALF, 'grid_center')):
        require(selection['physical_sha256'][arm] == grid_ex['packed_weights'][arm] == traj_ex['physical'][other] == parent['physical'][other],
                'Packed K/V weights differ across sessions')
    require(parent['gains']['grid_center'] == [.5, .5] and MIXED in grid_ex['arms'] and traj_ex['roles'][MIXED] == MIXED,
            'Different protected text K/V arm')
    grid_manifest, traj_manifest = GRID / 'confirm800.json', TRAJECTORY / 'confirm.json'
    require(grid['confirm_manifest_sha256'] == grid_ex['manifest_sha256'] == digest(grid_manifest)
            and traj_ex['manifest'] == digest(traj_manifest), 'Different holdout manifests')
    training = PIX / 'text_kv_fid_v1/calibration'
    excluded = [training/'fit_manifest.json', training/'diagnostic_manifest.json', GRID/'search200.json']
    distinct_panels({str(p): read(p) for p in [*excluded, grid_manifest, traj_manifest]})
    sources = ((GRID, grid_manifest, GRID/'confirmation.json', HALF, GRID/'latency.json'),
               (TRAJECTORY, traj_manifest, TRAJECTORY/'confirm/completion.json', 'grid_center', JOINT/'latency.json'))
    parts, checks, known, seconds, label_parts = [], [], {}, {}, []
    bindings = [*excluded, GRID/'protocol.json', GRID/'selection.json', JOINT/'protocol.json',
                GRID/'implementation.json', TRAJECTORY/'implementation.json', PIX/'search1024/svd_iter_r32/config.json']
    for root, manifest, scoring, half_name, clock in sources:
        data = read(scoring)
        rows, bank, hashes, scores = read_cohort(root/'confirm', manifest, data, grid['scorer'], half_name, audit)
        labels = groups(rows)
        cells = Counter((r['category'], int(g)) for r, g in zip(rows, labels, strict=True))
        require(len(cells) == 100 and set(cells.values()) == {len(rows)//100}, 'Deletion groups mix sessions or categories unevenly')
        parts.append(bank)
        checks.extend(hashes['reference'])
        n = str(len(rows))
        known[n] = scores
        label_parts.append(labels)
        timing = read(clock)
        require((timing['warmup'], timing['timed']) == (3,10), 'Unexpected timing series length')
        seconds[n] = {}
        for arm, source in ((BASE, BASE), (HALF, half_name), (MIXED, MIXED)):
            samples = timing['samples'][source]
            require([(s['id'], s['seed']) for s in samples] == [(r['id'], r['seed']) for r in rows[3:13]]
                    and all(np.isfinite(s['seconds']) and s['seconds'] > 0 for s in samples)
                    and median(s['seconds'] for s in samples) == timing['median_seconds'][source], 'Changed timing')
            seconds[n][arm] = timing['median_seconds'][source]
        bindings.extend([manifest, scoring, clock, root/'confirm/execution.json'])
    require(len(checks) == len(set(checks)) == 1200, 'Duplicated evaluation JPEG')
    if audit:
        train_hashes = {digest(Path(r['reference_image'])) for p in excluded for r in read(p)}
        require(train_hashes.isdisjoint(checks), 'Shared calibration/search and evaluation JPEGs')
    banks = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    result = intervals(banks, np.concatenate(label_parts))
    return dict(n_generated_per_arm=1200, n_reference=1200, new_generations=0, candidates=list(ARMS), settings=grid['settings'],
                scorer=grid['scorer'], physical={a:selection['physical_sha256'][a] for a in (BASE, HALF)},
                constituent_scores=known, session_median_seconds=seconds, reference_image_sha256=objhash(checks),
                sources={str(p.relative_to(ROOT)):digest(p) for p in bindings}, **result)


def verify_result(old, new):
    if isinstance(new, dict):
        require(isinstance(old, dict) and old.keys() == new.keys(), 'Different recorded fields')
        for key, value in new.items():
            verify_result(old[key], value)
    elif isinstance(new, list):
        require(isinstance(old, list) and len(old) == len(new), 'Different sequence lengths')
        for previous, current in zip(old, new, strict=True):
            verify_result(previous, current)
    elif isinstance(new, float):
        # Different BLAS configurations can change the final few ULPs of an SVD.
        require(np.isclose(old, new, atol=1e-7, rtol=0), 'A recorded numerical result changed')
    else:
        require(old == new, 'A recorded identity or count changed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-images', action='store_true', help='Rehash the original 3,600 PNGs, JPEGs and row receipts.')
    result = measure(parser.parse_args().audit_images)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'result.json'
    if path.exists():
        verify_result(read(path), result)
    else:
        atomic_write_text(path, json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k:v['fid'] for k,v in result['scores'].items()}))
    print(json.dumps({k:[v['delta'], *v['t95']] for k,v in result['contrasts'].items()}))
