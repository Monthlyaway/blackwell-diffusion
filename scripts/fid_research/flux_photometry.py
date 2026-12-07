"""Compare decoded RGB statistics on paired ordinary FLUX.1-schnell PNGs and real JPEGs."""
import argparse
import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from flux_context_gain import save, timestamp
from pixart_last_step_paired2000 import objhash
from verify_flux_prompt_gain import ROOT, digest, read, require

BASE = ROOT / 'results/flux'
OUT = BASE / 'photometric_repeat_v1'
PANEL = ROOT / 'artifacts/data/search.json'
TEACHER = BASE / 'search1024/bf16'
PHASE = BASE / 'phase_local_error_v1/measurements.json'
ORIGINAL = BASE / 'prompt_gain_transfer_v1/train_sources.json'
DIRECT = BASE / 'direct_fid_gains_v1'
REPEAT = BASE / 'repeated_prompt_gain_fid_v1'
FRESH = REPEAT / 'train128'
CANDIDATES = {'unit': 'a1.000000000_f1.000000000', 'challenger': 'a1.000000000_f1.062500000'}
FIELDS = ['mean_R', 'mean_G', 'mean_B', 'var_R', 'var_G', 'var_B', 'cov_RG', 'cov_RB', 'cov_GB',
          'at0_R', 'at0_G', 'at0_B', 'at255_R', 'at255_G', 'at255_B', 'sd_R', 'sd_G', 'sd_B']


def split_rows(rows):
    """Stratify by MJHQ category; alternate the extra member of each odd category."""
    labels = np.zeros(len(rows), dtype=np.int32)
    offset = 0
    for category in sorted({row['category'] for row in rows}):
        group = sorted((i for i, row in enumerate(rows) if row['category'] == category),
                       key=lambda i: hashlib.sha256(('flux-photometry-v1/' + rows[i]['id']).encode()).digest())
        labels[group] = (np.arange(len(group)) + offset) % 2
        offset = (offset + len(group)) % 2
    return labels


def archived_hashes(path, rows, cfg=None):
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f['provenance']))
        require(f['ids'].tolist() == [row['id'] for row in rows] and meta.get('config_sha256') == cfg
                and len(meta['image_hashes']) == len(rows), 'Archive source or row order changed')
    return meta['image_hashes']


def register():
    rows = read(PANEL)
    ids = [r['id'] for r in rows]
    require(len(set(ids)) == len(rows) == 128 and read(TEACHER/'manifest.json') == rows,
            'Unpaired BF16 source prompts or seeds')
    cfg = read(TEACHER/'config.json')
    require((cfg['execution_kind'], cfg['resolution'], cfg['denoising_steps'], cfg['batch_size']) ==
            ('bf16', 1024, 4, 1) and cfg['manifest_sha256'] == digest(PANEL), 'Wrong BF16 source')
    original = read(ORIGINAL)['rows']
    require([r['id'] for r in original] == ids and [r['seed'] for r in original] == [r['seed'] for r in rows],
            'Different original native row IDs or seeds')
    teacher_arch = ROOT/'artifacts/fid_features/search128/flux/bf16.npz'
    real_arch = teacher_arch.parents[1]/'real.npz'
    phase = read(PHASE)['matched_image_teacher']['sources']
    paths = [PANEL, PHASE, ORIGINAL, TEACHER/'manifest.json', TEACHER/'config.json', teacher_arch, real_arch,
             FRESH/'execution.json', REPEAT/'train_generation.json', REPEAT/'protocol.json', DIRECT/'design.json']
    require(all(digest(p) == phase[str(p.relative_to(ROOT))] for p in
                [teacher_arch, real_arch, TEACHER/'manifest.json', TEACHER/'config.json']), 'Changed teacher diagnosis')
    expected = {'bf16': archived_hashes(teacher_arch, rows, digest(TEACHER/'config.json')),
                'real': archived_hashes(real_arch, rows)}
    proof = read(REPEAT/'train_generation.json')
    execution = read(FRESH/'execution.json')
    run = digest(FRESH/'execution.json')
    design = read(DIRECT/'design.json')
    require(execution['manifest'] == digest(PANEL) and execution['registration'] == digest(REPEAT/'protocol.json')
            and execution['source'] == design['source']['custom']['state_fingerprint']
            and execution['checkpoint'] == design['source']['official']['native_checkpoint_sha256']
            and proof['run'] == run and proof['identical_original_pngs'] == {'unit': 0, 'challenger': 0}
            and len(proof['sessions']) >= 1, 'Native repeat runtime identity changed')
    for session, sha in proof['sessions'].items():
        p = FRESH/'sessions'/(session + '.json')
        require(digest(p) == sha and read(p)['run'] == run, 'Changed native session')
        paths.append(p)
    receipts = [FRESH/'rows'/(r['filename'] + '.json') for r in rows]
    require(objhash([digest(p) for p in receipts]) == proof['ordered_receipts_sha256'],
            'Changed ordered repeat PNG receipts')
    for arm, label in CANDIDATES.items():
        folder = DIRECT/'custom/search'/label
        config = folder/'config.json'
        native = read(config)
        expected_gain = 1. if arm == 'unit' else 1.0625
        require(read(folder/'manifest.json') == rows and native['encoder_provenance'] == cfg['encoder_provenance']
                and (native['model'], native['control'], native['execution_kind'], native['resolution'],
                     native['denoising_steps'], native['generation_batch_size'], native['gains']) ==
                ('flux', 'custom', 'native', 1024, 4, 1, [1., expected_gain])
                and native['design_sha256'] == digest(DIRECT/'design.json'), 'Different original native gain or model')
        arch = ROOT/'artifacts/fid_features/flux_repeat_scale'/(label + '.npz')
        require(digest(arch) == phase[str(arch.relative_to(ROOT))], 'Different phase-local native archive')
        expected[arm] = archived_hashes(arch, rows, digest(config))
        paths.extend([config, folder/'manifest.json', arch])
    split = split_rows(rows)
    require(np.bincount(split).tolist() == [64, 64], 'Unbalanced discovery and validation halves')
    sources = []
    for i, (row, old, receipt) in enumerate(zip(rows, original, receipts, strict=True)):
        name = row['filename'] + '.png'
        paired = read(receipt)
        require((paired['run'], paired['id'], paired['seed'], paired['order']) ==
                (run, row['id'], row['seed'], execution['order'][row['id']]), 'Different repeat row')
        files = {'bf16': (TEACHER/'images'/name, expected['bf16'][i]),
                 'real': (Path(row['reference_image']), expected['real'][i])}
        entry = old['images']['reference']
        require((ROOT/entry['image'], entry['image_sha256']) == files['real'], 'Real source changed')
        for arm, alias in [('unit', 'unit'), ('challenger', 'high')]:
            entry = old['images'][arm]
            require(ROOT/entry['image'] == DIRECT/'custom/search'/CANDIDATES[arm]/'images'/name
                    and entry['image_sha256'] == expected[arm][i]
                    and paired['images'][arm] != entry['image_sha256'], 'Original physical PNG changed')
            files[alias+'1'] = (ROOT/entry['image'], expected[arm][i])
            files[alias+'2'] = (FRESH/'images'/arm/name, paired['images'][arm])
        sources.append(dict(id=row['id'], seed=row['seed'], category=row['category'], split=int(split[i]),
                            images={k:dict(path=str(p.relative_to(ROOT)), sha256=sha) for k,(p,sha) in files.items()}))
    require(len({v['sha256'] for row in sources for v in row['images'].values()}) == 6 * 128,
            'Image bytes overlap across measured banks')
    path = OUT/'protocol.json'
    timestamp(path, 'registered_utc', dict(sources={str(p.relative_to(ROOT)):digest(p) for p in paths}, rows=sources,
        field_order=FIELDS, image_domain='Pillow decodes ordinary source PNG/JPEG into 8-bit RGB, convert RGB if needed. Use decoded code/255, no linearization, resizing, color management or new encoding. Each prompt gets equal weight. Within-image population covariance uses 1/N, computed from all RGB pixels. Lower/upper endpoint occupancy is the fraction of codes equal to 0/255 in each channel; saturation before output quantization is unobserved.',
        design='Original 128 same prompts and seeds. Two physical ordinary native unit runs, two native high runs, one BF16 teacher realization and one matched MJHQ JPEG per prompt. Sort each category by SHA256(flux-photometry-v1/ + id), alternate assignments, allocate odd extras alternately across categories. Predeclare RGB means and within-image channel SDs as separate three-dimensional direction families. On each half orient normalized mean of average-native unit minus BF16; test mean projections on the other half, separately for each native unit run. The primary forward evaluation trains on split 0 and tests on split 1; swapped halves are a symmetry check. Repeat with single-run axis and opposite native run as a descriptive control.',
        comparisons='Report within-prompt paired differences in 18 raw observables, native-repeat noise, average unit versus real, high-minus-unit, full paired RMS discrepancy, directional cosine and held-out projections. Stratified within-category paired prompt bootstrap 4096 draws, seed 2026120811 plus split for held halves; give percentiles and leave-one-category-out ranges. Sign of avg-unit minus real projection on the native-minus-teacher axis determines whether moving toward teacher would locally point toward the corresponding aggregate real statistic. Any such alignment is photometric only.',
        interpretation='Call a reproducible directional bias only when both native run projections are positive on each held half. For a supported target require their paired bootstrap lower limits greater than zero on each half and both held real corrections pointing the same way. Multiple descriptive statistics and correlated reused teacher/real endpoints limit inference. No new render, corrected image, FID, model, kernel or latency.'))
    return path


def photometry(image):
    rgb = np.asarray(image.convert('RGB'))
    pixels = rgb.reshape(-1, 3).astype(np.float64)
    n = len(pixels)
    mean = pixels.mean(axis=0) / 255.
    covariance = (pixels.T @ pixels) / (n * 255.**2) - np.outer(mean, mean)
    variance = covariance.diagonal().copy()
    require(np.min(variance) >= -1e-14, 'Invalid within-image covariance')
    variance = np.maximum(variance, 0.)
    low = np.count_nonzero(rgb == 0, axis=(0, 1))
    high = np.count_nonzero(rgb == 255, axis=(0, 1))
    values = np.r_[mean, variance, covariance[[0, 0, 1], [1, 2, 2]], low/n, high/n, np.sqrt(variance)]
    return dict(width=image.width, height=image.height, original_mode=image.mode,
                count_0=low.tolist(), count_255=high.tolist(), values=values.tolist())


def measure(row):
    measured = {}
    for bank, record in row['images'].items():
        content = (ROOT/record['path']).read_bytes()
        require(hashlib.sha256(content).hexdigest() == record['sha256'], 'Different image bytes at ' + record['path'])
        with Image.open(io.BytesIO(content)) as image:
            require(image.format == ('JPEG' if bank == 'real' else 'PNG'), 'Changed physical file format')
            if bank != 'real':
                require(image.size == (1024, 1024) and image.mode == 'RGB', 'Unexpected generated pixels')
            measured[bank] = photometry(image)
    return {'id': row['id'], 'images': measured}


def extract():
    path = register()
    rows = read(path)['rows']
    with ThreadPoolExecutor(max_workers=3) as executor:
        measurements = list(executor.map(measure, rows))
    save(OUT/'pixels.json', dict(protocol=digest(path), extractor=digest(Path(__file__)),
                                fields=FIELDS, measurements=measurements))


def analyse():
    from flux_photometry_stats import summarize
    path = register()
    rows = read(path)['rows']
    raw = read(OUT/'pixels.json')
    require(raw['protocol'] == digest(path) and raw['extractor'] == digest(Path(__file__))
            and [row['id'] for row in raw['measurements']] == [row['id'] for row in rows],
            'Pixel evidence or registered extractor changed')
    banks = {bank: np.array([row['images'][bank]['values'] for row in raw['measurements']])
             for bank in rows[0]['images']}
    stats = summarize(banks, np.array([row['category'] for row in rows]), np.array([row['split'] for row in rows]))
    save(OUT/'statistics.json', dict(protocol=digest(path), pixels=digest(OUT/'pixels.json'),
                                    statistic_implementation=digest(Path(summarize.__code__.co_filename)),
                                    prompt_counts=dict(Counter(row['category'] for row in rows)), **stats))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['register', 'extract', 'analyse'])
    {'register': register, 'extract': extract, 'analyse': analyse}[p.parse_args().stage]()
