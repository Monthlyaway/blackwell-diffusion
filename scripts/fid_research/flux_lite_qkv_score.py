"""Select and confirm shared FLUX Lite QKV input packing on ordinary paired image FID."""
import argparse
import fcntl
import os
from importlib.metadata import version
from pathlib import Path
from statistics import median

import numpy as np
import torch
from PIL import Image

import flux_lite_public_comparison as public
from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator
from compare_flux_supervisors import read, read_feature, row_hash
from flux_lite_public_native import receipt
from flux_lite_qkv_driver import binding, provenance
from paired_fid_sensitivity import paired_sensitivity
from pixart_poll_winner import store_result
from search_fid_features import cache_features, digest, fid_terms
from search_flux_gains import scoring_precision
from verify_deployment_table import gaussian_fid


ROOT = public.ROOT
OUT = ROOT/'results/flux/lite_shared_qkv_fid_v1'
IMAGES = ROOT/'artifacts/calibration/flux_lite_shared_qkv_fid_v1'
ARMS = ('separate', 'shared')
require = public.require


def check_policy():
    policy = read(public.STUDY/'design.json')['feature_policy']
    require(all(version(k) == v for k, v in policy['packages'].items())
            and {k: os.environ.get(k) for k in policy['blas_thread_environment']} == policy['blas_thread_environment']
            and digest(DEFAULT_ASSETS/'inception-2015-12-05.pt') == policy['extractor_sha256']
            and (policy['device'], policy['mode'], policy['batch_size'], policy['tf32']) == ('cuda', 'clean', 8, False),
            'Scorer settings differ from the published clean Inception extraction')
    return policy


def manifest(split):
    unbound = read(public.CLOCK if split == 'train' else public.PANEL)
    bound = read(OUT/'train_manifest.json') if split == 'train' else read(public.OUT/'quality_design.json')['rows']
    require(len(bound) == len(unbound) == (128 if split == 'train' else 256), 'Wrong panel size')
    for row, item in zip(unbound, bound, strict=True):
        path = ROOT/'artifacts/embeddings/flux'/(public.encoder_cache_key(row)+'.pt')
        require(item == dict(row, embedding_path=public.relative(path), embedding_sha256=digest(path)),
                'Changed registered prompt, seed or encoder file')
    return unbound


def reference(split, rows, policy):
    source = public.FIT/(split+'_sources.json')
    signed = read(source)
    if split == 'train':
        verify = read(public.FIT/'train_verification.json')
        fitted = read(public.FIT/'selection.json')
        require(verify['selection'] == digest(public.FIT/'selection.json') and fitted['training_sources'] == digest(source),
                'Changed train reference provenance')
    else:
        prior = read(public.FIT/'outcome.json')
        require(read(public.FIT/'verification.json')['outcome'] == digest(public.FIT/'outcome.json')
                and prior['sources'] == digest(source), 'Changed holdout reference provenance')
    path = public.STUDY/('search' if split == 'train' else 'confirm')/'real.npz'
    data = signed['physical_feature_banks']['reference']
    require(data['path'] == public.relative(path) and signed['panel'] == row_hash(rows), 'Wrong reference panel')
    f, meta = read_feature(path, rows, data['sha256'], dict(policy, source='real MJHQ'))
    if split == 'train':
        require(meta['image_hashes'] == read(OUT/'protocol.json')['train_real_sha256'], 'Changed registered training JPEGs')
    for row, item, sha in zip(rows, signed['rows'], meta['image_hashes'], strict=True):
        p = Path(row['reference_image'])
        image = item['images']['reference']
        require(row['id'] == item['id'] and row['seed'] == item['seed'] and image['image'] == public.relative(p)
                and image['image_sha256'] == sha == digest(p), 'Mismatched real JPEG or order')
    return f, data


def physical(split, rows):
    path = OUT/split/'render.json'
    record = read(path)
    require(record['stage'] == split and record['protocol'] == digest(OUT/'protocol.json')
            and record['implementation'] == digest(OUT/'implementation.json') and record['smoke'] == digest(OUT/'smoke.json')
            and record['schedule'] == public.SCHEDULE, 'Different physical experiment or schedule')
    if split == 'holdout':
        require(record['selection'] == digest(OUT/'selection.json'), 'Held-out images belong to a different training decision')
    rt = record['runtime']
    require(read(OUT/'smoke.json')['runtime'] == rt, 'Different smoke and ordinary deployment runtime')
    qkv_noise = OUT/'lite_noise.json'
    require(rt['noise_preflight_sha256'] == digest(qkv_noise)
            and read(qkv_noise)['source_noise'] == digest(public.OUT/'lite_noise.json'),
            'Different input noise/position preflight')
    noise = read(public.OUT/'lite_noise.json')
    require((rt['torch'], rt['diffusers']) == (noise['torch'], noise['diffusers']) == ('2.11.0+cu128', '0.44.0.dev0')
            and rt['cuda'] == '12.8' and 'RTX 5090' in rt['device'] and rt['tf32'] == dict(matmul=False, cudnn=True)
            and rt['encoder_provenance_sha256'] == public.ENCODER and rt['base_sha256'] == public.BASE_FILES
            and rt['checkpoint_sha256'] == public.WEIGHTS['lite'] and rt['abi_sha256'] == digest(public.OUT/'lite_abi.json')
            and (rt['nvfp4_modules'], rt['awq_modules']) == (418, 76), 'Different physical Lite runtime')
    expected = ARMS if split == 'train' else ('shared',)
    require(set(record['arms']) == set(expected), 'Wrong physical arms')
    files = {}
    for arm in expected:
        folder = IMAGES/split/arm
        images = [folder/(r['filename']+'.png') for r in rows]
        require(set(images) == set(folder.glob('*.png')) and len(set(images)) == len(rows), 'Mismatched physical PNG set')
        for row, img, saved in zip(rows, images, record['arms'][arm], strict=True):
            require(saved == receipt(row, img, digest(img)), 'Wrong PNG path, bytes, seed or order for '+row['id'])
            with Image.open(img) as im:
                require(im.format == 'PNG' and im.mode == 'RGB' and im.size == (1024, 1024), 'Invalid deployment PNG')
        files[arm] = images
    return files, digest(path)


def clock(rows):
    record = read(OUT/'latency.json')
    require(record['protocol'] == digest(OUT/'protocol.json') and record['implementation'] == digest(OUT/'implementation.json')
            and record['smoke'] == digest(OUT/'smoke.json') and record['schedule'] == public.SCHEDULE
            and record['runtime'] == read(OUT/'train/render.json')['runtime']
            and record['rows'] == [r['id'] for r in rows[:13]] and record['warmups'] == 3 and set(record['seconds']) == set(ARMS),
            'Unmatched deployment timing')
    times = {}
    for arm in ARMS:
        warm = record['warmup_seconds'][arm]
        require(len(warm) == 3 and all(np.isfinite(x) and x > 0 for x in warm), 'Invalid warm-up clock samples')
        values = record['seconds'][arm]
        require(len(values) == 10 and all(np.isfinite(x) and x > 0 for x in values), 'Invalid clock samples')
        times[arm] = median(values)
    return times


def deployed_features(rows, files, render_sha, split, policy, allow_extraction):
    matrices, sources = {}, {}
    evaluator = None
    for arm, images in files.items():
        path = OUT/split/(arm+'_features.npz')
        meta = dict(config_sha256=render_sha, arm=arm)
        if not path.exists():
            require(allow_extraction, 'Required previously scored bank is missing')
            if evaluator is None:
                public.exclusive()
                require(torch.cuda.get_device_capability() == (12, 0) and '5090' in torch.cuda.get_device_name(),
                        'Expected a single SM120 RTX 5090 for image scoring')
                evaluator = ImageEvaluator(device='cuda', batch_size=8)
            with scoring_precision():
                cache_features(path, evaluator, rows, images, policy, meta)
        checksum = digest(path)
        f, evidence = read_feature(path, rows, checksum, dict(policy, **meta))
        require(evidence['image_hashes'] == [digest(p) for p in images] and f.dtype == np.float32,
                'Feature bank does not match the rendered image bytes')
        matrices[arm] = f
        sources[arm] = dict(path=public.relative(path), sha256=checksum)
    return matrices, sources


def separate_holdout(rows, policy):
    extraction = read(public.OUT/'extraction.json')
    design = public.OUT/'quality_design.json'
    p = public.OUT/'lite'
    images = public.verify_render('lite', design, p, rows)
    require(extraction['render'] == digest(p/'render.json') and extraction['quality'] == digest(design)
            and extraction['implementation'] == digest(public.SCORER), 'Unmatched public Lite extraction')
    values, evidence = read_feature(public.FEATURE, rows, extraction['features'], dict(policy, config_sha256=extraction['render']))
    require(evidence['image_hashes'] == [digest(img) for img in images] and values.dtype == np.float32,
            'Existing public separate features and PNGs differ')
    return values, dict(path=public.relative(public.FEATURE), sha256=extraction['features'],
                        extraction=digest(public.OUT/'extraction.json'), render=extraction['render'])


def statistics(matrices, target):
    terms = {a: fid_terms(matrices[a], target) for a in ARMS}
    scores = {a: terms[a]['fid'] for a in ARMS}
    for arm in ARMS:
        require(abs(scores[arm]-gaussian_fid(matrices[arm], target)) < 1e-7, 'Independent FID evaluation disagrees')
    paired = paired_sensitivity(matrices['shared'], matrices['separate'], target, groups=8, seed=20261206)
    require(abs(paired['full']['difference']-(scores['shared']-scores['separate'])) < 1e-7, 'Wrong paired FID sign')
    return scores, terms, paired


def winner(scores, times):
    ratio = times['shared']/times['separate']
    return ('shared' if scores['shared'] < scores['separate'] and ratio <= 1.05 else 'separate'), ratio


def score(split, policy, allow_extraction=True):
    rows = manifest(split)
    files, render_sha = physical(split, rows)
    target, real_source = reference(split, rows, policy)
    matrices, sources = deployed_features(rows, files, render_sha, split, policy, allow_extraction)
    if split == 'holdout':
        matrices['separate'], sources['separate'] = separate_holdout(rows, policy)
    scores, terms, paired = statistics(matrices, target)
    return dict(n=len(rows), scores=scores, terms=terms, paired=paired, reference=real_source, sources=sources,
                protocol=digest(OUT/'protocol.json'), implementation=digest(OUT/'implementation.json'),
                smoke=digest(OUT/'smoke.json'), scorer=digest(Path(__file__)), render=render_sha)


def stage(split):
    public.verify_provenance()
    provenance()
    require(read(OUT/'implementation.json') == binding(), 'Different sealed renderer, scorer, source or noise')
    policy = check_policy()
    train = score('train', policy, allow_extraction=(split == 'train'))
    times = clock(read(public.CLOCK))
    selected, ratio = winner(train['scores'], times)
    selection = dict(**train, winner=selected, latency=digest(OUT/'latency.json'), median_seconds=times,
                     median_latency_ratio=ratio)
    select_path = OUT/'selection.json'
    if split == 'holdout':
        require(select_path.is_file(), 'Training selection must precede holdout')
    store_result(select_path, selection)
    if split == 'train':
        print({k: selection[k] for k in ('n', 'scores', 'winner', 'median_latency_ratio')}, flush=True)
        return
    source = digest(select_path)
    if selected == 'separate':
        result = dict(protocol=train['protocol'], selection=source, winner=selected, new_holdout_images=0,
                      reason='Shared must strictly lower actual training image FID and meet the 1.05 median latency ratio.')
    else:
        hold = read(public.PANEL)
        train_rows = read(public.CLOCK)
        require(all({r[k] for r in train_rows}.isdisjoint(r[k] for r in hold) for k in ('id', 'prompt')),
                'Training and confirmation overlap')
        result = dict(**score('holdout', policy), selection=source, winner=selected, new_holdout_images=256,
                      reused_public_separate_images=256)
    store_result(OUT/'confirmation.json', result)
    print({k: result[k] for k in ('winner', 'new_holdout_images', 'scores') if k in result}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('train', 'holdout'))
    args = parser.parse_args()
    with (OUT/'.score.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stage(args.split)
