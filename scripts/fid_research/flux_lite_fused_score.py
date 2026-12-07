"""Use ordinary clean image FID to select native wide QKV GEMM on FLUX.1-schnell Lite."""
import argparse
import fcntl
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image
import torch

import flux_lite_qkv_score as shared
from flux_lite_fused_protocol import LOCAL, OUT, SHARED as PRIOR, ROOT, provenance
from flux_lite_public_native import receipt
from paired_fid_sensitivity import paired_sensitivity
from pixart_poll_winner import store_result
from search_fid_features import cache_features, digest, fid_terms
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import read, require


ARMS = ('separate', 'shared', 'fused')


def source_identity():
    shared.public.verify_provenance()
    shared.provenance()
    require(read(PRIOR/'implementation.json') == shared.binding(), 'Historical native deployment code or input noise differs')
    provenance()
    plan = read(OUT/'protocol.json')
    require(plan['train_real_sha256'] == read(PRIOR/'protocol.json')['train_real_sha256']
            and plan['settings']['raw_median_ratio_limit'] == 1.05,
            'Different registered teacher references or historical controls')
    implementation = read(OUT/'implementation.json')
    require(all(digest(ROOT/k) == v for k, v in implementation['sources'].items())
            and implementation['sources'][str(Path(__file__).resolve().relative_to(ROOT))] == digest(Path(__file__)),
            'Different sealed fusion or FID implementation')
    roots = {k: digest(OUT/(k+'.json')) for k in ('protocol', 'implementation', 'smoke')}
    smoke = read(OUT/'smoke.json')
    require(smoke['protocol'] == roots['protocol'] and smoke['implementation'] == roots['implementation'],
            'Unbound native fused smoke')
    return roots


def historical_train(rows, reference, reference_source, policy):
    selected = read(PRIOR/'selection.json')
    images, render = shared.physical('train', rows)
    arrays, sources = shared.deployed_features(rows, images, render, 'train', policy, allow_extraction=False)
    require(selected['n'] == 128 and selected['reference'] == reference_source and selected['sources'] == sources
            and selected['scorer'] == digest(Path(shared.__file__)) and selected['render'] == render
            and selected['latency'] == digest(PRIOR/'latency.json')
            and all(selected[k] == digest(PRIOR/(k+'.json')) for k in ('implementation','protocol','smoke')),
            'Historical training sources changed')
    scores = {arm: gaussian_fid(x, reference) for arm, x in arrays.items()}
    times = shared.clock(rows)
    chosen, ratio = shared.winner(scores, times)
    require(selected['winner'] == chosen and abs(selected['median_latency_ratio']-ratio) < 1e-12
            and all(abs(scores[arm]-selected['scores'][arm]) < 1e-7 for arm in arrays),
            'Historical training FID or choice differs from its physical inputs')
    return arrays, sources, chosen


def historical_holdout(rows, reference, reference_source, policy, old_winner):
    separate, base = shared.separate_holdout(rows, policy)
    arrays, sources = {'separate': separate}, {'separate': base}
    saved = read(PRIOR/'confirmation.json')
    require(saved['selection'] == digest(PRIOR/'selection.json') and saved['winner'] == old_winner,
            'Unbound historical shared holdout status')
    if old_winner == 'separate':
        require(saved['new_holdout_images'] == 0, 'Unexpected shared controls after old gate retained separate')
        return arrays, sources
    require(old_winner == 'shared' and saved['new_holdout_images'] == 256 and saved['reference'] == reference_source,
            'Wrong historical shared holdout source')
    images, render = shared.physical('holdout', rows)
    archived, signed = shared.deployed_features(rows, images, render, 'holdout', policy, allow_extraction=False)
    arrays.update(archived)
    sources.update(signed)
    require(saved['render'] == render and saved['sources'] == sources and all(
        abs(gaussian_fid(x, reference)-saved['scores'][arm]) < 1e-7 for arm, x in arrays.items()),
        'Historical shared confirmation no longer matches its physical images')
    return arrays, sources


def verified_render(split, rows, roots):
    render_path = OUT/split/'render.json'
    rec = read(render_path)
    require(all(rec[k] == v for k, v in roots.items()) and rec['stage'] == split and set(rec['arms']) == {'fused'}
            and rec['schedule'] == shared.public.SCHEDULE and rec['runtime'] == read(OUT/'smoke.json')['runtime'],
            'Wrong fusion rendering source, native runtime or schedule')
    hist_rt = read(PRIOR/'train/render.json')['runtime']
    require(all(rec['runtime'][k] == v for k, v in hist_rt.items()), 'Lite weights, sampler noise or BF16 components changed')
    if split == 'holdout':
        require(rec['selection'] == digest(OUT/'selection.json'), 'Holdout images belong to another training selection')
    base = LOCAL/split/'fused'
    files = [base/(r['filename']+'.png') for r in rows]
    require(set(files) == set(base.glob('*.png')) and len(set(files)) == len(rows), 'Wrong fused PNG panel')
    for r, p, item in zip(rows, files, rec['arms']['fused'], strict=True):
        require(item == receipt(r, p, digest(p)), 'Changed native image, prompt or seed')
        with Image.open(p) as im:
            require(im.format == 'PNG' and im.mode == 'RGB' and im.size == (1024, 1024), 'Invalid native output format')
    return files, digest(render_path)


def fused_features(split, rows, refs, render, policy, *, extract):
    path = OUT/split/'fused_features.npz'
    origin = dict(config_sha256=render, arm='fused')
    if not path.exists():
        require(extract, 'Missing sealed fused fitting features')
        shared.public.exclusive()
        require(torch.cuda.get_device_capability() == (12, 0) and '5090' in torch.cuda.get_device_name(),
                'Expected native RTX 5090 scorer')
        with shared.scoring_precision():
            cache_features(path, shared.ImageEvaluator(device='cuda', batch_size=8), rows, refs, policy, origin)
    sha = digest(path)
    x, metadata = shared.read_feature(path, rows, sha, dict(policy, **origin))
    require(x.dtype == np.float32 and metadata['image_hashes'] == [digest(p) for p in refs],
            'Wrong fused features or source pixels')
    return x, dict(path=shared.public.relative(path), sha256=sha)


def clock(rows, roots):
    r = read(OUT/'latency.json')
    render = read(OUT/'train/render.json')
    require(all(r[k] == v for k, v in roots.items()) and r['schedule'] == shared.public.SCHEDULE
            and r['runtime'] == render['runtime'] and r['rows'] == [x['id'] for x in rows[:13]]
            and r['warmups'] == 3 and set(r['seconds']) == set(r['warmup_seconds']) == set(ARMS)
            and r['quality_pngs'] == {'fused': render['arms']['fused'][:13]}, 'Changed fusion clock inputs')
    orders = [list(ARMS[i%3:] + ARMS[:i%3]) for i in range(13)]
    require(r['orders'] == orders, 'Incorrect three-arm timing order')
    for arm in ARMS:
        for label, n in [('warmup_seconds', 3), ('seconds', 10)]:
            seconds = r[label][arm]
            require(len(seconds) == n and all(np.isfinite(x) and x > 0 for x in seconds), 'Invalid latency samples')
    return {arm: median(r['seconds'][arm]) for arm in ARMS}


def endpoints(arrays, real):
    terms = {a: fid_terms(x, real) for a, x in arrays.items()}
    scores = {a: value['fid'] for a, value in terms.items()}
    require(set(arrays) in ({'separate', 'fused'}, set(ARMS)) and all(
        abs(gaussian_fid(x, real)-scores[a]) < 1e-7 for a, x in arrays.items()), 'Unmatched image FID')
    pairs = {name: paired_sensitivity(arrays['fused'], arrays[name], real, groups=8, seed=20261206)
             for name in arrays if name != 'fused'}
    require(all(abs(p['full']['difference']-(scores['fused']-scores[arm])) < 1e-7 for arm, p in pairs.items()),
            'Incorrect paired FID direction')
    return dict(scores=scores, terms=terms, paired_fused_minus_control=pairs)


def choice(scores, seconds):
    ratio = seconds['fused']/seconds['separate']
    return ('fused' if scores['fused'] < scores['separate'] and ratio <= 1.05 else 'separate'), ratio


def evaluate(split):
    roots = source_identity()
    policy = shared.check_policy()
    rows = shared.manifest('train')
    target, target_source = shared.reference('train', rows, policy)
    controls, banks, previous = historical_train(rows, target, target_source, policy)
    pngs, render = verified_render('train', rows, roots)
    controls['fused'], banks['fused'] = fused_features('train', rows, pngs, render, policy, extract=(split == 'train'))
    statistics = endpoints(controls, target)
    times = clock(rows, roots)
    selected, ratio = choice(statistics['scores'], times)
    train = dict(**roots, **statistics, n=len(rows), render=render, latency=digest(OUT/'latency.json'), sources=banks,
                 scorer=digest(Path(__file__)), reference=target_source, winner=selected, median_seconds=times,
                 median_latency_ratio=ratio, median_fused_to_shared_ratio=times['fused']/times['shared'],
                 faster_than_separate=times['fused'] < times['separate'], faster_than_shared=times['fused'] < times['shared'],
                 previous_selection=digest(PRIOR/'selection.json'))
    path = OUT/'selection.json'
    if split == 'holdout':
        require(path.is_file(), 'Confirm only a previously frozen selection')
    store_result(path, train)
    if split == 'train':
        print({k: train[k] for k in ('scores','winner','median_seconds','median_latency_ratio')}, flush=True)
        return
    if selected == 'separate':
        out = dict(**roots, selection=digest(path), winner=selected, new_holdout_images=0,
                   reason='Fusion requires a strictly lower FID128 and a median latency ratio <=1.05 against separate.')
    else:
        held = shared.manifest('holdout')
        require(all({r[k] for r in rows}.isdisjoint(r[k] for r in held) for k in ('id', 'prompt')), 'Holdout overlap')
        y, real = shared.reference('holdout', held, policy)
        arrays, banks = historical_holdout(held, y, real, policy, previous)
        pngs, rendered = verified_render('holdout', held, roots)
        arrays['fused'], banks['fused'] = fused_features('holdout', held, pngs, rendered, policy, extract=True)
        out = dict(**roots, **endpoints(arrays, y), winner=selected, n=len(held), selection=digest(path), render=rendered,
                   sources=banks, reference=real, new_holdout_images=256, reused_separate_images=256,
                   reused_shared_images=256 if 'shared' in arrays else 0, previous_confirmation=digest(PRIOR/'confirmation.json'),
                   shared_status='confirmed' if 'shared' in arrays else 'previous shared training gate retained separate')
    store_result(OUT/'confirmation.json', out)
    print({k: out[k] for k in ('winner','new_holdout_images','scores') if k in out}, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('train','holdout'))
    with (OUT/'.score.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evaluate(cli.parse_args().stage)
