"""Select a four-step terminal FLUX quadrature from measured PNG FID and score the native/BF16 holdout."""
import argparse
import fcntl
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image
from scipy.stats import t
import torch

import flux_lite_qkv_score as fid
from flux_lite_public_native import receipt
from flux_quadrature_protocol import ARMS as ALPHA, LOCAL, OUT, ROOT, bound, digest, read, require, rows
from paired_fid_sensitivity import paired_sensitivity
from pixart_poll_winner import store_result
from search_fid_features import cache_features, fid_terms
from verify_deployment_table import gaussian_fid


PRECISIONS = ('native', 'bf16')
ARMS = ('stock', 'corrected')
HELD = tuple(p+'_'+arm for p in PRECISIONS for arm in ARMS)
GROUPS, SEED = 8, 20261206


def decision(scores):
    require(set(scores) == set(ALPHA) and all(np.isfinite(x) for x in scores.values()), 'Invalid FID128 search scores')
    return min(ALPHA, key=scores.__getitem__)


def panel(split):
    # The protocol authenticates the enriched generation rows. Restore the original schema expected by the real bank.
    return [{k:v for k,v in row.items() if k not in ('embedding_sha256','embedding_path')} for row in rows(split)]


def sources(split, panel_rows, roots):
    path = OUT/split/'render.json'
    render = read(path)
    arms = ALPHA if split == 'train' else HELD
    require(all(render[k] == v for k, v in roots.items()) and render['stage'] == split and set(render['arms']) == set(arms),
            'Different measured point, coefficient set or stage')
    if split == 'holdout':
        require(render['selection'] == digest(OUT/'selection.json'), 'Different correction selected for held-out images')
    pngs = {}
    for a in arms:
        folder = LOCAL/split/a
        files = [folder/(r['filename']+'.png') for r in panel_rows]
        require(len(set(files)) == len(panel_rows) and set(files) == set(folder.glob('*.png')), 'Different physical PNG panel')
        for p, item, r in zip(files, render['arms'][a], panel_rows, strict=True):
            require(item == receipt(r, p, digest(p)), 'Different physical PNG bytes, path or generation seed')
            with Image.open(p) as im:
                require(im.format == 'PNG' and im.mode == 'RGB' and im.size == (1024,1024), 'Wrong generated RGB format')
        pngs[a] = files
    return pngs, digest(path)


def extraction(split, panel_rows, images, render, policy, extract):
    arrays, signatures = {}, {}
    evaluator = None
    for arm, paths in images.items():
        file = OUT/split/(arm+'_features.npz')
        meta = dict(config_sha256=render, arm=arm)
        if not file.exists():
            require(extract, 'Missing frozen train feature bank on confirmation')
            if evaluator is None:
                fid.public.exclusive()
                require(torch.cuda.get_device_capability() == (12,0) and '5090' in torch.cuda.get_device_name(),
                        'Wrong clean Inception device')
                evaluator = fid.ImageEvaluator(device='cuda', batch_size=8)
            with fid.scoring_precision():
                cache_features(file, evaluator, panel_rows, paths, policy, meta)
        sha = digest(file)
        x, src = fid.read_feature(file, panel_rows, sha, dict(policy, **meta))
        require(x.dtype == np.float32 and src['image_hashes'] == [digest(p) for p in paths], 'Scored pixels changed')
        arrays[arm] = x
        signatures[arm] = dict(path=str(file.relative_to(ROOT)), sha256=sha)
    return arrays, signatures


def image_scores(arrays, target):
    scores = {arm: fid_terms(features, target)['fid'] for arm, features in arrays.items()}
    require(all(abs(gaussian_fid(features, target)-scores[arm]) < 1e-7 for arm, features in arrays.items()),
            'Independent image FID implementations disagree')
    return scores


def contrasts(arrays, target):
    def paired(a, b):
        return paired_sensitivity(arrays[a], arrays[b], target, groups=GROUPS, seed=SEED)

    corrections = {p: paired(p+'_corrected', p+'_stock') for p in PRECISIONS}
    precision = {a: paired('native_'+a, 'bf16_'+a) for a in ARMS}
    n, b = (corrections[p] for p in PRECISIONS)
    require(n['omitted_indices'] == b['omitted_indices'], 'Different paired delete groups')
    delta = n['full']['difference']-b['full']['difference']
    require(abs(delta-(precision['corrected']['full']['difference']-precision['stock']['full']['difference'])) < 1e-7,
            'Interaction and paired contrasts disagree')
    deleted = np.array(n['leave_group_out_delta'])-b['leave_group_out_delta']
    se = float(np.sqrt((GROUPS-1)/GROUPS*np.sum((deleted-deleted.mean())**2)))
    width = float(t.ppf(.975, GROUPS-1)*se)
    common = all(c['full']['difference'] < 0 for c in corrections.values())
    return dict(corrected_minus_stock=corrections, native_minus_bf16=precision,
                native_minus_bf16_correction_effect=dict(delta=delta, leave_group_out_delta=deleted.tolist(),
                                                        se=se, approximate_t95=[delta-width, delta+width]),
                both_measured_fids_lower=common,
                interpretation=('Both precisions improved on this sampler and panel. A shared scheduling effect is plausible. '
                                if common else 'The measured correction did not lower both precisions on this panel. ')
                               +'The interaction is the native FID change minus the BF16 FID change. '
                                'Negative values indicate a larger native benefit. Paired group intervals condition '
                                'on this prompt/seed panel and do not establish quantization specificity.')


def timing(precision, panel_rows, roots):
    path = OUT/('latency_'+precision+'.json')
    clock = read(path)
    render = read(OUT/'holdout/render.json')
    orders = [list(ARMS if i%2 == 0 else reversed(ARMS)) for i in range(13)]
    require(all(clock[k] == v for k, v in roots.items()) and clock['selection'] == digest(OUT/'selection.json')
            and clock['rows'] == [r['id'] for r in panel_rows[:13]] and clock['orders'] == orders
            and set(clock['seconds']) == set(clock['warmup_seconds']) == set(ARMS)
            and clock['pngs'] == {arm: render['arms'][precision+'_'+arm][:13] for arm in ARMS},
            'Changed precision, timing panel, warmup order or clock-to-PNG binding')
    for a in ARMS:
        for key, length in [('warmup_seconds', 3), ('seconds', 10)]:
            values = clock[key][a]
            require(len(values) == length and all(np.isfinite(x) and x > 0 for x in values), 'Invalid raw latency samples')
    ms = {a: median(clock['seconds'][a]) for a in ARMS}
    return dict(sha256=digest(path), source=str(path.relative_to(ROOT)), median_seconds=ms,
                corrected_to_stock_ratio=ms['corrected']/ms['stock'])


def score(split, roots, policy, *, extract):
    data = panel(split)
    real, real_source = fid.reference(split, data, policy)
    require(read(OUT/'protocol.json')['real_'+split+'_sha256'] == [digest(Path(r['reference_image'])) for r in data],
            'Real JPEGs differ from the quadrature registration')
    images, render = sources(split, data, roots)
    arrays, generated = extraction(split, data, images, render, policy, extract)
    outcome = dict(**roots, n=len(data), render=render, scorer=digest(Path(__file__)), sources=generated,
                   reference=real_source, scores=image_scores(arrays, real))
    if split == 'train':
        winner = decision(outcome['scores'])
        return dict(**outcome, winner=winner, alpha=ALPHA[winner])
    return dict(**outcome, contrasts=contrasts(arrays, real), latency={p:timing(p, data, roots) for p in PRECISIONS})


def run(split):
    roots = {k:digest(OUT/(k+'.json')) for k in ('protocol', 'implementation', 'geometry')}
    implementation = read(OUT/'implementation.json')
    scorer = Path(__file__).resolve().relative_to(ROOT)
    require(implementation['protocol'] == roots['protocol'] and str(scorer) in implementation['sources']
            and all(digest(ROOT/k) == h for k,h in implementation['sources'].items()),
            'Different sampler, geometry implementation or scorer')
    plan = bound()
    require(plan['tie_order'] == list(ALPHA) and plan['coefficients'] == ALPHA, 'Training grid or tie order differs')
    policy = fid.check_policy()
    train = score('train', roots, policy, extract=split == 'train')
    p = OUT/'selection.json'
    if split == 'holdout':
        require(p.is_file(), 'Holdout requires the previously measured training selection')
    store_result(p, train)
    if split == 'train':
        print({k:train[k] for k in ('scores','winner','alpha')}, flush=True)
        return
    decision_root = dict(selection=digest(p), winner=train['winner'], alpha=train['alpha'])
    if train['winner'] == 'stock':
        result = dict(**roots, **decision_root, new_holdout_images=0)
    else:
        fit, hold = panel('train'), panel('holdout')
        require(all({r[k] for r in fit}.isdisjoint(r[k] for r in hold) for k in ('id','prompt')), 'Holdout overlap')
        result = dict(**score('holdout', roots, policy, extract=True), **decision_root, new_holdout_images=4*len(hold))
    store_result(OUT/'confirmation.json', result)
    print({k:result[k] for k in ('winner','new_holdout_images','scores') if k in result}, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('train','holdout'))
    args = cli.parse_args()
    with (OUT/'.score.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.stage)
