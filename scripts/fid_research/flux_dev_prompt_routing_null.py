"""Descriptive FID controls that reassign already-generated FLUX gain endpoints at fixed coverage."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from atomic_metadata import atomic_write_text
from sana_budget_fid_math import FixedReference
from search_fid_features import digest
from verify_deployment_table import gaussian_fid


ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / 'results/flux_dev/prompt_gain_fid_v1'
DONOR = PARENT.parent / 'pooled_fid_v1'
OUT = PARENT.parent / 'prompt_gain_routing_null_v1'
MANIFESTS = {'train': ROOT/'artifacts/data/search.json', 'holdout': DONOR/'new_fit128.json'}
REAL = ROOT / 'results/fid_protocol/real_fit2500/features.npz'
NAMES = ('global', 'within_category')
REFS = ('matched_real128', 'fixed_real2500')
DRAWS = 256
SEEDS = dict(train=(2026120801, 2026120802), holdout=(2026120803, 2026120804))
TOL = 1e-9


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def freeze(path, obj):
    if path.exists():
        require(read(path) == obj, f'Changed evidence at {path}')
    else:
        OUT.mkdir(exist_ok=True, parents=True)
        atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def register():
    parent = read(PARENT/'protocol.json')['plan']
    choice = read(PARENT/'selection.json')
    paths = [PARENT/'protocol.json', PARENT/'selection.json', PARENT/'train_sources.json', *MANIFESTS.values(), REAL,
             Path(__file__), Path(FixedReference.bind.__code__.co_filename), Path(gaussian_fid.__code__.co_filename)]
    pins = {str(p.relative_to(ROOT)):digest(p) for p in paths}
    require(parent['real2500'] == digest(REAL) and choice['protocol'] == digest(PARENT/'protocol.json')
            and choice['sources'] == digest(PARENT/'train_sources.json') and choice['n'] == 128,
            'Different upstream selection or reference features')
    for p in MANIFESTS.values():
        require(digest(p) == parent['source_sha256'][str(p.relative_to(ROOT))], 'Changed manifest')
    plan = dict(source_sha256=pins, n=128, draws=DRAWS, seeds={k:list(v) for k,v in SEEDS.items()},
                observed='Train uses the sign of the archived out-of-fold predicted cost. Holdout uses the full-fit adaptive mask '
                         'as frozen from the pooled text embeddings, regardless of the overall winner.',
                permutation='NumPy PCG64, in original manifest order. Shuffle all observed flags globally or within each '
                            'category in sorted category order; resample independently for every draw. Preserve all 256 '
                            'draws, including any ties or repeats. Use identical routes for both reference choices.',
                metrics='Primary unweighted sample-covariance FID to 128 matched JPEGs; secondary FID to 2500 fixed train '
                        'reference images. Report the null mean, min, 5th/50th/95th linear percentiles and max; observed '
                        'minus mean. Count strict lower and ties (1e-9 tolerance), rank = (1 + lower + ties)/(256+1).',
                scope='Descriptive route-assignment sensitivity. The training score and route were observed before this '
                      'registration. Holdout outcomes are unseen. Category is only used to permute the diagnostic controls. '
                      'These controls do not train, tune, compare latency or promote a configuration.')
    path = OUT/'protocol.json'
    if path.exists():
        require(plan == read(path)['plan'], 'Changed registered permutation protocol')
    else:
        require(not (DONOR/'extra128/execution.json').exists() and not (PARENT/'outcome.json').exists(),
                'Register before the donor generates its second panel')
        freeze(path, dict(registered_utc=datetime.now(timezone.utc).isoformat(), plan=plan))


def permutation_masks(observed, categories, groups, seed, count=DRAWS):
    mask, cats = np.asarray(observed), np.asarray(categories)
    require(mask.dtype == np.bool_ and mask.ndim == 1 and cats.shape == mask.shape and groups in NAMES,
            'Expected one Boolean route and category per prompt')
    blocks = [np.arange(len(mask))] if groups == 'global' else [np.flatnonzero(cats == k) for k in np.unique(cats)]
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = np.empty((count, len(mask)), dtype=bool)
    for draw in draws:
        for ix in blocks:
            draw[ix] = rng.permutation(mask[ix])
    return draws


def summary(value, null):
    null = np.asarray(null, dtype=np.float64)
    lower = int(np.count_nonzero(null < value - TOL))
    ties = int(np.count_nonzero(abs(null - value) <= TOL))
    return dict(observed=value, null_mean=float(null.mean()), observed_minus_mean=float(value - null.mean()),
                null_range=[float(null.min()), float(null.max())],
                q05_q50_q95=np.quantile(null, [.05,.5,.95], method='linear').tolist(),
                lower=lower, ties=ties, upper=len(null)-lower-ties,
                lower_tail_rank_including_ties=(1+lower+ties)/(1+len(null)), null_fid=null.tolist())


def load(split):
    rows = read(MANIFESTS[split])
    ids = [r['id'] for r in rows]
    choice = read(PARENT/'selection.json')
    sources = PARENT/(split+'_sources.json')
    evidence = read(sources)
    path = PARENT/(split+'_features.npz')
    require(len(set(ids)) == len(rows) == 128 and evidence['archive_sha256'] == digest(path)
            and ROOT/evidence['archive'] == path and [r['id'] for r in evidence['rows']] == ids,
            'Different row set or feature archive')
    with np.load(path, allow_pickle=False) as f:
        require(f['ids'].tolist() == ids, 'Unexpected archived feature order')
        banks = {k:f[k] for k in ('unit', 'challenger', 'reference')}
    for k, x in banks.items():
        require(x.shape == (128, 2048) and x.dtype == np.float32 and np.isfinite(x).all()
                and all(hashlib.sha256(x[i].tobytes()).hexdigest() == ev['images'][k]['feature_sha256']
                        for i,ev in enumerate(evidence['rows'])), 'Physical endpoint feature mismatch')
    if split == 'train':
        costs = np.asarray(choice['oof_predicted_cost'])
        require(choice['sources'] == digest(sources) and costs.shape == (128,) and np.isfinite(costs).all(),
                'Incorrect out-of-fold score source')
        observed = costs < 0
        require(observed.sum() == choice['oof_challenger_count'], 'Different training coverage')
        expected = {'fixed_real2500':choice['oof_scores']['adaptive']}
        origin = {'selection':digest(PARENT/'selection.json')}
    else:
        outcome = read(PARENT/'outcome.json')
        routes = read(PARENT/'holdout_routes.json')
        require(outcome['routes'] == digest(PARENT/'holdout_routes.json') and outcome['sources'] == digest(sources)
                and outcome['selection'] == routes['selection'] == digest(PARENT/'selection.json')
                and routes['manifest'] == digest(MANIFESTS[split]) and routes['ids'] == ids
                and outcome['n'] == 128 and outcome['donor'] == digest(DONOR/'selection.json'),
                'Changed frozen holdout routes or source banks')
        observed = np.asarray(routes['adaptive_challenger'])
        expected = {k:outcome['scores'][k]['adaptive'] for k in REFS}
        origin = dict(routes=outcome['routes'], outcome=digest(PARENT/'outcome.json'))
    with np.load(REAL, allow_pickle=False) as f:
        real = f['features']
    require(real.shape == (2500,2048) and real.dtype == np.float32, 'Incomplete fixed reference')
    return rows, banks, real, observed, expected, dict(**origin, sources=digest(sources), archive=digest(path))


def run(split):
    rows, banks, real, observed, expected, origin = load(split)
    categories = np.array([r['category'] for r in rows])
    counts = {k:int(observed[categories == k].sum()) for k in sorted(set(categories.tolist()))}
    require(len(counts) == 10, 'Expected ten MJHQ evaluation categories')
    draws = {name:permutation_masks(observed, categories, name, seed) for name,seed in zip(NAMES, SEEDS[split], strict=True)}
    result = {}
    generated = np.vstack((banks['unit'], banks['challenger']))
    n = len(observed)
    indices = np.arange(n)
    for name, reference in zip(REFS, (banks['reference'],real), strict=True):
        bound = FixedReference(reference).bind(generated)
        actual = bound.fid(indices + n*observed)
        direct = gaussian_fid(generated[indices+n*observed],reference)
        require(abs(actual-direct) < 1e-7 and (name not in expected or abs(actual-expected[name]) < 1e-7),
                'Observed image FID disagrees with independent SVD or upstream result')
        result[name] = {}
        for scope, sample in draws.items():
            values = [bound.fid(indices + n*flags) for flags in sample]
            check = gaussian_fid(generated[indices + n*sample[0]],reference)
            require(abs(check - values[0]) < 1e-7, 'First permutation differs from independent SVD')
            result[name][scope] = summary(actual, values)
    packed = {k:hashlib.sha256(np.packbits(v,axis=1,bitorder='little').tobytes()).hexdigest() for k,v in draws.items()}
    doc = dict(protocol=digest(OUT/'protocol.json'), origin=origin, split=split, n=n, challenger_count=int(observed.sum()),
               challenger_by_category=counts, numpy=np.__version__, packed_mask_sha256=packed, scores=result)
    freeze(OUT/(split+'.json'), doc)
    publish(split, doc)


def publish(split, doc):
    lines = ['# FLUX.1-dev 固定覆盖率的路由置换对照','',
             ('训练集使用四折留出预测。' if split == 'train' else '独立 128 提示使用冻结模型的文本预测。')
             +f' 在 128 条提示中，预测规则对 {doc["challenger_count"]} 条使用前馈增益 1.0625，其余使用单位增益。'
              '每条提示的两个原生 NVFP4 端点均有实际生成的 1024 像素图，每个配置执行 50 步。'
              '每次置换只交换同一面板上各条提示采用哪个端点，保留一条提示一张图和相同的高增益图总数。','',
             '| 参考图 | 置换范围 | 预测路由 FID | 置换均值 | 预测减均值 | 置换范围 | 5% / 50% / 95% | 描述性下尾秩 |',
             '| --- | --- | ---: | ---: | ---: | --- | --- | --- |']
    for ref in REFS:
        for k in NAMES:
            e = doc['scores'][ref][k]
            frac = 1+e['lower']+e['ties']
            lines.append('| {} | {} | {:.6f} | {:.6f} | {:+.6f} | {} | {} | {}/257 |'.format(
                '匹配 128' if ref==REFS[0] else '固定 2,500', '全体' if k=='global' else '类别内', e['observed'],
                e['null_mean'], e['observed_minus_mean'], '–'.join(f'{v:.5f}' for v in e['null_range']),
                ' / '.join(f'{v:.5f}' for v in e['q05_q50_q95']), frac))
    lines += ['', '各置换范围使用 256 个固定随机掩码，两组参考共享相同掩码。类别内置换还保留每类的高增益图数。'
              '描述性下尾秩计入观测自身和同分，用于衡量当前图组对分配方式的敏感性。两套原生内核调用已在上游执行，'
              '本对照新增生成与计时次数均为零。',
              '', '[逐次 FID 与输入哈希]('+split+'.json) · [置换协议](protocol.json) · [上游训练与普通部署协议](../prompt_gain_fid_v1/README.md)','',
              '```bash', "env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts:scripts/fid_research "
              '.venv/bin/python scripts/fid_research/flux_dev_prompt_routing_null.py '+split,'```','']
    atomic_write_text(OUT/('README.md' if split=='train' else 'holdout.md'), '\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register', 'train', 'holdout'))
    stage = parser.parse_args().stage
    register()
    if stage != 'register':
        run(stage)
