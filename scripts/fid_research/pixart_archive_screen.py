"""Compare direct FID and ImageReward on the historical 42-configuration PixArt screen."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import spearmanr, t

from atomic_metadata import atomic_write_text
from search_fid_features import fid_terms

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/pixart/archive_screen_fid_v1'
ORIGINAL = ROOT / 'results/pixart/selection'
MANIFEST = ROOT / 'artifacts/data/search.json'
ARCHIVE = ROOT / 'results/reports/search128_fid.json'
BASE = 'svd_iter_r32'
BF16 = 'bf16'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def freeze(path, value):
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if path.exists():
        require(read(path) == value, f'Changed inputs or design at {path}')
    else:
        atomic_write_text(path, data)


def prepare():
    screen, rows, archive = read(ORIGINAL/'screen32.json'), read(MANIFEST), read(ARCHIVE)
    arms = [Path(x['run']).name for x in screen['ranking']]
    require(len(arms) == len(set(arms)) == 42 and len(rows) == 128 and
            len({x['prompt'].casefold().strip() for x in rows}) == len({x['id'] for x in rows}) == 128 and
            screen['evaluated_ids'] == [r['id'] for r in rows[:32]] and
            archive['count'] == len(rows) and archive['manifest_sha256'] == digest(MANIFEST),
            'Different historical screen or overlapping rows')
    seconds = {}
    for arm in [*arms, BF16]:
        folder = ORIGINAL/'screen32_metadata'/arm
        samples = [json.loads(line) for line in (folder/'samples.jsonl').read_text().splitlines()]
        require(len(samples) == 32 and [x['warmup'] for x in samples] == [True]+[False]*31 and
                [(x['filename'], x['seed']) for x in samples] == [(x['filename'], x['seed']) for x in rows[:32]]
                and all(np.isfinite(x['seconds']) and x['seconds'] > 0 for x in samples), 'Wrong screen timing '+arm)
        seconds[arm] = median(x['seconds'] for x in samples if not x['warmup'])
    cohort = [{k:row[k] for k in ('id','category','seed','filename')} for row in rows]
    donor = {row['method']:row['feature_cache_sha256'] for row in archive['runs'] if row['model'] == 'pixart'}
    primary = sorted(a for a in arms if seconds[a] <= 1.05*seconds[BASE])
    spec = dict(
        question='On the original PixArt-Σ quantization candidate set, what would minimizing measured image FID '
                 'have chosen instead of maximizing ImageReward with the same data and latency budget?',
        scope='Retrospective. The original ImageReward screen selected eight survivors for expansion. Historical '
              'FID128 was published for the expanded set. Some original PNGs may have been rerendered on expansion. '
              'Only the exact image bytes used for ImageReward or authenticated features of those bytes can enter the screen.',
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in (ORIGINAL/'screen32.json',
            ORIGINAL/'confirm128.json', ARCHIVE, MANIFEST)},
        methods=sorted(arms), quality_control=BF16, screen_rows=cohort[:32], validation_rows=cohort[32:],
        primary=dict(latency_limit_vs_svd32=1.05, baseline=BASE, eligible=primary,
            timing='Median original generation seconds on the 31 post-warmup rows. The original 42 runs had separate timing sessions.'),
        rule='Minimize exact float64 empirical Clean-FID32 between 32 ordinary generated PNGs and their 32 matched '
             'MJHQ images. Break exact ties by method name. ImageReward maximizes archived mean, then archived CLIP, '
             'then sorts by method name. Report all originally eligible quantized configurations and the fixed time-constrained set. '
             'Show the BF16 control separately. Compare both rank lists, top-eight overlap and physical aliases.',
        validation='Evaluate on the disjoint remaining 96 rows for every arm with a full authenticated bank. '
                   'Retain missing scores for winners without a bank. A restricted comparison picks both winners among '
                   'the eligible arms with complete 96 rows before using 96 scores. Use an identical CPU Clean-FID scorer. '
                   'Report pairwise FID-selector minus IR-selector and SVD32. Eight paired groups of 12 from category/ID '
                   'sort then index modulo eight. Approximate t(7) intervals describe sensitivity to rows at fixed seeds. '
                   'The 96 rows are disjoint from the 32 used for selection. Historical ImageReward conditioned the '
                   'expanded set and the complete FID128 outcomes were previously published. No final5000 changes.',
        expanded_feature_sha256=donor, reference128_sha256=digest(ROOT/'artifacts/fid_features/search128/real.npz'),
        median_seconds=seconds, categories32=dict(Counter(x['category'] for x in rows[:32])))
    freeze(OUT/'protocol.json', spec)
    return spec, screen, rows, archive


def feature_bank(path, expected, rows):
    require(digest(path) == expected, f'Changed feature file: {path}')
    with np.load(path, allow_pickle=False) as archive:
        features = archive['features']
        require(archive['ids'].tolist() == [r['id'] for r in rows] and features.shape == (len(rows), 2048)
                and features.dtype == np.float32 and np.isfinite(features).all(), f'Invalid features: {path}')
        return features, json.loads(archive['provenance'].item())


def bundle_validation(spec, rows, archive):
    """Freeze the 96-row slices while the full work directory and PNGs are available."""
    policy = archive['feature_policy']
    members = {}
    sources = {}
    donor = ROOT/'artifacts/fid_features/search128'
    paths = {'reference':donor/'real.npz', **{a:donor/'pixart'/(a+'.npz') for a in spec['expanded_feature_sha256']}}
    for arm, path in paths.items():
        expected = spec['reference128_sha256'] if arm == 'reference' else spec['expanded_feature_sha256'][arm]
        bank, meta = feature_bank(path, expected, rows)
        require(all(meta[k] == v for k,v in policy.items()), 'Different scorer on '+arm)
        if arm == 'reference':
            files = [Path(r['reference_image']) for r in rows]
        else:
            run = ROOT/'results/pixart/search1024'/arm
            files = [run/'images'/(r['filename']+'.png') for r in rows]
            require(read(run/'manifest.json') == rows and digest(run/'config.json') == meta['config_sha256'],
                    'Wrong 128-image run on '+arm)
        require(meta['image_hashes'] == [digest(p) for p in files], 'Donor no longer matches PNG/JPEG bytes on '+arm)
        members[arm] = bank[32:]
        sources[arm] = dict(original=str(path.relative_to(ROOT)), sha256=expected,
                            tail_array_sha256=hashlib.sha256(members[arm].tobytes()).hexdigest(),
                            image_sha256=meta['image_hashes'][32:])
    target = OUT/'validation96.npz'
    members['ids'] = np.array([r['id'] for r in rows[32:]])
    if target.exists():
        with np.load(target, allow_pickle=False) as data:
            require(set(data) == set(members) and all(np.array_equal(data[k],v) for k,v in members.items()),
                    'Changed validation bank')
    else:
        with NamedTemporaryFile(dir=OUT, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                np.savez_compressed(stream, **members)
                stream.flush()
                os.fsync(stream.fileno())
                os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
    freeze(OUT/'validation96.json', dict(protocol_sha256=digest(OUT/'protocol.json'), sources=sources,
           npz_sha256=digest(target), policy=policy))
    print('Bound 96 disjoint prompts for', len(paths)-1, 'historical deployments', flush=True)


def choose(allowed, measured):
    by_fid = sorted(allowed, key=lambda a:(measured[a]['fid32'], a))
    by_ir = sorted(allowed, key=lambda a:(-measured[a]['image_reward'], -measured[a]['clip_score'], a))
    return dict(count=len(allowed), fid=by_fid[0], image_reward=by_ir[0], fid_order=by_fid,
                image_reward_order=by_ir, top8_overlap=len(set(by_fid[:8]) & set(by_ir[:8])),
                spearman=float(spearmanr([measured[a]['fid32'] for a in allowed],
                                          [-measured[a]['image_reward'] for a in allowed]).statistic))


def compare96(banks, cohort):
    # Interleave the category-sorted rows so that every group has 12 records,
    # and the number of records of each category differs across groups by at most one.
    order = sorted(range(len(cohort)), key=lambda i:(cohort[i]['category'],cohort[i]['id']))
    groups = np.zeros(len(order), dtype=int)
    groups[order] = np.arange(len(order)) % 8
    require(len(cohort) == 96 and np.bincount(groups).tolist() == [12]*8, 'Invalid 96-row deletion groups')
    real = banks['reference']
    scores, deleted = {}, {}
    for arm,x in banks.items():
        if arm != 'reference':
            scores[arm] = fid_terms(x, real)['fid']
            deleted[arm] = [fid_terms(x[groups!=g], real[groups!=g])['fid'] for g in range(8)]
    return scores, deleted, groups


def contrast(scores, deleted, arm, control):
    if arm not in scores or control not in scores:
        return dict(arm=arm, control=control, available=False)
    delta = scores[arm]-scores[control]
    values = np.array(deleted[arm])-deleted[control]
    se = float(np.sqrt((7/8)*np.sum((values-values.mean())**2)))
    half = float(t.ppf(.975, 7)*se)
    return dict(arm=arm, control=control, available=True, delta=delta, t95=[delta-half, delta+half],
                deleted=values.tolist(), se=se)


def publish(spec, choices, measured, evaluation, extracted):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter

    identity = read(OUT/'physical_identity.json')
    require(identity['extraction_sha256'] == digest(OUT/'extraction.json') and identity['candidate_pairs'] == 861
            and identity['distinct_groups'] == 42 and not identity['unresolved'], 'Incomplete physical identity evidence')
    scores = evaluation['fid96']
    primary, restricted = choices['speed_constrained'], choices['expanded_only']
    control = primary['image_reward']
    contender = primary['fid']
    score = lambda a: f"{scores[a]:.4f}" if a in scores else '历史 96 图缺失'
    c = evaluation['contrasts']['expanded_only']['fid_minus_ir']
    winner96 = restricted['fid']
    ir96 = restricted['image_reward']
    new_count = sum(a['source_mode']=='fresh_cpu_extraction' for a in extracted['arms'].values())
    lines = [
        '# 在旧 PixArt-Σ 的 42 套量化配置中直接按图像 FID 选参','',
        f"原筛选用 ImageReward 评价每套配置在同一批 32 个提示词和种子上生成的图像。本次按 SHA-256 "
        f"找回全部 {len(measured)*32:,} 张原图，其中包含 BF16 对照的 32 张。"
        f"使用 CPU Clean-FID InceptionV3 提取 {new_count} 套配置的特征，其余配置复用已验证的同图特征。"
        "两种选择规则使用相同的原图与候选集合，新增生成图数为零。"
        "按归档的原生打包与激活量化设置检查全部 861 对配置，每对至少有一处物理差异。[逐对核验](physical_identity.json) "
        "此次选参方案登记时，原 ImageReward 排名和已扩展配置的历史 FID128 均已公开。", '',
        f"原始 SVD32 的逐图中位延迟为 {measured[BASE]['median_seconds']:.4f} 秒。按预先固定的 1.05 倍上限 "
        f"{1.05*measured[BASE]['median_seconds']:.4f} 秒，有 {primary['count']} 套原生量化配置入选。"
        "延迟取每套配置首张预热后的 31 次原始生成，模型之间的计时会话分开。"
        f"搜索面板有 {len(spec['categories32'])} 个 MJHQ 类别，未抽到车辆。验证面板有全部 10 类。"
        f"FID32 最优配置在原 ImageReward 的 42 套配置中排第 {choices['all']['image_reward_order'].index(contender)+1}。", '',
        '| 速度约束内的选择 | 配置 | 搜索 FID32 ↓ | ImageReward32 ↑ | 秒/图 | 另 96 张 FID ↓ |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for label,a in [('SVD32 基线',BASE),('直接最小化 FID32',contender),('最大化 ImageReward32',control),('全 BF16 对照',BF16)]:
        d = measured[a]
        lines.append(f"| {label} | `{a}` | {d['fid32']:.4f} | {d['image_reward']:.4f} | "
                     f"{d['median_seconds']:.4f} | {score(a)} |")
    lines += ['', f"在速度约束内，FID 从低到高与 ImageReward 从高到低的 Spearman 相关为 "
              f"{primary['spearman']:+.3f}，两份前八名重合 {primary['top8_overlap']}/8。"
              f"在全部 42 套配置中两种规则分别选择 `{choices['all']['fid']}` 和 `{choices['all']['image_reward']}`。",
              '', '## 保留的 96 条提示词','',
              f"历史流程只给 ImageReward 晋级者及指定对照追加了生成。速度约束内有 "
              f"{restricted['count']} 套量化配置保留了这 96 张图。限定在这个集合中，两种规则先在 32 张上各自选择，"
              f"再在另外 96 张上实测。`{winner96}` 的 FID96 为 **{score(winner96)}**，"
              f"`{ir96}` 为 **{score(ir96)}**。FID 选择减 ImageReward 选择为 **{c['delta']:+.4f}**，"
              f"配对八组删除的近似 95% 区间为 **[{c['t95'][0]:+.4f}, {c['t95'][1]:+.4f}]**。"
              "96 图比较受历史晋级条件影响。缺失的配置在表中留空。", '',
              '按配置先比较同一批、相同 N 的 FID。FID32 与 FID96 各用匹配的真实参考图，'
              '两个绝对数值受样本量偏差影响。删除组按类别再按 ID 排序后轮流分到八组，每组 12 条。', '',
              '[所有配置与两批 FID](scores.csv) · [两种选参规则与排名](selection.json) · '
              '[96 图配对检验](evaluation.json) · [原图及特征哈希](extraction.json) · [冻结协议](protocol.json)', '',
              '![PixArt 原始配置的 FID 与推理延迟](fid_latency.png)', '',
              '从仓库根目录执行以下命令可用随仓库提供的特征与原始 ImageReward 回执复算两批结果。', '',
              '```bash','CUDA_VISIBLE_DEVICES=\'\' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts '
              '.venv/bin/python scripts/fid_research/pixart_archive_screen.py score','```','']
    atomic_write_text(OUT/'report.md','\n'.join(lines))

    fig,(ax,right) = plt.subplots(1,2,figsize=(10.1,4.0),layout='constrained')
    def group(a):
        if a == BF16:
            return ('#49444d','s','BF16')
        if a == BASE:
            return ('#346c9b','s','SVD32')
        if a == contender:
            return ('#10775c','D','FID32 selection')
        if a == control:
            return ('#b05521','^','ImageReward selection')
        return ('#526f80','o','Within latency limit') if measured[a]['within_speed'] else ('#aeb4b9','o','Above latency limit')
    for axes,mapping,name in ((ax,{a:m['fid32'] for a,m in measured.items()},'Original 32 prompts'),
                              (right,scores,'Disjoint 96 prompts')):
        labelled = {}
        for a in sorted(mapping,key=lambda arm: arm in (BF16,BASE,contender,control)):
            color,marker,label = group(a)
            if axes is right and a == winner96 and a not in (BF16, BASE, contender, control):
                color,marker,label = '#10775c','p','FID32 in expanded subset'
            pt = axes.scatter(measured[a]['median_seconds'],mapping[a],marker=marker,s=40 if marker!='o' else 22,
                              edgecolor=color,facecolor=color if marker!='o' else 'none',linewidth=.95)
            labelled[label]=pt
        if axes is ax:
            axes.set_xscale('log')
            axes.xaxis.set_major_locator(FixedLocator([1.5, 2, 4, 8, 16, 32]))
            axes.xaxis.set_minor_locator(NullLocator())
        else:
            axes.xaxis.set_major_locator(FixedLocator([1.5, 2, 2.5, 3, 3.5]))
        axes.axvline(1.05*measured[BASE]['median_seconds'],color='#667680',ls=':',lw=.9)
        axes.xaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
        axes.set(title=name, xlabel='Original median latency (s/image)', ylabel=f'Clean-FID{32 if axes is ax else 96}')
        axes.grid(axis='y',alpha=.19)
        if axes is ax:
            axes.legend(labelled.values(),labelled.keys(),fontsize=7,loc='best',frameon=False)
        elif 'FID32 in expanded subset' in labelled:
            axes.legend([labelled['FID32 in expanded subset']], ['FID32 in expanded subset'],
                        fontsize=7, loc='lower right', frameon=False)
    fig.suptitle('PixArt-Σ · RTX 5090 · 1024 px · 20 steps')
    fig.savefig(OUT/'fid_latency.png',dpi=180)
    fig.savefig(OUT/'fid_latency.pdf', metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


def score():
    spec = read(OUT/'protocol.json')
    require(digest(OUT/'protocol.json') == '285817b06242ebfc18fe616f2e9ec0dfc09b485be44740992d6059c56b5d8d6e',
            'Changed historical FID rule')
    extracted = read(OUT/'extraction.json')
    v = read(OUT/'validation96.json')
    original = read(ORIGINAL/'screen32.json')
    require(digest(ORIGINAL/'screen32.json') == spec['source_sha256']['results/pixart/selection/screen32.json']
            and v['protocol_sha256'] == digest(OUT/'protocol.json') and digest(OUT/'validation96.npz') == v['npz_sha256']
            and set(extracted['arms']) == {*spec['methods'], BF16}, 'Wrong comparison inputs')
    r = extracted['reference']
    real, refmeta = feature_bank(ROOT/r['feature'],r['feature_sha256'],spec['screen_rows'])
    require(extracted['screen_sha256'] == digest(ORIGINAL/'screen32.json') and extracted['n'] == 32
            and extracted['source_manifest_sha256'] == spec['source_sha256']['artifacts/data/search.json']
            and all(refmeta[k] == v for k,v in extracted['scorer'].items()), 'Unmatched extraction or reference provenance')
    measured = {}
    old_ranks = {Path(x['run']).name:x for x in original['ranking']}
    for arm in [*spec['methods'], BF16]:
        entry = extracted['arms'][arm]
        x, meta = feature_bank(ROOT/entry['feature'],entry['feature_sha256'],spec['screen_rows'])
        folder = ORIGINAL/'screen32_metadata'/arm
        metrics = read(folder/'metrics.json')
        require(digest(folder/'metrics.json') == entry['metrics_sha256'] and entry['status'] == 'available'
                and meta['image_hashes'] == entry['image_hashes'] and len(meta['image_hashes']) == 32
                and all(meta[k] == value for k,value in extracted['scorer'].items()) and meta['method'] == arm,
                'Invalid screening features on '+arm)
        ir = metrics['metrics']['image_reward']['mean']
        clip = metrics['metrics']['clip_score']['mean']
        if arm != BF16:
            require(digest(folder/'metrics.json') == old_ranks[arm]['metrics_sha256'] and
                    abs(ir-old_ranks[arm]['mean_image_reward']) < 1e-12 and
                    abs(clip-old_ranks[arm]['mean_clip_score']) < 1e-12,'ImageReward screen changed on '+arm)
        measured[arm] = dict(fid32=fid_terms(x,real)['fid'], image_reward=ir, clip_score=clip,
                             median_seconds=spec['median_seconds'][arm], within_speed=arm in spec['primary']['eligible'],
                             state_fingerprint=entry['state_fingerprint'], feature_sha256=entry['feature_sha256'])
    eligible = spec['primary']['eligible']
    full = sorted(spec['methods'])
    expanded = sorted(set(eligible) & set(spec['expanded_feature_sha256']))
    choices = {k:choose(arms,measured) for k,arms in [('speed_constrained',eligible),('all',full),('expanded_only',expanded)]}
    require(choices['all']['image_reward_order'] == [Path(x['run']).name for x in original['ranking']],
            'ImageReward comparator cannot reproduce the original ranking')

    # Freeze selections, including selections conditioned on the existence of 96 more images,
    # before consulting the values in the validation arrays.
    freeze(OUT/'selection.json',dict(protocol_sha256=digest(OUT/'protocol.json'),
           extraction_sha256=digest(OUT/'extraction.json'),choices=choices,measured=measured))
    with np.load(OUT/'validation96.npz', allow_pickle=False) as data:
        require(set(data)=={'ids','reference',*spec['expanded_feature_sha256']} and
                data['ids'].tolist()==[r['id'] for r in spec['validation_rows']], 'Wrong validation bank coverage')
        banks = {a:data[a] for a in data if a!='ids'}
    for a,x in banks.items():
        require(x.shape == (96,2048) and x.dtype == np.float32 and np.isfinite(x).all() and
                hashlib.sha256(x.tobytes()).hexdigest() == v['sources'][a]['tail_array_sha256'], 'Invalid '+a)
    scores, deleted, groups = compare96(banks,spec['validation_rows'])
    contrasts = {k:{'fid_minus_ir':contrast(scores,deleted,ch['fid'],ch['image_reward']),
                    'fid_minus_svd':contrast(scores,deleted,ch['fid'],BASE),
                    'ir_minus_svd':contrast(scores,deleted,ch['image_reward'],BASE)} for k,ch in choices.items()}
    report = dict(selection_sha256=digest(OUT/'selection.json'), validation_sha256=digest(OUT/'validation96.json'),
                  fid96=scores, deleted=deleted, contrasts=contrasts,
                  deletion_groups={r['id']:int(g) for r,g in zip(spec['validation_rows'],groups,strict=True)})
    freeze(OUT/'evaluation.json', report)
    lines = io.StringIO()
    w = csv.writer(lines, lineterminator="\n")
    w.writerow(['method','fid32','image_reward32','clip_score32','median_seconds','within_speed','fid96'])
    for a in [*choices['all']['fid_order'], BF16]:
        w.writerow([a, *(measured[a][k] for k in ('fid32','image_reward','clip_score','median_seconds','within_speed')), scores.get(a)])
    atomic_write_text(OUT/'scores.csv', lines.getvalue())
    publish(spec, choices, measured, report, extracted)
    for name,ch in choices.items():
        print(name,ch['count'],ch['fid'],ch['image_reward'],ch['spearman'],contrasts[name]['fid_minus_ir'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare','bind96','score'])
    stage = parser.parse_args().stage
    if stage == 'score':
        score()
    else:
        spec, _, rows, archive = prepare()
        if stage == 'bind96':
            bundle_validation(spec,rows,archive)
