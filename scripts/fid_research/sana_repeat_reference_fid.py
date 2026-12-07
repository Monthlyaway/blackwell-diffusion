"""Rescore two fixed ordinary kernel realizations while changing only the real-reference bank."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from atomic_metadata import atomic_write_text
from blackwell_quant.evaluation import ImageEvaluator
from compare_flux_supervisors import read_feature
from pixart_large_real_fit import REAL, real_bank
from search_fid_features import cache_features, fid_terms
import sana_public_bias_repeat as repeat

fold, stock, study = repeat.fold, repeat.stock, repeat.study
read, freeze, digest, require = repeat.read, repeat.freeze, repeat.digest, repeat.require
OUT = repeat.OUT / 'training_references'
SALT = 'public-sana-repeat-fixed-gen-reference-80-v1/'


def partitions(rows):
    pools = {}
    for i, row in enumerate(rows):
        pools.setdefault(row['category'], []).append(i)
    require(sorted(map(len, pools.values())) == [250] * 10, 'Unbalanced MJHQ2500 reference bank')
    for col in pools.values():
        col.sort(key=lambda i: sha256((SALT + rows[i]['id']).encode()).digest())
    return [[i for c in sorted(pools) for i in pools[c][8*j:8*j+8]] for j in range(31)]


def inputs():
    rows = read(fold.OUT / 'search80.json')
    rr = read(REAL / 'manifest.json')
    rp = read(REAL / 'protocol.json')
    require(digest(REAL / 'manifest.json') == rp['manifest_sha256'] and
            digest(fold.OUT / 'search80.json') == read(fold.OUT / 'protocol.json')['search_manifest_sha256'],
            'Changed scoring panels')
    real_paths = [Path(r['reference_image']) for r in rows]
    hashes = [digest(p) for p in real_paths]
    large_hashes = [digest(Path(r['reference_image'])) for r in rr]
    require(sha256('\n'.join(large_hashes).encode()).hexdigest() == rp['ordered_image_hashes_sha256'],
            'Training reference JPEGs differ from the feature bank')
    require(set(hashes).isdisjoint(large_hashes) and {r['id'] for r in rows}.isdisjoint(r['id'] for r in rr),
            'Independent references contain a matched image')
    complete = repeat.authenticated_marker(repeat.OUT, 'completion.json', 'verified.sha256')
    source = read(repeat.OUT / 'results.json')
    end = read(repeat.OUT / 'completion.json')
    sels = read(fold.OUT / 'selection.json')
    scorer = read(fold.OUT / 'protocol.json')['scorer']
    require(end['results_sha256'] == digest(repeat.OUT / 'results.json') and
            end['source_selection_sha256'] == digest(fold.OUT / 'selection.json') and
            rp['scoring']['weights_sha256'] == scorer['weights'] and rp['scoring']['evaluation_source_sha256'] == scorer['extractor_sha256'],
            'Different native results or Inception weights')
    banks = {}
    matched = None
    for session, folder, ordinary, arms in [('first', fold.OUT / 'search80', sels['ordinary'], fold.ARMS),
                                          ('repeat', repeat.OUT, source['ordinary'], repeat.ARMS)]:
        require(ordinary['n'] == len(rows) == 80 and ordinary['run'] == digest(folder / 'execution.json'), 'Different native run')
        for arm in ['reference', *arms]:
            feat, _ = read_feature(folder / 'features' / (arm + '.npz'), rows, ordinary['feature_sha256'][arm],
                                   dict(scorer, run=ordinary['run'], source=arm,
                                        ordered_receipts_sha256=ordinary['ordered_receipts_sha256']))
            require(feat.shape == (80, 2048) and feat.dtype == np.float32, 'Invalid feature shape')
            if arm != 'reference':
                banks[session + '/' + arm] = feat
            elif matched is None:
                matched = feat
            else:
                require(np.array_equal(matched, feat), 'Different matched reference across sessions')
    groups = partitions(rr)
    design = dict(source_sha256='0a422826d719278361cf499eddf3510b05ae8f5b9ee5c78cfde2a08753d70ade', repeat_completion_sha256=complete,
                  real2500_sha256=digest(REAL / 'real_fit2500.json'), large_manifest=rp['manifest_sha256'],
                  repeats=source['ordinary']['feature_sha256'], first=sels['ordinary']['feature_sha256'],
                  cpu_scorer=rp['scoring'], gpu_scorer=scorer, matched_jpegs=study.objhash(hashes),
                  real2500_jpegs=study.objhash(large_hashes), partition_salt=SALT,
                  ordered_disjoint_subsets=study.objhash(groups), arms=list(banks),
                  objective='On fixed native images, change the references to the complete independent 2500-image training bank. Rescore original four-way search and two-arm repeat without changing the earlier frozen winner. Also test 31 disjoint category-balanced subsets of 80 references from this bank.',
                  sensitivity='Hold all 2500 reference features fixed when deleting one balanced group of 10 generated prompts. The matched original interval deletes both reference and generated rows. Reference subsets reuse identical native generations; ranges are descriptive.',
                  registration='Follow-up after the same-seed native rank reversal and the independent FID400 were observed. No new image generation or hyperparameter tuning.')
    freeze(OUT / 'design.json', design)
    freeze(OUT/'implementation.json', dict(design_sha256=digest(OUT/'design.json'), source_sha256=digest(Path(__file__)),
           change='Convert NumPy reversal count to a Python integer for JSON serialization.'))
    return rows, banks, matched, rr, groups, real_paths, source


def compare(banks, ref, indices=slice(None)):
    scores = {key: fid_terms(x[indices], ref)['fid'] for key, x in banks.items()}
    delta = {s: scores[s+'/early'] - scores[s+'/stock'] for s in ('first', 'repeat')}
    delta['change'] = delta['repeat'] - delta['first']
    winner = min(fold.ARMS, key=lambda arm: scores['first/'+arm])
    return dict(scores=scores, early_minus_stock=delta, original_four_arm_winner=winner)


def run(prepare_only):
    rows, banks, matched, rr, groups, paths, prior = inputs()
    if prepare_only:
        return
    large = real_bank(rr)
    scorer = read(REAL / 'protocol.json')['scoring']
    torch.set_num_threads(scorer['threads'])
    torch.set_num_interop_threads(1)
    cache = OUT / 'matched80_cpu.npz'
    cpu = cache_features(cache, ImageEvaluator(device='cpu', batch_size=scorer['batch_size']), rows, paths,
                         {k:v for k,v in scorer.items() if k != 'manifest_sha256'},
                         dict(manifest_sha256=digest(fold.OUT / 'search80.json')))
    direct = compare(banks, matched)
    for session, pair in prior['fids'].items():
        for arm, score in pair.items():
            require(abs(score-direct['scores'][session+'/'+arm]) < 1.e-8, 'Failed to reproduce native matched FID80')
    larger = compare(banks, large)
    cpu_score = compare(banks, cpu)
    labels = repeat.balanced(rows, count=8)
    deleted = [compare(banks, large, labels != g)['early_minus_stock'] for g in range(8)]
    intervals = {k:repeat.confidence(v, [d[k] for d in deleted]) for k,v in larger['early_minus_stock'].items()}
    panels = [compare(banks, large[i]) for i in groups]
    switches = sum(bool(np.sign(q['early_minus_stock']['first']) != np.sign(q['early_minus_stock']['repeat'])) for q in panels)
    counts = dict(Counter(q['original_four_arm_winner'] for q in panels))
    result = dict(design_sha256=digest(OUT/'design.json'), implementation_sha256=digest(OUT/'implementation.json'), matched_gpu=direct, matched_cpu=cpu_score,
                  max_abs_cpu_gpu_matched_feature=float(np.abs(cpu-matched).max()), matched_cpu_sha256=digest(cache),
                  fixed_training2500=larger, generated_only_delete_group=intervals, disjoint_reference80=panels,
                  number_of_reversals=switches, first_winner_counts=counts, new_generated_images=0)
    freeze(OUT/'result.json',result)
    labels_cn = {'stock':'原始', 'early':'前十层', 'half':'全层半幅', 'full':'全层全幅'}
    lines = ['# 固定 SANA 生成图，更换 Clean-FID 的参考集', '',
             '两次普通推理的提示词、种子和物理权重相同。本次固定已有的所有生成特征，只更换参考端。独立参考库包含 MJHQ 收录的 2500 张 Midjourney 图像，每类 250 张，与原搜索的 80 张参考图没有相同 ID 或 JPEG。采用同一 Clean-Inception 权重，另把原 80 张参考图在 CPU 重提特征，以测量提取后端的影响。', '',
             '| 参考集 | 首次原始 | 首次前十层 | 重复原始 | 重复前十层 | 首次四选一 |',
             '| --- | ---: | ---: | ---: | ---: | --- |']
    for label, s in [('匹配 80，GPU',direct),('匹配 80，CPU',cpu_score),('独立 2500，CPU',larger)]:
        vals = [s['scores'][p+'/'+a] for p in ('first','repeat') for a in ('stock','early')]
        lines.append('| '+label+' | '+' | '.join(f'{v:.4f}' for v in vals)+' | '+labels_cn[s['original_four_arm_winner']]+' |')
    d = larger['early_minus_stock']
    lines.extend(['', f"使用 2500 张参考图时，前十层修正减原模型的差值，首次为 {d['first']:+.4f}，重复为 {d['repeat']:+.4f}。"
                  f"两个差值之差为 {d['change']:+.4f}。每个分数的生成端仍为 80 张，不能将该分数解释为 FID2500。"
                  '原 80 张生成图比较的赢家已经冻结，本次为事后诊断。', '',
                  f'从独立库中按类别取 31 组互斥的 80 张参考图，其中 {switches}/31 组在两次生成之间出现前十层与原模型排名反转。'
                  '每组都是相同的六套生成特征，不能作为 31 次生成复现实验。[全部分数、删组区间与子集结果](result.json) · [抽样协议](design.json) · [原始重复实验](../report.md)'])
    atomic_write_text(OUT/'report.md','\n'.join(lines)+'\n')


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--prepare', action='store_true')
    run(arg.parse_args().prepare)
