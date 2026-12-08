"""Fit a FLUX.1-dev per-prompt gain on original native images, then score an independent pair of banks."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
from inspect import getfile
from pathlib import Path
from statistics import stdev

import numpy as np
from scipy.stats import t

from atomic_metadata import atomic_write_text
from audit_next_round_data import lexical
from blackwell_quant.research import flux_dev
import flux_dev_pooled_fid as pooled
from paired_fid_sensitivity import paired_sensitivity
from pixart_poll_winner import store_result
from pixart_trajectory_metric import training_reference
from sana_mjhq_channel_optimizer import save_bank
from search_fid_features import digest, fid_terms
from verify_deployment_table import gaussian_fid

ROOT = pooled.panel.ROOT
SOURCE, DONOR = pooled.SOURCE, pooled.OUT
OUT = DONOR.parent / 'prompt_gain_fid_v1'
OLD = ROOT / 'artifacts/data/search.json'
NEW = DONOR / 'new_fit128.json'
LARGE = pooled.panel.PANELS / 'real_fit2500'
ARMS = ('unit', 'challenger')
POINTS = dict(unit=[1., 1.], challenger=[1., 1.0625])
read, row_hash = pooled.read, pooled.original.row_hash


def require(test, message):
    if not test:
        raise ValueError(message)


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT))


def tensor_hash(matrix):
    return hashlib.sha256(np.ascontiguousarray(matrix).tobytes()).hexdigest()


def before_generation():
    require(not (DONOR/'extra128/execution.json').exists() and not (DONOR/'selection.json').exists(),
            'Fit the prompt rule before the upstream second batch starts')


def embedding_bank(rows, encoder):
    require(flux_dev.provenance('encoder')['encoder_provenance'] == encoder,
            'Changed cached FLUX.1-dev CLIP/T5 text encoders')
    # read_embeddings checks the prompt bytes, provenance, dtype and shapes from the native call.
    vectors = [flux_dev.read_embeddings(row, encoder['sha256'])['pooled_prompt_embeds'][0].float().numpy()
               for row in rows]
    result = np.stack(vectors)
    require(result.shape == (len(rows), 768) and np.isfinite(result).all(), 'Invalid CLIP pooled conditions')
    return result


def register():
    import flux_prompt_response as policy

    study = read(SOURCE/'design.json')
    old, new = read(OLD), read(NEW)
    donor = pooled.panel.register()
    intent = read(DONOR/'challenger.json')
    require((study['model'], study['steps'], study['resolution'], study['guidance'], study['batch_size']) ==
            ('dev', 50, 1024, 3.5, 1) and study['source']['official'] == flux_dev.provenance('native')
            and intent['challenger'] == POINTS['challenger'] and intent['matched_winner'] == POINTS['unit']
            and intent['real2500'] == donor['real_features'] == digest(LARGE/'features.npz')
            and intent['new_fit_manifest'] == digest(NEW) == donor['new_manifest']
            and len(old) == len(new) == 128 and row_hash(old) == study['search']['selected_rows_sha256'],
            'Changed native physical endpoints, panel or reference bank')
    for fn in (lambda r:r['id'], lambda r:lexical(r['prompt']), lambda r:digest(Path(r['reference_image']))):
        require({fn(r) for r in old}.isdisjoint(fn(r) for r in new), 'Holdout overlaps the fitting prompts')
    files = [OLD, NEW, SOURCE/'design.json', SOURCE/'official/group_map.json', DONOR/'protocol.json',
             DONOR/'implementation.json', DONOR/'challenger.json', LARGE/'manifest.json',
             LARGE/'real_fit2500.json', Path(__file__), Path(policy.__file__), Path(flux_dev.__file__),
             Path(pooled.__file__), Path(pooled.screening.__file__), Path(pooled.images.__file__),
             Path(getfile(policy.FixedReference)), Path(getfile(fid_terms)), Path(getfile(training_reference)),
             Path(getfile(gaussian_fid)), Path(getfile(paired_sensitivity)), Path(pooled.original.__file__)]
    plan = dict(source_sha256={rel(p):digest(p) for p in files}, real2500=donor['real_features'], points=POINTS,
                train_rows_sha256=row_hash(old), holdout_rows_sha256=row_hash(new), scorer=study['feature_policy'],
                checkpoint=flux_dev.NATIVE_SHA256, encoder=study['source']['official']['encoder_provenance'],
                training='Both original endpoints are ordinary 50-step native samples on the same 128 prompts. '
                         'The prior nine-point screen against real2500 already selected this non-unit challenger. '
                         'Fit the prompt-dependent rule on these two image banks against all 2500 fixed real features. '
                         'Select by the full empirical FID of out-of-fold route assignments or either static endpoint. '
                         'Ties retain unit, then challenger, then adaptive. The deployed adaptive rule uses only '
                         'cached 768-dimensional pooled text condition available before sampling.',
                evaluation='The upstream pooled optimizer generates 128 disjoint prompts at both fixed endpoints for its '
                           'own fit. For this independent check, choose one existing ordinary generated image per prompt '
                           'under the archived rule and one per prompt for each static control. Primary is ordinary '
                           'unweighted FID versus the 128 matched JPEGs. Secondary FID uses fixed real2500, shared '
                           'with training. Report the frozen overall choice and the adaptive rule even if static wins.',
                intervals='Eight common random groups of 16 (PCG64 seed 20261208). For matched FID, delete the '
                          'same rows of both generated banks and matched real features. Report both contrasts against '
                          'static arms and two-sided t(7) intervals. For secondary real2500 keep all reference rows fixed.',
                deployment='Offline selection of physically generated PNG rows; no new generation calls. Dynamic '
                           'gain installation and per-prompt routing latency have not been measured.')
    path = OUT/'protocol.json'
    if path.exists():
        require(read(path)['plan'] == plan, 'Changed prompt selection protocol or implementation')
    else:
        before_generation()
        require(not (OUT/'selection.json').exists(), 'Protocol must precede selection')
        store_result(path, dict(registered_utc=datetime.now(timezone.utc).isoformat(), plan=plan))
    return study, old, new


def row_evidence(rows, embeddings, banks, locations):
    result = []
    for i,r in enumerate(rows):
        sources = {}
        for arm,paths in locations.items():
            sources[arm] = dict(image=rel(paths[i]), image_sha256=digest(paths[i]),
                                feature_sha256=tensor_hash(banks[arm][i]))
        result.append(dict(id=r['id'], seed=r['seed'], embedding_sha256=tensor_hash(embeddings[i]), images=sources))
    return result


def archive(split, rows, embeddings, banks, locations, feature_paths):
    path = OUT/(split+'_features.npz')
    save_bank(path, ids=np.asarray([r['id'] for r in rows]), pooled_clip=embeddings, **banks)
    receipt = OUT/(split+'_sources.json')
    store_result(receipt, dict(panel=row_hash(rows), archive=rel(path), archive_sha256=digest(path),
                               physical_feature_banks={k:dict(path=rel(p), sha256=digest(p)) for k,p in feature_paths.items()},
                               points=POINTS, rows=row_evidence(rows, embeddings, banks, locations)))
    return digest(receipt)


def fit(study, rows):
    import flux_prompt_response as policy

    path = OUT/'selection.json'
    if not path.exists():
        before_generation()
    screen, physical, large = pooled.screening.screen()
    require(screen['challenger'] == POINTS['challenger'], 'Changed challenger in original screen')
    banks = {arm:physical[tuple(point)] for arm,point in POINTS.items()}
    banks['reference'], _ = pooled.original.reference(SOURCE, study, 'search', rows)
    embeddings = embedding_bank(rows, study['source']['official']['encoder_provenance'])
    dirs = {a:SOURCE/'official/search'/pooled.original.label(p) for a,p in POINTS.items()}
    locations = {a:[d/'images'/(r['filename']+'.png') for r in rows] for a,d in dirs.items()}
    locations['reference'] = [Path(r['reference_image']) for r in rows]
    paths = {a:d/'features.npz' for a,d in dirs.items()}
    paths['reference'] = SOURCE/'search/real.npz'
    source = archive('train', rows, embeddings, banks, locations, paths)
    measured = policy.fit(embeddings, banks['unit'], banks['challenger'], large, [r['id'] for r in rows])
    for arm,point in POINTS.items():
        known = next(x['fid128_real2500'] for x in screen['points'] if x['gains'] == point)
        require(abs(measured['oof_scores'][arm] - known) < 1e-6, 'Physical FID does not reproduce original screen')
    if not path.exists():
        before_generation()
    timestamp = read(path)['frozen_utc'] if path.exists() else datetime.now(timezone.utc).isoformat()
    store_result(path, dict(frozen_utc=timestamp, protocol=digest(OUT/'protocol.json'), sources=source,
                            n=len(rows), real_n=len(large), new_images=0, **measured))
    result = read(path)
    write_fit_report(result)
    return result


def routed(banks, mask):
    mask = np.asarray(mask)
    require(mask.dtype == np.bool_ and mask.shape == (len(banks['unit']),)
            and banks['unit'].shape == banks['challenger'].shape, 'Invalid per-prompt endpoint assignment')
    return np.where(mask[:,None], banks['challenger'], banks['unit'])


def freeze_routes(rows, encoder, choice):
    import flux_prompt_response as policy

    embeddings = embedding_bank(rows, encoder)
    adaptive = policy.predict(choice['model'], embeddings)
    winner = choice['winner']
    require(winner in (*ARMS, 'adaptive'), 'Unknown fitted rule')
    selected = adaptive if winner == 'adaptive' else np.full(len(rows), winner == 'challenger', dtype=bool)
    path = OUT/'holdout_routes.json'
    store_result(path, dict(selection=digest(OUT/'selection.json'), manifest=digest(NEW),
                            encoder_sha256=encoder['sha256'], pooled_clip_sha256=tensor_hash(embeddings),
                            ids=[r['id'] for r in rows], selected=winner, adaptive_challenger=adaptive.tolist(),
                            selected_challenger=selected.tolist()))
    return embeddings, adaptive, selected


def holdout_reports(banks, large, adaptive, selected):
    methods = dict(unit=banks['unit'], challenger=banks['challenger'], adaptive=routed(banks, adaptive),
                   selected=routed(banks, selected))
    scores = {}
    for key, ref in [('matched_real128', banks['reference']), ('fixed_real2500', large)]:
        scores[key] = {arm:fid_terms(x, ref)['fid'] for arm,x in methods.items()}
        for arm,x in methods.items():
            require(abs(scores[key][arm] - gaussian_fid(x, ref)) < 1e-7, 'Independent feature FID differs')
    comparisons = {}
    for arm in ('adaptive','selected'):
        for control in ARMS:
            diff = paired_sensitivity(methods[arm], methods[control], banks['reference'], groups=8, seed=20261208)
            require(abs(diff['full']['difference'] - (scores['matched_real128'][arm] - scores['matched_real128'][control]))
                    < 1e-7, 'Paired contrast does not reproduce standalone FIDs')
            comparisons[arm+'_minus_'+control] = diff
    groups = next(iter(comparisons.values()))['omitted_indices']
    fixed_deletes = []
    for omit in groups:
        keep = np.ones(len(banks['unit']), dtype=bool)
        keep[omit] = False
        fixed_deletes.append({a:fid_terms(x[keep], large)['fid'] for a,x in methods.items()})
    secondary = {}
    for arm in ('adaptive', 'selected'):
        for control in ARMS:
            delta = scores['fixed_real2500'][arm] - scores['fixed_real2500'][control]
            draws = [d[arm]-d[control] for d in fixed_deletes]
            se = (len(groups)-1)*stdev(draws)/np.sqrt(len(groups))
            margin = float(t.ppf(.975, len(groups)-1))*se
            secondary[arm+'_minus_'+control] = dict(delta=delta, deleted=draws, se=float(se),
                                                     approximate_t95=[delta-margin,delta+margin])
    return scores, comparisons, secondary


def evaluate(study, old, rows):
    path = OUT/'selection.json'
    require(path.is_file() and (DONOR/'selection.json').is_file(), 'Frozen fit and completed two-arm donor are required')
    choice = fit(study, old)
    require(choice['protocol'] == digest(OUT/'protocol.json') and choice['sources'] == digest(OUT/'train_sources.json'),
            'Changed fit or source data')
    # Freeze routes from the text input alone before opening any second-batch image features.
    embeddings, adaptive, selected = freeze_routes(rows, study['source']['official']['encoder_provenance'], choice)
    folder = DONOR/'extra128'
    ex = read(folder/'execution.json')
    require(ex['points'] == POINTS and ex['rows'] == digest(NEW) and ex['ordinary'] is True and
            ex['scorer'] == study['feature_policy'] and ex['source_design'] == digest(SOURCE/'design.json') and
            ex['implementation'] == digest(DONOR/'implementation.json') and ex['challenger'] == digest(DONOR/'challenger.json')
            and datetime.fromisoformat(choice['frozen_utc']) < datetime.fromisoformat(ex['started_utc']),
            'Changed second-batch provenance or post-generation selection')
    run = digest(folder/'execution.json')
    banks, report = pooled.images.measure(folder, rows, list(ARMS), run, ex['scorer'])
    donor = read(DONOR/'selection.json')
    require(donor['run'] == run and donor['points'] == POINTS and donor['manifest'] == digest(NEW)
            and donor['new_images'] == 2*len(rows) and donor['new_bank']['feature_sha256'] == report['feature_sha256']
            and donor['new_bank']['ordered_receipts_sha256'] == report['ordered_receipts_sha256'],
            'Changed donor image banks or rows')
    locations = {a:[folder/'images'/a/(r['filename']+'.png') for r in rows] for a in ARMS}
    locations['reference'] = [Path(r['reference_image']) for r in rows]
    evidence = archive('holdout', rows, embeddings, banks, locations, {k:folder/'features'/(k+'.npz') for k in banks})
    large = training_reference(old+rows)
    scores, comparisons, secondary = holdout_reports(banks, large, adaptive, selected)
    require(all(abs(scores['fixed_real2500'][a] - donor['scores'][a]['second']) < 1e-7 for a in ARMS),
            'Held-out static scores do not reproduce donor')
    receipt = dict(selection=digest(path), sources=evidence, routes=digest(OUT/'holdout_routes.json'),
                   donor=digest(DONOR/'selection.json'), n=len(rows), new_images=0, reused_images=2*len(rows),
                   winner=choice['winner'], counts_challenger=dict(adaptive=int(adaptive.sum()), selected=int(selected.sum())),
                   scores=scores, paired_matched=comparisons, paired_fixed_real2500=secondary, latency=None)
    publish_holdout(receipt)
    store_result(OUT/'outcome.json', receipt)
    return receipt


NAMES = dict(unit='官方单位增益', challenger='前馈增益 1.0625', adaptive='提示词预测', selected='训练选中')


def write_fit_report(result):
    scores = result['oof_scores']
    lines = ['# 用完整图像 FID 拟合 FLUX.1-dev 的提示词增益', '',
             '原生 SVDQ NVFP4 的两套静态配置均在同一组 128 条 MJHQ 提示上完成过 50 步、1024×1024、'
             'CFG 3.5 的单图生成。原搜索在九个配置中用 2,500 张 MJHQ 训练参考图选出了前馈增益 1.0625。'
             '使用 128 张匹配参考时，单位增益在这两套配置中领先。本实验检验能否从推理前已有的 CLIP '
             '文本向量判断哪些提示更适合提高前馈增益。[物理端点](../pooled_fid_v1/challenger.json) · '
             '[权重误差与图像 FID](../packed_weight_audit_v1/REPORT.zh.md)', '',
             '对同一提示，在单位增益图组中替换一张高增益图，再在高增益图组中反向替换一张单位增益图。'
             '两次完整图像 FID 的有向变化取平均，得到这个提示的训练标签。以 768 维 pooled CLIP '
             '条件做带截距的岭回归，预测变化小于零时提高前馈增益。每折重新计算该折训练图像的替换标签，'
             '然后把四折留出提示各自选中的图像合并计算一个完整的 FID。最终动态模型用全部 128 条重新拟合。'
             '[模型与精确 FID 替换实现](../../../scripts/fid_research/flux_prompt_response.py) · [预先冻结的协议](protocol.json)', '',
             '| 训练选项 | 128 张生成图对固定 2,500 张参考图的 FID |',
             '| --- | ---: |']
    for name in (*ARMS, 'adaptive'):
        lines.append(f"| {NAMES[name]} | {scores[name]:.6f} |")
    lines += ['', f"四折留出预测在 {result['oof_challenger_count']}/128 条提示上选择提高前馈增益。"
              f"按上述三者的实际图像 FID 选中**{NAMES[result['winner']]}**。两个端点均来自历史原生生成，"
              '本次拟合额外生成 0 张。端点先在这些训练图上筛选，因此交叉拟合分数仍用于开发。'
              '[拟合系数、逐提示成本及选择](selection.json) · [逐图收据](train_sources.json) · [拟合特征](train_features.npz)', '',
              '独立测量使用另一组 128 条已冻结的提示。每个提示从该提示的两张原生图中按冻结规则选择一张，'
              '按匹配的 128 张参考 JPEG 计算主 FID，并使用固定 2,500 张训练参考图计算次要 FID。'
              '保留单位增益、常数高增益、完整拟合的文本规则和训练选中的配置。该组也参与上游静态增益的拟合。'
              '本实验使用离线逐行选择，动态安装和执行增益的端到端延迟需要另行测量。'
              '[独立面板](../pooled_fid_v1/new_fit128.json)', '', '从仓库根目录运行。', '', '```bash',
              "export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4",
              'unset MKL_NUM_THREADS', 'export PYTHONPATH=scripts/fid_research:src:scripts:vendor/deepcompressor',
              '.venv/bin/python scripts/fid_research/flux_dev_prompt_gain_fid.py fit',
              '# 上游 pooled_fid_v1/selection.json 完成后执行',
              '.venv/bin/python scripts/fid_research/flux_dev_prompt_gain_fid.py evaluate', '```']
    atomic_write_text(OUT/'README.md', '\n'.join(lines)+'\n')


def publish_holdout(result):
    lines = ['# FLUX.1-dev 提示词增益的独立 128 图检验', '',
             '每组对 128 条新提示词和固定扩散种子各使用一张实际生成图。静态两端点共提供 256 张原生图。'
             '8 组配对删除敏感性区间覆盖提示词及固定种子上的抽样变化。', '',
             '| 固定策略 | 提高前馈增益的提示数 | FID128，匹配 128 参考 | FID128，固定 2500 参考 |',
             '| --- | ---: | ---: | ---: |']
    counts = dict(unit=0, challenger=result['n'], **result['counts_challenger'])
    for name in NAMES:
        f = result['scores']
        lines.append(f"| {NAMES[name]} | {counts[name]} | {f['matched_real128'][name]:.6f} | {f['fixed_real2500'][name]:.6f} |")
    lines.extend(['', '| 训练选中策略减静态端点 | 匹配参考 ΔFID [约 95% 区间] | 固定参考 ΔFID [约 95% 区间] |',
                  '| --- | ---: | ---: |'])
    for control in ARMS:
        key = 'selected_minus_'+control
        matched = result['paired_matched'][key]
        large = result['paired_fixed_real2500'][key]
        fmt = lambda value,ci:f'{value:+.6f} [{ci[0]:+.6f}, {ci[1]:+.6f}]'
        lines.append(f"| {NAMES[control]} | {fmt(matched['full']['difference'], matched['approximate_t95'])} | "
                     f"{fmt(large['delta'], large['approximate_t95'])} |")
    lines += ['', '每张图沿用普通部署生成的 1024 像素 PNG，以及在原 GPU 提取的 2048 维 clean Inception 特征。'
             '依据固定文本策略逐行取样，动态部署的提示词选择与切换权重延迟待测。'
             '[各行端点、PNG 和特征哈希](holdout_sources.json) · [冻结选择](selection.json) · [配对区间](outcome.json)']
    atomic_write_text(OUT/'holdout.md', '\n'.join(lines)+'\n')


def main(stage):
    study, old, new = register()
    if stage == 'fit':
        fit(study, old)
    if stage == 'evaluate':
        evaluate(study, old, new)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register', 'fit', 'evaluate'))
    stage = parser.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main(stage)
