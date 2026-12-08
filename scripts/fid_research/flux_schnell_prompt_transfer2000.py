"""Score frozen text-only gain rules by routing ordinary FLUX.1-schnell images on MJHQ2000."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import t

from atomic_metadata import atomic_write_text
from audit_next_round_data import lexical
from flux_schnell_prompt_transfer import embeddings
from flux_prompt_response import predict
import flux_supervisor_holdout as donor
from pixart_poll_winner import store_result
from sana_mjhq_channel_optimizer import save_bank
from search_fid_features import digest, fid_terms
from verify_deployment_table import gaussian_fid

ROOT = donor.ROOT
OUT = ROOT / 'results/flux/prompt_gain_transfer2000_v1'
FIT = OUT.parent / 'prompt_gain_transfer_v1'
DEV = ROOT / 'results/flux_dev/prompt_gain_fid_v1'
PANEL = ROOT / 'results/fid_protocol/verification2000.json'
CONTROLS = ('unit', 'challenger', 'official')
ADAPTIVE = ('local_adaptive', 'dev_adaptive')
PAIRS = [(a, b) for a in ADAPTIVE for b in CONTROLS] + [('dev_adaptive', 'local_adaptive')]
read = donor.read


def require(value, message):
    if not value:
        raise ValueError(message)


def rel(path):
    return str(path.relative_to(ROOT))


def load_design():
    intent = read(OUT / 'intent.json')
    require(all(digest(ROOT / p) == h for p, h in intent['source_sha256'].items()), 'Changed registered inputs')
    rows = read(PANEL)
    fit = read(FIT / 'selection.json')
    dev = read(DEV / 'selection.json')
    require(fit['dev_selection'] == digest(DEV / 'selection.json') and fit['dev_model'] == dev['model']
            and fit['dev_winner'] == dev['winner'] and fit['protocol'] == digest(FIT / 'protocol.json')
            and fit['training_sources'] == digest(FIT / 'train_sources.json'), 'Different fitted routing rule')
    comparison_panels = [ROOT / p for p in ('artifacts/data/search.json','artifacts/data/search_confirm256.json',
                         'results/flux_dev/pooled_fid_v1/new_fit128.json','results/fid_protocol/final5000.json',
                         'results/fid_protocol/real_fit2500/manifest.json')]
    require(len(rows) == 2000 and sorted(Counter(r['category'] for r in rows).values()) == [200]*10,
            'Different verification panel')
    for field in [lambda r:r['id'], lambda r:lexical(r['prompt']), lambda r:digest(Path(r['reference_image']))]:
        ids = {field(r) for r in rows}
        require(len(ids) == len(rows) and all(ids.isdisjoint(field(r) for r in read(p)) for p in comparison_panels),
                'Duplicate prompt, ID, or JPEG across training, confirmation or final evaluation')
    path = OUT/'implementation.json'
    if not path.exists():
        require(not (donor.SHARED/'confirmation.json').exists() and not (donor.OUT/'confirmation.json').exists(),
                'Bind fitted rules before FID2000 results')
    files = [OUT/'intent.json', FIT/'selection.json', FIT/'protocol.json', FIT/'train_sources.json',
             Path(__file__).resolve(),Path(embeddings.__code__.co_filename),Path(donor.verified.__code__.co_filename),
             Path(fid_terms.__code__.co_filename),Path(gaussian_fid.__code__.co_filename),*comparison_panels]
    store_result(path,dict(sources={rel(p):digest(p) for p in files}, n=len(rows),
                           checked_disjoint_fields=['id','normalized_prompt','reference_jpeg_sha256']))
    return rows, fit


def assign(rows, fit):
    require(rows == read(PANEL), 'Route only the registered ordered panel')
    design = read(donor.SEARCH / 'design.json')
    cache = ROOT / 'artifacts/embeddings/flux'
    encoder = read(cache / 'provenance.json')
    require(encoder == design['source']['official']['encoder_provenance'], 'Different schnell text encoder')
    text = embeddings(rows,design)
    local = predict(fit['local']['model'],text)
    dev = predict(fit['dev_model'],text)
    route = dict(selection=digest(FIT/'selection.json'), intent=digest(OUT/'intent.json'), panel=digest(PANEL),
                 implementation=digest(Path(__file__)), embeddings_source=digest(Path(embeddings.__code__.co_filename)),
                 encoder=encoder['sha256'], text_sha256=sha256(text.tobytes()).hexdigest(),
                 ids=[r['id'] for r in rows], local_adaptive=local.tolist(), dev_adaptive=dev.tolist())
    store_result(OUT/'routes.json',route)
    return text, {name:np.array(route[name],dtype=bool) for name in ADAPTIVE}


def physical_banks(rows):
    root = donor.SHARED
    parent = read(root/'confirmation.json')
    final = read(donor.OUT/'confirmation.json')
    design = read(root/'design.json')
    require(parent['selection_sha256'] == digest(root/'selection.json') and parent['count'] == final['n'] == len(rows)
            and final['selection_sha256'] == digest(donor.OUT/'selection.json'), 'Unsealed source measurements')
    canonical = {'unit':donor.label(donor.BASE), 'challenger':donor.label((1.,1.0625)), 'official':'official'}
    require([final['roles'][r] for r in ('custom_unit','radius_adjusted','official')] == list(canonical.values()),
            'Changed gain endpoints in FID2000')
    ref_path = root/donor.SPLIT/'real.npz'
    reference, meta = donor.read_feature(ref_path,rows,parent['scores']['official']['ref_features_sha256'],design['feature_policy'])
    require(meta['image_hashes'] == [digest(Path(r['reference_image'])) for r in rows], 'Reference JPEG mismatch')
    banks, sources = {'reference':reference}, {'reference':dict(path=rel(ref_path),sha256=digest(ref_path))}
    for role, key in canonical.items():
        arm_root = root if key in parent['scores'] else donor.OUT
        control = 'official' if role == 'official' else 'custom'
        gains = (1.,1.0625) if role == 'challenger' else donor.BASE
        folder = arm_root/control/donor.SPLIT/donor.label(gains)
        score = read(folder/'fid.json')
        require(score['gains'] == list(gains) and (arm_root != root or parent['scores'][key] == score),
                'Unmatched source gains or score receipt')
        banks[role] = donor.verified(folder,rows,design,score,control,arm_root)
        sources[role] = dict(path=rel(folder/'features.npz'),sha256=score['features_sha256'],
                             config=digest(folder/'config.json'),manifest=digest(folder/'manifest.json'),
                             image_fid2000=final['terms'][key]['fid'])
    return banks, sources


def scores_with_deletes(images, reference, groups=10):
    n = len(reference)
    require(n % groups == 0 and set(images) == set((*CONTROLS,*ADAPTIVE)), 'Invalid comparison panel')
    folds = np.random.default_rng(20261207).permutation(n).reshape(groups,-1)
    full = {k:fid_terms(x,reference)['fid'] for k,x in images.items()}
    deleted = []
    for omitted in folds:
        keep = np.ones(n,dtype=bool)
        keep[omitted] = False
        deleted.append({k:fid_terms(x[keep],reference[keep])['fid'] for k,x in images.items()})
    contrasts = {}
    for a,b in PAIRS:
        delta = full[a] - full[b]
        diffs = np.array([row[a]-row[b] for row in deleted])
        se = float(np.sqrt(groups-1) * np.std(diffs))
        radius = float(t.ppf(.975,groups-1) * se)
        contrasts[a+'_minus_'+b] = dict(delta=delta,approximate_t95=[delta-radius,delta+radius],se=se)
    return dict(scores=full, deleted=deleted, contrasts=contrasts,
                group_hash=sha256(folds.astype('<i8').tobytes()).hexdigest())


def timing_candidate(scores, local_winner, dev_winner):
    cutoff = min(scores[k] for k in CONTROLS)
    eligible = [arm for arm,winner in zip(ADAPTIVE,(local_winner,dev_winner),strict=True)
                if winner == 'adaptive' and scores[arm] < cutoff]
    return min(eligible,key=scores.get,default=None)


def render(receipt):
    score = receipt['statistics']['scores']
    labels = dict(unit='自定义 SVD32 原始增益',challenger='固定前馈增益 1.0625',official='官方 Nunchaku NVFP4',
                  local_adaptive='schnell 图像 FID 学得的文本规则',dev_adaptive='从 dev 转移的文本规则')
    text = ['# FLUX.1-schnell 提示词增益的独立 FID2000','',
            '每条 MJHQ 提示在两套原生增益下均有 4 步、1024×1024 的普通生成图。两种文本规则在打开此面板前冻结，此处按提示从相应端点选一张实图。参考图为同一批 2,000 条提示的 MJHQ 图像。','',
            '| 配置 | FID2000 | 使用高增益的提示数 |','| --- | ---: | ---: |']
    for arm in (*CONTROLS,*ADAPTIVE):
        count = receipt['high_gain_counts'].get(arm,{'unit':0,'challenger':receipt['n']}.get(arm,'—'))
        text.append(f'| {labels[arm]} | {score[arm]:.5f} | {count} |')
    text += ['', '| 比较 | ΔFID2000 | 十个配对删组的近似 95% 区间 |','| --- | ---: | --- |']
    for a,b in PAIRS:
        c = receipt['statistics']['contrasts'][a+'_minus_'+b]
        lo,hi = c['approximate_t95']
        text.append(f"| {labels[a]} 减 {labels[b]} | {c['delta']:+.5f} | [{lo:+.5f}, {hi:+.5f}] |")
    chosen = receipt['timing_candidate']
    text += ['', '达到预先登记的硬件测速条件的是'+labels[chosen]+'。' if chosen else '本轮两个文本规则均未达到预先登记的硬件测速条件。',
             '此处的路由复用普通生成图，新增去噪调用为零。动态权重安装的延迟需要另外实测。','',
             '[规则与门槛](intent.json) · [逐提示路由](routes.json) · [逐臂特征来源与完整删组](outcome.json)']
    atomic_write_text(OUT/'README.md','\n'.join(text)+'\n')


def evaluate(stage):
    rows, fit = load_design()
    if stage == 'prepare':
        return
    text, routes = assign(rows,fit)
    if stage == 'routes':
        return
    banks, sources = physical_banks(rows)
    images = {k:banks[k] for k in CONTROLS}
    images.update({k:np.where(mask[:,None],banks['challenger'],banks['unit']) for k,mask in routes.items()})
    stats = scores_with_deletes(images,banks['reference'])
    for k,x in images.items():
        exact = gaussian_fid(x,banks['reference'])
        require(abs(exact-stats['scores'][k]) < 1e-7, 'Independent FID implementation disagrees')
    require(all(abs(stats['scores'][k]-sources[k]['image_fid2000']) < 1e-7 for k in CONTROLS), 'Wrong control FID')
    save_bank(OUT/'features.npz',ids=np.array([r['id'] for r in rows]),pooled_clip=text,**banks)
    result = dict(n=len(rows),intent=digest(OUT/'intent.json'),routes=digest(OUT/'routes.json'),
                  source=digest(donor.OUT/'confirmation.json'),sources=sources,feature_sha256=digest(OUT/'features.npz'),
                  high_gain_counts={k:int(mask.sum()) for k,mask in routes.items()},statistics=stats,
                  local_selected='local_adaptive' if fit['local']['winner']=='adaptive' else fit['local']['winner'],
                  dev_selected='dev_adaptive' if fit['dev_winner']=='adaptive' else fit['dev_winner'],
                  timing_candidate=timing_candidate(stats['scores'],fit['local']['winner'],fit['dev_winner']),
                  new_quality_images=0,latency=None)
    store_result(OUT/'outcome.json',result)
    render(read(OUT/'outcome.json'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','routes','evaluate'))
    args = cli.parse_args()
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        evaluate(args.stage)
