"""Confirm the frozen schnell T5 gain rule with 2,000 freshly generated ordinary images."""
import argparse
from collections import Counter
import csv
import fcntl
import importlib.metadata
from io import StringIO
import json
import os
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import t
import torch

from atomic_metadata import atomic_write_text
from audit_next_round_data import lexical
from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator
import flux_context_gain as fit
import flux_schnell_prompt_transfer2000 as replay
from pixart_poll_winner import store_result
from sana_mjhq_channel_optimizer import save_bank
from search_fid_features import cache_features, digest, fid_terms
from search_flux_gains import scoring_precision
from verify_deployment_table import gaussian_fid, verify as verify_point

donor = replay.donor
ROOT = donor.ROOT
OUT = ROOT/'results/flux/context_gain_confirm2000_v1'
INTENT = OUT/'intent.json'
PANEL = replay.PANEL
NATIVE = OUT/'native_execution.json'
FEATURES = OUT/'ordinary/adaptive.npz'
STATIC = ('unit','challenger','official')
PAIRS = [('adaptive','challenger'),('adaptive','unit'),('adaptive','official'),('adaptive','offline'),
         ('offline','challenger'),('offline','unit'),('offline','official')]
read, require, rel = replay.read, replay.require, replay.rel


def prepare():
    plan = read(INTENT)
    for path, checksum in plan['source_sha256'].items():
        require(digest(ROOT/path) == checksum, 'Different preregistered file '+path)
    require(rel(PANEL) == plan['panel'], 'Different registered panel')
    rows = read(PANEL)
    require(len(rows) == len({r['filename'] for r in rows}) == 2000
            and sorted(Counter(r['category'] for r in rows).values()) == [200]*10, 'Wrong panel identity')
    fitted = read(fit.OUT/'selection.json')
    params = fitted['models']['schnell']
    require(params['fit']['winner'] == 'adaptive' and fitted['protocol_sha256'] == digest(fit.OUT/'protocol.json'),
            'The published adaptive T5 rule is required')
    deps = [INTENT, Path(__file__), Path(replay.__file__), Path(fit.__file__), Path(donor.__file__),
            Path(verify_point.__code__.co_filename), Path(cache_features.__code__.co_filename),
            Path(ImageEvaluator.fid_features.__code__.co_filename), Path(fit.policy.__file__)]
    implementation = OUT/'implementation.json'
    hashes = {rel(p):digest(p) for p in deps}
    if implementation.exists():
        require(read(implementation)['sources'] == hashes, 'Changed evaluation implementation')
    else:
        for folder in (donor.SHARED,donor.OUT,OUT/'ordinary'):
            require(not any(folder.rglob('*.png')) and not any(folder.rglob('*.npz')),
                    'Bind analysis before generating any confirmation images')
        disjoint = [fit.TRAIN, *fit.PANELS.values(), ROOT/'results/fid_protocol/final5000.json',
                    ROOT/'results/fid_protocol/real_fit2500/manifest.json']
        for key in (lambda r:r['id'],lambda r:lexical(r['prompt']),lambda r:digest(Path(r['reference_image']))):
            observed = {key(r) for r in rows}
            require(len(observed) == len(rows) and all(observed.isdisjoint(key(r) for r in read(p)) for p in disjoint),
                    'Repeated prompt, ID, or reference JPEG within or across splits')
        fit.save(implementation,dict(sources=hashes,disjoint_from=[rel(p) for p in disjoint],n=len(rows)))
    return rows, params


def route(rows, params):
    w,b,info = fit.read_weights('schnell',full=False)
    require(info == params['checkpoint'], 'Different native text projection')
    mean,projected,_,proof = fit.gather('schnell',rows,w,b,info)
    fold_error,cost = fit.check_fold(mean,projected,params['fit']['model'],params['folded'])
    ids = [r['id'] for r in rows]
    portable = OUT/'t5_mean.npz'
    save_bank(portable,ids=np.array(ids),mean=mean)
    result = dict(implementation=digest(OUT/'implementation.json'), selection=digest(fit.OUT/'selection.json'),
                  intent=digest(INTENT), panel=digest(PANEL), ids=ids, conditions=proof,
                  portable_mean_sha256=digest(portable), maximum_fold_error=fold_error,
                  adaptive=(cost < 0).tolist(), predicted_cost=cost.tolist())
    store_result(OUT/'routes.json', result)


def frozen_route(rows, params):
    data = read(OUT/'routes.json')
    require(data['implementation'] == digest(OUT/'implementation.json') and data['selection'] == digest(fit.OUT/'selection.json')
            and data['intent'] == digest(INTENT) and data['panel'] == digest(PANEL)
            and data['ids'] == [r['id'] for r in rows], 'Different frozen route manifest/model')
    path = OUT/'t5_mean.npz'
    require(data['portable_mean_sha256'] == digest(path), 'Changed cached T5 moments')
    with np.load(path,allow_pickle=False) as bank:
        mean = bank['mean']
        require(data['ids'] == bank['ids'].tolist() and fit.array_hash(mean) == data['conditions']['mean_sha256'],
                'T5 input order or features changed')
    cost = fit.policy.response(mean,params['folded'])
    mask = cost < 0
    require(np.array_equal(mask,data['adaptive']) and np.allclose(cost,data['predicted_cost'],atol=1e-8,rtol=0),
            'Frozen T5 policy does not reproduce routes')
    return data,mask


def ordinary(rows, routes):
    run = digest(NATIVE)
    generation = read(OUT/'native_generation.json')
    require(generation['n'] == len(rows) and generation['run'] == run, 'Wrong native generation')
    require(read(NATIVE) == dict(protocol=digest(OUT/'native_protocol.json'),clock=digest(OUT/'native_timing.json'),
                                 intent=digest(INTENT),routes=digest(OUT/'routes.json'),manifest=digest(PANEL),arm='adaptive'),
            'Native generation did not use the frozen model and routes')
    paths, hashes, receipts = [], [], []
    for i, row in enumerate(rows):
        marker = OUT/'ordinary/rows'/(row['filename']+'.json')
        receipt = read(marker)
        path = OUT/'ordinary/images/adaptive'/(row['filename']+'.png')
        require(receipt['run'] == run and all(receipt[k] == row[k] for k in ('id','seed','filename'))
                and receipt['challenger'] is routes['adaptive'][i]
                and abs(receipt['cost']-routes['predicted_cost'][i]) <= 1e-8
                and receipt['png_sha256'] == digest(path), 'Native route or PNG disagrees at '+row['id'])
        receipts.append(digest(marker))
        paths.append(path)
        hashes.append(receipt['png_sha256'])
    require(len(set(paths)) == len(rows) and generation['ordered_receipts_sha256'] == donor.row_hash(receipts)
            and generation['challenger_count'] == sum(routes['adaptive']), 'Native row receipt summary disagrees')
    return paths, hashes


def extract(rows,routes):
    paths,_ = ordinary(rows,routes)
    policy = read(donor.SHARED/'design.json')['feature_policy']
    require(digest(DEFAULT_ASSETS/'inception-2015-12-05.pt') == policy['extractor_sha256']
            and all(importlib.metadata.version(p) == v for p,v in policy['packages'].items())
            and {k:os.getenv(k) for k in policy['blas_thread_environment']} == policy['blas_thread_environment'],
            'Match the registered Inception weights, software, and BLAS environment')
    exclusive()
    require(torch.cuda.get_device_capability() == (12,0) and '5090' in torch.cuda.get_device_name(), 'Wrong GPU')
    torch.set_num_threads(4)
    with scoring_precision():
        cache_features(FEATURES,ImageEvaluator(device='cuda',batch_size=8),rows,paths,policy,
                       {'config_sha256':digest(NATIVE)})
    fit.save(OUT/'extraction.json',dict(run=digest(NATIVE),routes=digest(OUT/'routes.json'),
             generation=digest(OUT/'native_generation.json'),feature_sha256=digest(FEATURES)))


def comparisons(arms, reference):
    n = len(reference)
    require(set(arms) == {*STATIC,'adaptive','offline'} and n % 10 == 0
            and all(x.shape == reference.shape for x in arms.values()), 'Unequal panel dimensions')
    groups = np.random.default_rng(20261207).permutation(n).reshape(10,-1)
    full = {a:fid_terms(x,reference)['fid'] for a,x in arms.items()}
    deleted = []
    for omitted in groups:
        keep = np.ones(n,dtype=bool)
        keep[omitted] = False
        deleted.append({a:fid_terms(x[keep],reference[keep])['fid'] for a,x in arms.items()})
    pairs = {}
    for a,b in PAIRS:
        diff = full[a]-full[b]
        draws = [d[a]-d[b] for d in deleted]
        se = float(3*np.std(draws))
        half = float(se*t.ppf(.975,9))
        pairs[a+'_minus_'+b] = dict(delta=diff,delete_group_deltas=draws,se=se,approximate_t95=[diff-half,diff+half])
    return dict(scores=full,paired=pairs,deleted=deleted,group_seed=20261207,omitted_indices=groups.tolist())


def source_control_checks(rows,banks,sources):
    policy = read(donor.SHARED/'design.json')['feature_policy']
    real_hashes = [digest(Path(r['reference_image'])) for r in rows]
    image_hashes = {}
    for arm in STATIC:
        record = sources[arm]
        folder = (ROOT/record['path']).parent
        root = folder.parents[2]
        receipt = read(folder/'fid.json')
        cfg = read(folder/'config.json')
        logs = [json.loads(line) for line in (folder/'samples.jsonl').read_text().splitlines()]
        require(len(logs) == len(rows) and {(x['filename'],x['seed']) for x in logs} == {(r['filename'],r['seed']) for r in rows}
                and all(x['seconds'] > 0 and x['includes_capture_hooks'] is False for x in logs)
                and cfg['execution_kind'] == 'native' and cfg['guidance'] == 0 and cfg['max_sequence_length'] == 256
                and cfg['encoder_provenance'] == read(donor.SHARED/'design.json')['source']['official']['encoder_provenance'],
                'Different donor generation protocol for '+arm)
        own_path = root/donor.SPLIT/'real.npz'
        own,meta = donor.read_feature(own_path,rows,receipt['ref_features_sha256'],policy)
        require(meta['image_hashes'] == real_hashes and abs(gaussian_fid(banks[arm],own)-receipt['fid']) < 1e-7,
                'Wrong original reference or reported FID for '+arm)
        with np.load(folder/'features.npz',allow_pickle=False) as archive:
            image_hashes[arm] = json.loads(archive['provenance'].item())['image_hashes']
        record.update(own_reference=rel(own_path),own_reference_sha256=receipt['ref_features_sha256'],
                      own_fid=receipt['fid'],sample_log_sha256=digest(folder/'samples.jsonl'))
    return image_hashes


def timing():
    result = read(OUT/'native_timing.json')
    require(result['warmup'] == 3 and result['timed'] == 10, 'Unexpected same-session clock protocol')
    times = {}
    keys = None
    for arm in ('unit','challenger','adaptive'):
        sample = result['samples'][arm]
        seconds = [r['seconds'] for r in sample]
        rows = [(r['id'],r['seed']) for r in sample]
        require(len(set(rows)) == len(seconds) == 10 and (keys is None or keys == rows)
                and np.isfinite(seconds).all() and min(seconds) > 0 and result['median_seconds'][arm] == median(seconds),
                'Mismatched raw timing samples for '+arm)
        keys = rows
        times[arm] = median(seconds)
    return times


def promotion(scores,times):
    return dict(quality=all(scores['adaptive'] < scores[k] for k in STATIC),
                speed=times['adaptive']/times['unit'] <= 1.05)


def replay_agreement(generated,offline,hashes,source_hashes,mask):
    donor_hashes = np.where(mask,source_hashes['challenger'],source_hashes['unit'])
    same = np.equal(hashes,donor_hashes)
    distances = np.linalg.norm(generated.astype(np.float64)-offline,axis=1)
    def subset(filter_):
        n = int(filter_.sum())
        return dict(n=n,identical_png=int(same[filter_].sum()),identical_features=int((distances[filter_]==0).sum()),
                    mean_inception_l2=float(distances[filter_].mean()) if n else None,
                    max_inception_l2=float(distances[filter_].max()) if n else None)
    return {k:subset(v) for k,v in [('all',np.ones(len(mask),bool)),('challenger',mask),('unit',~mask)]}


def deployment_index(receipt):
    sources = receipt['sources']
    reference = sources['reference']
    index = []
    for arm in (*STATIC,'adaptive'):
        if arm == 'official':
            clock = donor.SHARED/'latency.json'
            key = 'measurements/official/baseline/samples'
            timing_record = read(clock)
            require(timing_record['design_sha256'] == digest(donor.SHARED/'design.json'), 'Different official clock')
            raw = timing_record['measurements']['official']['baseline']['samples']
        else:
            clock = OUT/'native_timing.json'
            key = 'samples/'+arm
            raw = read(clock)['samples'][arm]
        seconds = [s['seconds'] for s in raw]
        item = dict(model='flux',protocol='MJHQ2000_native_1024_4step_T5',method=arm,count=receipt['n'],
                    manifest=rel(PANEL),manifest_sha256=digest(PANEL),generated=sources[arm]['path'],
                    generated_sha256=sources[arm]['sha256'],reference=reference['path'],reference_sha256=reference['sha256'],
                    score_source=rel(OUT/'outcome.json'),score_sha256=digest(OUT/'outcome.json'),
                    fid_key='statistics/scores/'+arm,fid=receipt['statistics']['scores'][arm],
                    timing_source=rel(clock),timing_sha256=digest(clock),samples_key=key,calls=10,
                    seconds=median(seconds),min_seconds=min(seconds),max_seconds=max(seconds))
        verify_point(item)
        index.append(item)
    target = StringIO()
    writer = csv.DictWriter(target,fieldnames=list(index[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(index)
    atomic_write_text(OUT/'deployment_sources.csv',target.getvalue())
    return {x['method']:x['seconds'] for x in index}


def render(outcome,seconds):
    labels = dict(official='官方 Nunchaku NVFP4',unit='自定义 SVD32，单位增益',challenger='固定 FF 增益 1.0625',
                  adaptive='T5 在线选择增益',offline='按 T5 路由选择已生成的端点图')
    text = ['# FLUX.1-schnell 的 T5 条件增益','',
            '本轮在 2,000 条独立 MJHQ 提示上用原生 NVFP4 分别生成或复用四步、1024 像素的完整图像。每条提示的种子、缓存的文本条件和参考 JPEG 相同。训练集与此前查看过的 256 条提示均与本轮分开。','',
            '| 方法 | FID2000 | RTX 5090 中位秒/图 |','| --- | ---: | ---: |']
    for arm in ('official','unit','challenger','adaptive','offline'):
        speed = f'{seconds[arm]:.6f}' if arm in seconds else '—'
        text.append(f"| {labels[arm]} | {outcome['statistics']['scores'][arm]:.6f} | {speed} |")
    text += ['',f"在线模型在 {outcome['high_gain_count']}/2000 条提示上启用高增益，延迟包含文本规则求值与增益安装。三种自定义配置使用同场计时，官方配置采用其已验证的独立计时。最后一行按规则选择存档 PNG。",'',
             '| 比较（前者减后者） | ΔFID2000 | 配对近似 95% 区间 |','| --- | ---: | --- |']
    for a,b in PAIRS:
        item = outcome['statistics']['paired'][a+'_minus_'+b]
        lo,hi = item['approximate_t95']
        text.append(f"| {labels[a]} 减 {labels[b]} | {item['delta']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |")
    ratio = outcome['latency_ratios']
    eq = outcome['replay_agreement']['all']
    text += ['', f"在线模型与行级复用比较有 {eq['identical_png']}/2000 个 PNG 文件字节相同，两次生成的 Inception 特征 L2 距离平均为 {eq['mean_inception_l2']:.6f}。",
             f"动态 / 单位增益时间比为 {ratio['adaptive_over_unit']:.5f}，动态 / 固定高增益为 {ratio['adaptive_over_challenger']:.5f}。",
             '达到预先登记的独立 FID5000 条件。' if outcome['advance_final5000'] else '未达到预先登记的独立 FID5000 条件。','',
             '[预先登记](intent.json) · [实测分数与十个配对删组](outcome.json) · [可复算 FID 与延迟](deployment_sources.csv)']
    atomic_write_text(OUT/'README.md','\n'.join(text)+'\n')


def evaluate(rows,routes,mask):
    native_verified = OUT/'native_verified.json'
    require(read(native_verified) == dict(generation=digest(OUT/'native_generation.json'),n=len(rows),
                                          timing=digest(OUT/'native_timing.json'),protocol=digest(OUT/'native_protocol.json')),
            'Verify the current generation and timing receipts with the native driver before scoring')
    _,hashes = ordinary(rows,routes)
    extraction = read(OUT/'extraction.json')
    require(extraction['run'] == digest(NATIVE) and extraction['routes'] == digest(OUT/'routes.json')
            and extraction['generation'] == digest(OUT/'native_generation.json'), 'Different extraction run')
    policy = read(donor.SHARED/'design.json')['feature_policy']
    generated,meta = donor.read_feature(FEATURES,rows,extraction['feature_sha256'],dict(**policy,config_sha256=digest(NATIVE)))
    require(meta['image_hashes'] == hashes, 'Extracted features refer to different native PNGs')
    banks,sources = replay.physical_banks(rows)
    static_hashes = source_control_checks(rows,banks,sources)
    sources['adaptive'] = dict(path=rel(FEATURES),sha256=digest(FEATURES))
    reference = banks.pop('reference')
    offline = np.where(mask[:,None],banks['challenger'],banks['unit'])
    stats = comparisons({**banks,'adaptive':generated,'offline':offline},reference)
    for arm in STATIC:
        require(abs(sources[arm]['image_fid2000']-stats['scores'][arm]) < 1e-7,
                'Control FID disagrees against the shared JPEG bank for '+arm)
    require(abs(gaussian_fid(offline,reference)-stats['scores']['offline']) < 1e-7, 'Offline FID mismatch')
    times = timing()
    gates = promotion(stats['scores'],times)
    receipt = dict(n=len(rows),intent=digest(INTENT),implementation=digest(OUT/'implementation.json'),
                   routes=digest(OUT/'routes.json'),native_run=digest(NATIVE),native_verified=digest(native_verified),
                   native_generation=digest(OUT/'native_generation.json'),extraction=digest(OUT/'extraction.json'),
                   timing=digest(OUT/'native_timing.json'),static_confirmation=digest(donor.OUT/'confirmation.json'),
                   sources=sources,high_gain_count=int(mask.sum()),new_native_images=len(rows),statistics=stats,
                   replay_agreement=replay_agreement(generated,offline,hashes,static_hashes,mask),gates=gates,
                   median_seconds=times,latency_ratios={'adaptive_over_'+a:times['adaptive']/times[a] for a in ('unit','challenger')},
                   advance_final5000=all(gates.values()))
    store_result(OUT/'outcome.json',receipt)
    receipt = read(OUT/'outcome.json')
    seconds = deployment_index(receipt)
    render(receipt,seconds)
    files = ['intent.json','implementation.json','routes.json','t5_mean.npz','native_verified.json','native_execution.json',
             'native_generation.json','native_timing.json','extraction.json','outcome.json','deployment_sources.csv','README.md']
    marker = ''.join(digest(OUT/k)+'  '+k+'\n' for k in files)
    atomic_write_text(OUT/'verified.sha256',marker)


def main(stage):
    rows,params = prepare()
    if stage == 'routes':
        route(rows,params)
    elif stage in ('extract','evaluate'):
        routes,mask = frozen_route(rows,params)
        if stage == 'extract':
            extract(rows,routes)
        else:
            evaluate(rows,routes,mask)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','routes','extract','evaluate'))
    args = parser.parse_args()
    with (OUT/'.quality.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main(args.stage)
