"""Gate ordinary T5-conditioned FLUX-schnell on independent FID2000, then measure MJHQ5000."""
import argparse
from collections import Counter
import csv
import fcntl
from io import StringIO
from pathlib import Path
from statistics import median

import numpy as np

from atomic_metadata import atomic_write_text
from audit_next_round_data import lexical
from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator
from blackwell_quant.runtime import encode_manifest
import flux_schnell_context_confirm2000 as prior
import flux_schnell_context_final_native as native
import flux_terminal_final5000 as terminal
from pixart_poll_winner import store_result
from promote_pixart import complete_references
from search_fid_features import cache_features,digest
from search_flux_gains import scoring_precision
from verify_deployment_table import verify as verify_point

fit,common,unified = prior.fit,terminal.common,terminal.unified
read,require,rel = prior.read,prior.require,prior.rel
ROOT,OUT = prior.ROOT,native.OUT
HIGH = [1.,1.0625]
ARMS = ('unit','challenger','official','adaptive')
SEALED2000 = ['intent.json','implementation.json','routes.json','t5_mean.npz','native_verified.json','native_execution.json',
              'native_generation.json','native_timing.json','extraction.json','outcome.json','deployment_sources.csv','README.md']


def register():
    plan = read(OUT/'protocol.json')
    require(all(digest(ROOT/k)==sha for k,sha in plan['sha256'].items()),'An input to the final preregistration changed')
    rows = common.final_rows()
    timed = read(unified.TIMED['flux'])[:13]
    design = read(fit.design_path('schnell'))
    require(prior.PANEL != common.MANIFEST and len(timed)==13 and
            {r['id'] for r in timed}.isdisjoint(r['id'] for r in rows),'Invalid final or timing panel')
    labels = terminal.groups(rows)
    for g in range(10):
        require(sorted(Counter(r['category'] for r,i in zip(rows,labels,strict=True) if i==g).values()) == [50]*10,
                'Unbalanced paired strata')
    native.native.describe()
    common_spec = read(common.OUT/'protocol.json')
    old = read(terminal.OUT/'protocol.json')
    require(common_spec['steps']==design['steps']==4 and common_spec['resolution']==design['resolution']==1024 and
            common_spec['feature_policy']==design['feature_policy'] and old['static']!=HIGH and
            common_spec['panel_sha256']==digest(common.MANIFEST),'Different native model, terminal donor or final panel')
    p = OUT/'implementation.json'
    deps = [Path(__file__),Path(native.__file__),Path(native.native.__file__),Path(prior.__file__),Path(terminal.__file__),
            Path(common.__file__),Path(unified.__file__),Path(terminal.gaussian_scores.__code__.co_filename),
            Path(terminal.groups.__code__.co_filename),Path(verify_point.__code__.co_filename),
            Path(encode_manifest.__code__.co_filename),Path(prior.fit.__file__),Path(cache_features.__code__.co_filename)]
    spec = dict(protocol=digest(OUT/'protocol.json'),source_sha256={rel(f):digest(f) for f in deps},n=len(rows),
                panel_sha256=digest(common.MANIFEST),timed_ids=[r['id'] for r in timed],groups_sha256=terminal.objhash(labels.tolist()),
                checkpoint=design['source']['official']['native_checkpoint_sha256'],custom_state=design['source']['custom']['state_fingerprint'],
                scorer=design['feature_policy'],final_manifest_sha256=digest(common.MANIFEST),steps=4,resolution=1024,static=HIGH)
    if not p.exists():
        require(not (prior.OUT/'outcome.json').exists() and not (OUT/'decision.json').exists(),
                'Bind final implementation before FID2000')
        splits = [fit.TRAIN,*fit.PANELS.values(),prior.PANEL,ROOT/'results/fid_protocol/real_fit2500/manifest.json']
        for key in (lambda r:r['id'],lambda r:lexical(r['prompt']),lambda r:digest(Path(r['reference_image']))):
            unique = {key(r) for r in rows}
            require(len(unique)==len(rows) and all(unique.isdisjoint(key(r) for r in read(s)) for s in splits),
                    'Final cohort overlaps fit or validation data')
    fit.save(p,spec)
    return rows,timed,spec


def qualified(receipt,scores,times):
    require(receipt['n']==receipt['new_native_images']==2000 and set(scores)==set(ARMS) and
            set(times)==set(ARMS) and np.isfinite(list(scores.values())).all() and
            all(np.isfinite(s) and s>0 for s in times.values()),'Incomplete measured ordinary FID2000 and clock')
    gates = prior.promotion(scores,times)
    require(gates==receipt['gates'] and all(gates.values()) is receipt['advance_final5000'],
            'Independent reproduction of the FID2000 promotion differs')
    return gates


def checked_2000():
    root = prior.OUT
    require((root/'verified.sha256').read_text()==''.join(digest(root/k)+'  '+k+'\n' for k in SEALED2000),
            'Parent independent FID2000 seal differs')
    result = read(root/'outcome.json')
    keys = {'intent':'intent.json','implementation':'implementation.json','routes':'routes.json','native_run':'native_execution.json',
            'native_verified':'native_verified.json','native_generation':'native_generation.json','extraction':'extraction.json',
            'timing':'native_timing.json'}
    require(all(result[key]==digest(root/name) for key,name in keys.items()),'Unbound FID2000 report')
    with (root/'deployment_sources.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    require(sorted(row['method'] for row in rows)==sorted(ARMS),'Unexpected parent deployment table')
    scores,times = {},{}
    for row in rows:
        a = row['method']
        require(row['generated']==result['sources'][a]['path'] and row['reference']==result['sources']['reference']['path']
                and row['manifest']==rel(prior.PANEL) and row['count']=='2000' and row['score_source']==rel(root/'outcome.json')
                and row['fid_key']=='statistics/scores/'+a and (a=='official' or row['timing_source']==rel(root/'native_timing.json')),
                'Changed source, scoring cohort or ordinary latency for '+a)
        scores[a],times[a] = verify_point(row)
    gates = qualified(result,scores,times)
    return dict(implementation=digest(OUT/'implementation.json'),parent_seal=digest(root/'verified.sha256'),
                outcome=digest(root/'outcome.json'),sources=digest(root/'deployment_sources.csv'),fid2000=scores,
                median_seconds=times,gates=gates,advance_final5000=all(gates.values()))


def final_seal(files):
    atomic_write_text(OUT/'verified.sha256',''.join(digest(OUT/k)+'  '+k+'\n' for k in files))


def close_gate(decision):
    require(decision['advance_final5000'] is False and not any((OUT/p).exists() for p in
            ('execution.json','ordinary','routes.json','extraction.json','latency.json','deployment_sources.csv')),
            'Closed gate has final work or an existing deployment')
    fit.save(OUT/'completion.json',dict(status='closed',n=0,new_quality_images=0,new_timing_calls=0,
                                      decision=digest(OUT/'decision.json')))
    scores = decision['fid2000']
    ratio = decision['median_seconds']['adaptive']/decision['median_seconds']['unit']
    text = (f"# FLUX.1-schnell T5 条件增益的 5,000 图终评\n\n"
            f"独立 2,000 图实测 FID 为在线 T5 {scores['adaptive']:.6f}、单位增益 {scores['unit']:.6f}、固定高增益 "
            f"{scores['challenger']:.6f}、官方 NVFP4 {scores['official']:.6f}。动态 / 单位增益延迟比为 {ratio:.5f}。"
            "本轮未达到已登记的晋级条件，终评新增生成与计时调用均为零。\n\n[原始晋级证据](decision.json)\n")
    atomic_write_text(OUT/'README.md',text)
    final_seal(['protocol.json','implementation.json','decision.json','completion.json','README.md'])


def decision(recheck=False):
    path = OUT/'decision.json'
    if recheck or not path.exists():
        store_result(path,checked_2000())
    result = read(path)
    require(result['parent_seal']==digest(prior.OUT/'verified.sha256') and
            result['implementation']==digest(OUT/'implementation.json') and result['outcome']==digest(prior.OUT/'outcome.json')
            and result['sources']==digest(prior.OUT/'deployment_sources.csv'),'Different parent gate or implementation')
    if not result['advance_final5000']:
        close_gate(result)
    return result


def donor_banks(rows,timed,spec):
    # This routine validates the donor's native checkpoint, custom state, all-step effective gains,
    # generated PNGs, clean Inception features, ordered JPEG and receipt for each inherited arm.
    banks,route = terminal.donor_data(rows,timed,spec)
    require(route['reused']['unit']=='custom_unit' and route['reused']['official']=='official', 'Missing common controls')
    if 'static' in banks:
        require(route['arms']['static']['gains']==HIGH and route['reused']['static']=='selected','Wrong constant-high endpoint')
        banks['challenger'] = banks.pop('static')
        route['arms']['challenger'] = route['arms'].pop('static')
    fresh = ['adaptive'] + ([] if 'challenger' in banks else ['challenger'])
    return banks,dict(donor=route['donor'],reference=route['reference'],arms=route['arms'],fresh=fresh)


def execute_inputs(rows,timed,spec,route,*,verify):
    params = read(fit.OUT/'selection.json')['models']['schnell']
    policy = read(common.SEARCH/'design.json')
    require(complete_references(rows)==read(ROOT/'artifacts/data/image_assets.json')['files'][0]['sha256'],
            'Different registered reference JPEG archive')
    if not verify:
        encode_manifest('flux',rows+timed)
    routepath = OUT/'routes.json'
    # Validate both live native T5 input hashes and independent float64 signed routing.
    store_result(routepath,native.conditions(rows,timed,params))
    cache_sha = unified.embedding_hash('flux',rows+timed)
    fit.save(OUT/'source_route.json',route)
    ex = dict(protocol=digest(OUT/'protocol.json'),implementation=digest(OUT/'implementation.json'),
              decision=digest(OUT/'decision.json'),source_route=digest(OUT/'source_route.json'),routes=digest(routepath),
              manifest=digest(common.MANIFEST),embeddings_sha256=cache_sha,model_source=policy['source'],
              model_files=policy['base_component_hashes'],generation_tf32=policy['generator_tf32'],feature_policy=spec['scorer'],
              quality_arms=route['fresh'],timing_arms=native.native.ARMS,selection=digest(fit.OUT/'selection.json'))
    fit.save(OUT/'execution.json',ex)
    return params,digest(OUT/'execution.json')


def quality(rows,timed,spec,*,verify):
    banks,route = donor_banks(rows,timed,spec)
    params,run = execute_inputs(rows,timed,spec,route,verify=verify)
    paths,generation = native.generate(rows,timed,params,route['fresh'],run,verify=verify)
    policy = spec['scorer']
    require(digest(DEFAULT_ASSETS/'inception-2015-12-05.pt')==policy['extractor_sha256'],'Wrong Clean-FID weights')
    if not verify:
        # Native model lifetime ends when its generator returns.
        import os
        require(all(os.environ.get(k)==v for k,v in policy['blas_thread_environment'].items()),'Different scorer BLAS environment')
        evaluator = ImageEvaluator(device='cuda',batch_size=8)
    sources = {a:record['feature'] for a,record in route['arms'].items()}
    sources['reference'] = dict(path=route['reference']['path'],sha256=route['reference']['sha256'])
    for arm,images in paths.items():
        path = OUT/'features'/(arm+'.npz')
        meta = dict(config_sha256=run,source=arm,receipt_sha256=generation['ordered_row_receipts_sha256'])
        if not verify:
            with scoring_precision():
                cache_features(path,evaluator,rows,images,policy,meta)
        sources[arm] = unified.proof(path)
        banks[arm],_ = prior.donor.read_feature(path,rows,sources[arm]['sha256'],
                         {**policy,**meta,'image_hashes':[digest(p) for p in images]})
    sample = dict(run=run,n=len(rows),high_gain_count=generation['high_gain_count'],sources=sources,
                  source_route=digest(OUT/'source_route.json'),generation=digest(OUT/'generation.json'))
    fit.save(OUT/'extraction.json',sample)
    return banks,route,sample


def estimates(banks,real,labels):
    # Terminal code already computes exactly these full Gaussian terms and ten paired deletes.
    result = terminal.estimates({'terminal':banks['adaptive'],'static':banks['challenger'],
                                 'unit':banks['unit'],'official':banks['official']},real,labels)
    rename = dict(terminal='adaptive',static='challenger',unit='unit',official='official')
    def names(scores):
        return {rename[k]:v for k,v in scores.items()}
    pairs = {}
    for p in result['contrasts'].values():
        a,b = rename[p['candidate']],rename[p['control']]
        pairs[a+'_minus_'+b] = {**p,'candidate':a,'control':b}
    return dict(scores=names(result['scores']),deleted_scores=[names(r) for r in result['deleted_scores']],paired=pairs)


def index(outcome):
    data = []
    sources = outcome['sources']
    for a in ARMS:
        if a=='official':
            release = read(terminal.DONOR/'completion.json')['roles']['official']
            clock = ROOT/release['timing_source']
            key = 'raw/'+release['timing_arm']+'/samples'
            require(release['timing_sha256']==digest(clock),'Different official deployment clock')
            raw = read(clock)['raw'][release['timing_arm']]['samples']
        else:
            clock = OUT/'latency.json'
            key = 'samples/'+a
            raw = read(clock)['samples'][a]
        sec = [r['seconds'] for r in raw]
        row = dict(model='flux',protocol='flux_schnell_context5000',method=a,count=5000,steps=4,resolution=1024,
                   fid=outcome['statistics']['scores'][a]['fid'],seconds=median(sec),min_seconds=min(sec),max_seconds=max(sec),
                   calls=10,manifest=rel(common.MANIFEST),manifest_sha256=digest(common.MANIFEST),
                   generated=sources[a]['path'],generated_sha256=sources[a]['sha256'],
                   reference=sources['reference']['path'],reference_sha256=sources['reference']['sha256'],
                   score_source=rel(OUT/'confirmation.json'),score_sha256=digest(OUT/'confirmation.json'),
                   fid_key='statistics/scores/'+a+'/fid',timing_source=rel(clock),timing_sha256=digest(clock),samples_key=key)
        verify_point(row)
        data.append(row)
    csvtext = StringIO()
    writer = csv.DictWriter(csvtext,fieldnames=list(data[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
    atomic_write_text(OUT/'deployment_sources.csv',csvtext.getvalue())
    return data


def report(data,receipt):
    title = dict(unit='自定义 SVD32 单位增益',challenger='固定前馈增益 1.0625',official='官方 Nunchaku NVFP4',
                 adaptive='T5 特征选择前馈增益')
    text = ['# FLUX.1-schnell 原生 NVFP4 的 T5 条件增益终评','',
            '四种配置使用同一批 5,000 条 MJHQ 提示、种子和参考图，分辨率为 1024 像素，去噪为四步。在线规则逐提示从实际 T5 文本条件选择增益。','',
            '| 配置 | FID5000 | RTX 5090 中位秒/图 |','| --- | ---: | ---: |']
    for r in data:
        text.append(f"| {title[r['method']]} | {r['fid']:.6f} | {r['seconds']:.6f} |")
    text += ['',f"在线模型在 {receipt['high_gain_count']}/5000 条提示上选择高增益。动态与两种自定义静态配置使用同场计时，官方发布版来自原始独立计时。", '',
             '| 在线 T5 减比较配置 | ΔFID5000 | 分层配对 95% 近似区间 |','| --- | ---: | --- |']
    for c in receipt['statistics']['paired'].values():
        lo,hi = c['approximate_t95']
        text.append(f"| {title[c['control']]} | {c['delta']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |")
    text += ['','[来源与原始计时](deployment_sources.csv) · [配对删组](confirmation.json) · [终评登记](protocol.json)']
    atomic_write_text(OUT/'README.md','\n'.join(text)+'\n')


def main(stage):
    rows,timed,spec = register()
    if stage=='register':
        return
    result = decision(recheck=stage in ('gate','verify'))
    if not result['advance_final5000'] or stage=='gate':
        return
    verify = stage in ('evaluate','verify')
    if verify:
        require((OUT/'extraction.json').is_file(),'Complete ordinary generation and extraction before scoring')
    banks,route,sample = quality(rows,timed,spec,verify=verify)
    if not verify:
        return
    real = banks.pop('reference')
    require(set(banks)==set(ARMS),'Missing physical deployment')
    stats = estimates(banks,real,terminal.groups(rows))
    for a,source in route['arms'].items():
        require(abs(stats['scores'][a]['fid']-source['fid'])<1e-7,'Different archived final FID for '+a)
    result = dict(n=len(rows),manifest=spec['panel_sha256'],groups=spec['groups_sha256'],decision=digest(OUT/'decision.json'),
                  run=sample['run'],extraction=digest(OUT/'extraction.json'),high_gain_count=sample['high_gain_count'],
                  new_native_images=len(rows)*len(route['fresh']),new_timed_calls=30,new_warmup_calls=9,
                  sources=sample['sources'],statistics=stats,latency=digest(OUT/'latency.json'))
    store_result(OUT/'confirmation.json',result)
    recorded = read(OUT/'confirmation.json')
    data = index(recorded)
    report(data,recorded)
    fit.save(OUT/'completion.json',dict(status='measured',n=len(rows),new_quality_images=result['new_native_images'],
             new_timing_calls=39,decision=result['decision'],confirmation=digest(OUT/'confirmation.json'),
             deployment_sources=digest(OUT/'deployment_sources.csv')))
    final_seal(['protocol.json','implementation.json','decision.json','source_route.json','execution.json','routes.json',
                'generation.json','latency.json','extraction.json','confirmation.json','completion.json','deployment_sources.csv','README.md'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','gate','run','evaluate','verify'))
    args = parser.parse_args()
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main(args.stage)
