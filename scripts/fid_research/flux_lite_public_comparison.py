"""Check the published schnell conversion against the original ordinary checkpoint on matched MJHQ256."""
import argparse
import csv
from importlib.metadata import version
from io import StringIO
import json
import os
from pathlib import Path
from statistics import median

import numpy as np
import torch
from PIL import Image

from atomic_metadata import atomic_write_text
from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import DEFAULT_ASSETS,ImageEvaluator
from blackwell_quant.runtime import encoder_cache_key
from compare_flux_supervisors import read,read_feature,row_hash
from flux_context_gain import save
from flux_lite_public_native import BASE_FILES, ENCODER, WEIGHTS
from flux_schnell_prompt_verify import bank as source_bank
from paired_fid_sensitivity import paired_sensitivity
from pixart_poll_winner import store_result
from search_fid_features import cache_features,digest,fid_terms
from search_flux_gains import scoring_precision
from verify_deployment_table import gaussian_fid,verify as verify_point

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/flux/nunchaku_lite_public_v1'
FIT = ROOT/'results/flux/prompt_gain_transfer_v1'
STUDY = ROOT/'results/flux/direct_fid_gains_v1'
PANEL = ROOT/'artifacts/data/search_confirm256.json'
CLOCK = ROOT/'artifacts/data/search.json'
REAL = STUDY/'confirm/real.npz'
OFFICIAL = STUDY/'official/confirm/a1.000000000_f1.000000000'
FEATURE = OUT/'lite/features.npz'
WORKER = Path(__file__).with_name('flux_lite_public_native.py')
SCORER = Path(__file__).resolve()
SCHEDULE = dict(timesteps=[1000.,750.,500.,250.],sigmas=[1.,.75,.5,.25,0.])


def require(flag,message):
    if not flag:
        raise ValueError(message)


def relative(path):
    return str(path.relative_to(ROOT))


def official(rows):
    source = read(FIT/'holdout_sources.json')
    prior = read(FIT/'outcome.json')
    require(read(FIT/'verification.json')['outcome']==digest(FIT/'outcome.json') and
            prior['sources']==digest(FIT/'holdout_sources.json') and
            prior['selection']==digest(FIT/'selection.json') and source['panel']==row_hash(rows)
            and read(OFFICIAL/'manifest.json')==rows,'Wrong native official data identity')
    ids,bank = source_bank('holdout',prior['sources'],len(rows))
    require(ids==[r['id'] for r in rows] and len(ids)==len(set(ids))==256,'Different official row order')
    receipt = read(OFFICIAL/'fid.json')
    policy = read(STUDY/'design.json')['feature_policy']
    cfg = read(OFFICIAL/'config.json')
    require(all(cfg[k]==v for k,v in dict(model='flux',execution_kind='native',execution_system='nunchaku_fused_flux_v2',
            denoising_steps=4,guidance=0.,generation_batch_size=1,resolution=1024,max_sequence_length=256,
            control='official',gains=[1.,1.],design_sha256=digest(STUDY/'design.json'),sample_count=256).items()),
            'Incompatible official generation')
    logs = [json.loads(line) for line in (OFFICIAL/'samples.jsonl').read_text().splitlines()]
    require(len(logs)==len(rows) and set((x['filename'],x['seed']) for x in logs)==set((r['filename'],r['seed']) for r in rows)
            and all(x['seconds']>0 and x['includes_capture_hooks'] is False for x in logs),'Unmatched official seed or timing receipt')
    signed = source['physical_feature_banks']
    for arm,path,layout in [('reference',REAL,dict(source='real MJHQ')),('official',OFFICIAL/'features.npz',
                            dict(config_sha256=digest(OFFICIAL/'config.json')))]:
        value,meta = read_feature(path,rows,signed[arm]['sha256'],dict(policy,**layout))
        require(np.array_equal(value,bank[arm]) and signed[arm]['path']==relative(path),'Different signed '+arm+' features')
        for r,proof,img in zip(rows,source['rows'],meta['image_hashes'],strict=True):
            file = Path(r['reference_image']) if arm=='reference' else OFFICIAL/'images'/(r['filename']+'.png')
            image = proof['images'][arm]
            require(proof['id']==r['id'] and proof['seed']==r['seed'] and image['image']==relative(file)
                    and image['image_sha256']==img==digest(file),'Different ordered PNG, JPEG or generation seed')
    fid = gaussian_fid(bank['official'],bank['reference'])
    require(abs(fid-prior['scores']['official'])<1e-7 and abs(fid-receipt['fid'])<1e-7,'Original image FID256 mismatch')
    return bank,signed


def bind_rows(rows,study):
    records = []
    encoder = study['source']['official']['encoder_provenance']
    folder = ROOT/'artifacts/embeddings/flux'
    require(read(folder/'provenance.json')==encoder,'Different official text encoder')
    for r in rows:
        path = folder/(encoder_cache_key(r)+'.pt')
        item = torch.load(path,map_location='cpu',weights_only=True)
        values = item['kwargs']
        require(item['prompt']==r['prompt'] and item['model']=='flux' and item['encoder_provenance_sha256']==encoder['sha256']
                and set(values)=={'prompt_embeds','pooled_prompt_embeds'} and all(x.dtype==torch.bfloat16 for x in values.values())
                and values['prompt_embeds'].shape==(1,256,4096) and values['pooled_prompt_embeds'].shape==(1,768),
                'Wrong cached text condition '+r['id'])
        records.append(dict(r,embedding_path=relative(path),embedding_sha256=digest(path)))
    return records


def registration():
    plan = read(OUT/'intent.json')
    require(plan['supersedes_sha256']==digest(OUT/'intent_initial.json') and
            all(digest(ROOT/k)==v for k,v in plan['source_sha256'].items()),'Changed comparison registration')
    return plan


def official_proof(bank,signed):
    return dict(fit_proof=digest(FIT/'verification.json'),
                holdout_sources=digest(FIT/'holdout_sources.json'),scoring_receipt=digest(OFFICIAL/'fid.json'),
                source_features={a:signed[a] for a in ('reference','official')},official_config=digest(OFFICIAL/'config.json'),
                sample_log=digest(OFFICIAL/'samples.jsonl'),prior_fid256=gaussian_fid(bank['official'],bank['reference']))


def design():
    plan = registration()
    quality,clock = read(PANEL),read(CLOCK)[:13]
    require(len(quality)==256 and len(clock)==13 and {r['id'] for r in quality}.isdisjoint(r['id'] for r in clock),
            'Wrong verification or timing manifests')
    bank,signed = official(quality)
    study = read(STUDY/'design.json')
    base=dict(intent_sha256=digest(OUT/'intent.json'),model_sha256=plan['weight_sha256'],
              official_checkpoint_sha256=study['source']['official']['native_checkpoint_sha256'],
              official_checkpoint_path=study['source']['checkpoint_path'],model_revision=plan['model_revision'],
              kernel_revision=plan['kernel_revision'],diffusers_revision=plan['diffusers_revision'],
              resolution=1024,guidance=0.,steps=4,batch_size=1,max_sequence_length=256,
              generator_tf32=study['generator_tf32'],encoder_provenance_sha256=study['source']['official']['encoder_provenance']['sha256'],
              feature_policy=study['feature_policy'],matched_source_manifest_sha256=digest(PANEL))
    for name,rows,manifest in [('quality',quality,PANEL),('clock',clock,CLOCK)]:
        bound=bind_rows(rows,study)
        save(OUT/(name+'_design.json'),dict(base,split=name,manifest=relative(manifest),manifest_sha256=digest(manifest),
                                           ordered_rows_sha256=row_hash(rows),rows=bound))
    save(OUT/'official_source.json',official_proof(bank,signed))
    return base


def verify_provenance():
    plan = registration()
    assets = read(OUT/'source_files.json')
    environment = read(OUT/'environment.json')
    abi = read(OUT/'lite_abi.json')
    kernel = read(OUT/'kernel_preflight.json')
    require(environment['source_manifest']==digest(OUT/'source_files.json')
            and environment['source_weights_sha256']==plan['weight_sha256']==WEIGHTS['lite']
            and all(assets[k]==plan[k] for k in ('model_revision','diffusers_revision','kernel_revision'))
            and abi['kernel_preflight_sha256']==digest(OUT/'kernel_preflight.json')
            and abi['kernel_revision']==kernel['revision']==plan['kernel_revision']
            and abi['local_kernel_build']==kernel['build']==plan['kernel_build']
            and abi['diffusers_revision']==plan['diffusers_revision']
            and all(assets['downloads']['kernel/build/'+kernel['build']+'/'+name]['sha256']==sha
                    for name,sha in kernel['files'].items())
            and all(environment['installed_diffusers_source']['src/diffusers/'+name]==sha
                    for name,sha in abi['diffusers_sources'].items()),'Changed native environment or release provenance')
    noises = {a:read(OUT/(a+'_noise.json')) for a in ('official','lite')}
    require(noises['official']['panels']==noises['lite']['panels'],'Different starting latents/positions between backends')
    for split,source,stage,n in [('quality',PANEL,'generate',256),('clock',CLOCK,'time',13)]:
        receipt = OUT/(split+'_design.json')
        config = read(receipt)
        expected = read(source)[:n]
        noise = noises['lite']['panels'][stage]
        require(len(expected)==len(config['rows'])==noise['rows']==n and
                config['ordered_rows_sha256']==row_hash(expected) and config['split']==split and
                config['manifest']==relative(source) and config['manifest_sha256']==digest(source) and
                config['intent_sha256']==digest(OUT/'intent.json') and noise['design_sha256']==digest(receipt),
                'Changed registered '+split+' manifest')
        for row,bound in zip(expected,config['rows'],strict=True):
            path = ROOT/'artifacts/embeddings/flux'/(encoder_cache_key(row)+'.pt')
            require(bound==dict(row,embedding_path=relative(path),embedding_sha256=digest(path)),
                    'Changed '+split+' embedding or manifest row')


def verify_runtime(receipt,backend,design_path):
    runtime = receipt['runtime']
    noise_file = OUT/(backend+'_noise.json')
    noise = read(noise_file)
    require(receipt['backend']==backend and receipt['design_sha256']==digest(design_path)
            and receipt['driver_sha256']==digest(WORKER) and receipt['schedule']==SCHEDULE,
            'Different physical worker, schedule or design')
    versions = (('2.11.0+cu128','0.44.0.dev0') if backend=='lite' else ('2.7.0+cu128','0.35.1'))
    require((runtime['torch'],runtime['diffusers'])==(noise['torch'],noise['diffusers'])==versions
            and runtime['cuda']=='12.8' and 'RTX 5090' in runtime['device'] and runtime['tf32']==dict(matmul=False,cudnn=True)
            and runtime['encoder_provenance_sha256']==ENCODER and runtime['base_sha256']==BASE_FILES
            and runtime['checkpoint_sha256']==WEIGHTS[backend] and runtime['noise_preflight_sha256']==digest(noise_file),
            'Different generator runtime, weights or initial noise')
    if backend=='lite':
        require(runtime['abi_sha256']==digest(OUT/'lite_abi.json') and runtime['nvfp4_modules']==418
                and runtime['awq_modules']==76,'Different public Lite ABI or module layout')
    else:
        require(runtime['nvfp4_modules']==304 and runtime['nunchaku']=='1.0.2+torch2.7',
                'Different official native runtime or module layout')


def verify_render(backend,design_path,root,rows):
    receipt = read(root/'render.json')
    verify_runtime(receipt,backend,design_path)
    stage = 'smoke' if root.name=='smoke' else 'generate'
    require(receipt['stage']==stage and len(receipt['rows'])==len(rows) and
            read(root/'schedule.json')==receipt['schedule'] and
            read(root/'execution.json')=={k:v for k,v in receipt.items() if k not in ('rows','schedule')},
            'Different ordinary renderer or prompt population')
    images=[]
    for r,x in zip(rows,receipt['rows'],strict=True):
        path = root/'images'/(r['filename']+'.png')
        require(x['id']==r['id'] and x['seed']==r['seed'] and x['filename']==r['filename']
                and x['path']==relative(path) and x['sha256']==digest(path),'Different rendered image/seed for '+r['id'])
        with Image.open(path) as img:
            require(img.format=='PNG' and img.size==(1024,1024) and img.mode=='RGB','Wrong native image dimensions or mode')
        images.append(path)
    require(set(images)==set((root/'images').glob('*.png')),'Unexpected generated PNGs')
    return images


def clocks(backend,rows):
    path = OUT/backend/'latency.json'
    clock = read(path)
    verify_runtime(clock,backend,OUT/'clock_design.json')
    require((clock['warmup'],clock['repeats'])==(3,10),'Different benchmark clock')
    for key,batch in [('warmup_samples',rows[:3]),('samples',rows[3:])]:
        rec=clock[key]
        require([(x['id'],x['seed']) for x in rec]==[(r['id'],r['seed']) for r in batch]
                and all(np.isfinite(x['seconds']) and x['seconds']>0 for x in rec),'Mismatched clock rows or samples')
    observed = median(x['seconds'] for x in clock['samples'])
    require(observed==clock['median_seconds'] and 0<clock['peak_torch_allocated_bytes']<=clock['peak_torch_reserved_bytes'],
            'Incorrect clock median or peak memory')
    return dict(path=relative(path),sha256=digest(path),seconds=observed,scope=clock['scope'],
                peak_torch_allocated_bytes=clock['peak_torch_allocated_bytes'],
                peak_torch_reserved_bytes=clock['peak_torch_reserved_bytes'])


def extract():
    rows=read(PANEL)
    verify_provenance()
    sources=verify_render('lite',OUT/'quality_design.json',OUT/'lite',rows)
    policy=read(STUDY/'design.json')['feature_policy']
    require({k:os.environ.get(k) for k in policy['blas_thread_environment']}==policy['blas_thread_environment']
            and all(version(p)==v for p,v in policy['packages'].items()) and
            digest(DEFAULT_ASSETS/'inception-2015-12-05.pt')==policy['extractor_sha256'],'Changed scorer environment')
    exclusive()
    require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name(),'Wrong CUDA device')
    with scoring_precision():
        cache_features(FEATURE,ImageEvaluator(device='cuda',batch_size=8),rows,sources,policy,
                       dict(config_sha256=digest(OUT/'lite/render.json')))
    save(OUT/'extraction.json',dict(features=digest(FEATURE),render=digest(OUT/'lite/render.json'),
         quality=digest(OUT/'quality_design.json'),implementation=digest(SCORER)))


def numerical(images,real):
    a,b=images['lite'],images['official']
    terms={arm:fid_terms(x,real) for arm,x in images.items()}
    for arm,x in images.items():
        require(abs(terms[arm]['fid']-gaussian_fid(x,real))<1e-7,'Independent FID implementations differ')
    stats=paired_sensitivity(a,b,real,groups=8,seed=20261206)
    require(abs(terms['lite']['fid']-terms['official']['fid']-stats['full']['difference'])<1e-7,'Wrong paired full difference')
    displacement=np.linalg.norm(a.astype(float)-b,axis=1)
    return dict(terms=terms,paired=stats,mean_inception_l2=float(displacement.mean()),
                median_inception_l2=float(np.median(displacement)),max_inception_l2=float(displacement.max()))


def publish():
    rows,clock_rows=read(PANEL),read(CLOCK)[:13]
    policy=read(STUDY/'design.json')['feature_policy']
    bank,signed=official(rows)
    verify_provenance()
    proof = official_proof(bank,signed)
    archived = read(OUT/'official_source.json')
    require(abs(archived['prior_fid256']-proof['prior_fid256'])<1e-7 and
            all(archived[k]==v for k,v in proof.items() if k!='prior_fid256'),'Changed signed official source')
    times={a:clocks(a,clock_rows) for a in ('official','lite')}
    images=verify_render('lite',OUT/'quality_design.json',OUT/'lite',rows)
    for a in times:
        verify_render(a,OUT/'quality_design.json',OUT/a/'smoke',rows[:4])
    require(times['lite']['scope']==times['official']['scope'],'Different deployment clock scopes')
    ex=read(OUT/'extraction.json')
    require(ex['implementation']==digest(SCORER) and ex['quality']==digest(OUT/'quality_design.json')
            and ex['render']==digest(OUT/'lite/render.json'),'Mismatched lite extraction')
    values,meta=read_feature(FEATURE,rows,ex['features'],dict(policy,config_sha256=ex['render']))
    require(meta['image_hashes']==[digest(p) for p in images],'Different extracted lite PNGs')
    original_png=[OFFICIAL/'images'/(r['filename']+'.png') for r in rows]
    stats=numerical({'lite':values,'official':bank['official']},bank['reference'])
    sources={a:signed[a] for a in ('reference','official')}
    sources['lite']=dict(path=relative(FEATURE),sha256=ex['features'])
    result=dict(n=len(rows),protocol=digest(OUT/'intent.json'),implementation=digest(SCORER),sources=sources,
                official_source=digest(OUT/'official_source.json'),quality=digest(OUT/'quality_design.json'),
                clock=digest(OUT/'clock_design.json'),extraction=digest(OUT/'extraction.json'),
                kernel_preflight=digest(OUT/'kernel_preflight.json'),abi=digest(OUT/'lite_abi.json'),
                environment=digest(OUT/'environment.json'),lite_render=digest(OUT/'lite/render.json'),
                smoke={a:digest(OUT/a/'smoke/render.json') for a in times},
                initial_noise={a:digest(OUT/(a+'_noise.json')) for a in times},
                image_fid={a:v['fid'] for a,v in stats['terms'].items()},statistics=stats,clocks=times,
                identical_png=sum(h==digest(p) for h,p in zip(meta['image_hashes'],original_png,strict=True)),
                median_latency_ratio=times['lite']['seconds']/times['official']['seconds'])
    store_result(OUT/'comparison.json',result)
    report=read(OUT/'comparison.json')
    table=[]
    for a in ('official','lite'):
        clock=ROOT/times[a]['path']
        sec=[s['seconds'] for s in read(clock)['samples']]
        row=dict(model='flux',protocol='schnell_public_lite256_cached_bf16',method=a,count=256,steps=4,resolution=1024,
             fid=report['image_fid'][a],seconds=median(sec),min_seconds=min(sec),max_seconds=max(sec),calls=10,
             manifest=relative(PANEL),manifest_sha256=digest(PANEL),generated=sources[a]['path'],generated_sha256=sources[a]['sha256'],
             reference=relative(REAL),reference_sha256=sources['reference']['sha256'],score_source=relative(OUT/'comparison.json'),
             score_sha256=digest(OUT/'comparison.json'),fid_key='image_fid/'+a,timing_source=relative(clock),
             timing_sha256=digest(clock),samples_key='samples')
        verify_point(row)
        table.append(row)
    buf=StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(table[0]),lineterminator='\n');writer.writeheader();writer.writerows(table)
    atomic_write_text(OUT/'deployment_sources.csv',buf.getvalue())
    delta=stats['paired']['full']['difference']
    lo,hi=stats['paired']['approximate_t95']
    text=['# FLUX.1-schnell 公开转换版与原始 Nunchaku 的 256 图实测','',
          '两种原生部署使用完全相同的 BF16 T5 与 CLIP 缓存、四步日程、原始种子和 256 张 MJHQ 参考图。原始发布版质量复用已核验的普通生成 PNG。转换版新生成全部图像，两套部署分别在各自兼容的运行时对相同提示重新计时。','',
          '| 配置 | FID256 | RTX 5090 中位秒/图 |','| --- | ---: | ---: |']
    for row,label in zip(table,('原始 Nunchaku NVFP4 r32','公开 Nunchaku Lite 转换版'),strict=True):
        text.append(f"| {label} | {row['fid']:.6f} | {row['seconds']:.6f} |")
    text+=['',f'转换版减原始发布版的配对 ΔFID256 为 {delta:+.6f}，八个配对删组的近似 95% 区间为 [{lo:+.6f}, {hi:+.6f}]。'
          f" 两套软件栈独立进程计时，转换版与原始版的中位耗时比为 {report['median_latency_ratio']:.5f}。",'',
          '新部署改变了投影打包、逻辑补秩与内核，还使用不同版本的 Torch 和 Diffusers。此比较衡量整个原生部署的差异。发布卡中的 NF4 T5 与作者计时不参与图点。','',
          '[逐项 FID 与配对区间](comparison.json) · [可复算来源](deployment_sources.csv) · [预登记](intent.json)']
    atomic_write_text(OUT/'README.md','\n'.join(text)+'\n')
    atomic_write_text(OUT/'verified.sha256',''.join(digest(OUT/k)+'  '+k+'\n' for k in
                      ['intent.json','environment.json','official_source.json','quality_design.json','clock_design.json',
                       'extraction.json','comparison.json','deployment_sources.csv','README.md']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','extract','evaluate'))
    stage=parser.parse_args().stage
    if stage=='prepare':
        design()
    elif stage=='extract':
        extract()
    else:
        publish()
