"""Recover the original PixArt 32-image screening banks by PNG SHA; extract only CPU Clean-FID features."""
from collections import defaultdict
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator
from search_fid_features import ROOT, digest
from search_gains import record

BASE=ROOT/'results/pixart'
ARCHIVE=BASE/'selection/screen32_metadata'
OUT=BASE/'archive_screen_fid_v1'
CACHE=ROOT/'artifacts/fid_features/search128'
SCREEN=BASE/'selection/screen32.json'
REPORT=ROOT/'results/reports/search128_fid.json'
REFPROOF=ROOT/'results/reports/sana_search128_i3_fid_sensitivity.json'
META=ARCHIVE/'bf16/manifest.json'


def rel(path):
    return str(path.relative_to(ROOT))


def read(path):
    return json.loads(path.read_text())


def require(ok,message):
    if not ok:
        raise ValueError(message)


def find_image(run,name,checksum,archives):
    p=run/'images'/(name+'.png')
    if p.is_file() and digest(p)==checksum:
        return p
    if name not in archives:
        archives[name]=list((ROOT/'artifacts/archive').rglob(name+'.png'))
    return next((q for q in archives[name] if digest(q)==checksum),None)


def inspect(method,rows,entry,archives,screen):
    meta=ARCHIVE/method
    cfg,metrics=read(meta/'config.json'),read(meta/'metrics.json')
    src=metrics['scoring_request']
    run=BASE/'search1024'/method
    samples=[json.loads(line) for line in (meta/'samples.jsonl').read_text().splitlines()]
    require(cfg['action']=='generate' and cfg['model']=='pixart' and cfg['offset']==0 and cfg['resolution']==1024 and
            cfg['denoising_steps']==20 and cfg['sample_count']==32 and cfg['execution_kind']==('bf16' if not entry else 'native')
            and cfg['manifest_sha256']==screen['search_manifest_sha256'] and Path(metrics['generated_dir'])==run/'images',
            'Wrong generation settings for '+method)
    require(src['rows']==read(meta/'manifest.json')==rows and digest(meta/'manifest.json')==digest(META) and
            [(v['filename'],v['seed']) for v in samples]==[(r['filename'],r['seed']) for r in rows] and
            all(not v['includes_capture_hooks'] for v in samples), 'Wrong sample ids or timing record: '+method)
    mhash=digest(meta/'metrics.json')
    chash=digest(meta/'config.json')
    own=[v for v in src['sources'] if v['run']==str(run)]
    require(bool(own) and all(v==own[0] for v in own) and own[0]['config_sha256']==chash and
            set(own[0]['images'])=={r['filename'] for r in rows}, 'Unbound original PNG table: '+method)
    ir=metrics['metrics']['image_reward']
    require(ir['status']=='ok' and ir['count']==32 and [(v['id'],v['filename']) for v in ir['per_sample']]==
            [(r['id'],r['filename']) for r in rows] and abs(ir['mean']-np.mean([v['value'] for v in ir['per_sample']]))<1e-7,
            'Unmatched ImageReward evidence: '+method)
    if entry:
        require(entry['metrics_sha256']==mhash and entry['mean_image_reward']==ir['mean'] and entry['sample_count']==32 and
                entry['config']==dict(cfg,generation_batch_size=cfg.get('batch_size',1)), 'Screen ranking source drift: '+method)
    images=own[0]['images']
    paths=[find_image(run,r['filename'],images[r['filename']],archives) for r in rows]
    identity=dict(config_sha256=chash,metrics_sha256=mhash,manifest_sha256=digest(META),samples_sha256=digest(meta/'samples.jsonl'),
                  state_fingerprint=cfg['state_fingerprint'], execution_kind=cfg['execution_kind'],config=rel(meta/'config.json'),
                  metrics=rel(meta/'metrics.json'), image_reward=ir['mean'], image_reward_per_row=[v['value'] for v in ir['per_sample']],
                  archived_ir_rank=entry['rank'] if entry else None,image_hashes=[images[r['filename']] for r in rows])
    return identity,paths


def policy(screen):
    result=read(REPORT)
    source=dict(device='cpu',batch_size=8,threads=4,manifest_sha256=screen['search_manifest_sha256'],
                extractor='Clean-FID clean InceptionV3W 2048D', weights_sha256=digest(DEFAULT_ASSETS/'inception-2015-12-05.pt'),
                evaluation_py_sha256=digest(ROOT/'src/blackwell_quant/evaluation.py'),
                packages={p:version(p) for p in ['torch','torchvision','numpy','scipy','Pillow','clean-fid']})
    require(result['complete'] and result['count']==128 and result['feature_policy']==source,
            'CPU archive and current Clean-FID extractor do not agree')
    return source,{r['method']:r for r in result['runs'] if r['model']=='pixart'}


def reuse(method,rows,hashes,policy,archived):
    if method=='reference':
        path=CACHE/'real.npz'
        expected=read(REFPROOF)['cache_sha256'][str(path)]
    elif method in archived:
        v=archived[method]
        path=CACHE/'pixart'/(method+'.npz')
        require(Path(v['feature_cache'])==path and Path(v['run'])==BASE/'search1024'/method,'Wrong archived feature path')
        expected=v['feature_cache_sha256']
    else:
        return None,None
    require(digest(path)==expected,'Damaged published 128-feature bank: '+str(path))
    with np.load(path,allow_pickle=False) as cache:
        features=cache['features']
        old=json.loads(str(cache['provenance']))
        require(set(cache.files)=={'ids','features','provenance'} and features.shape==(128,2048) and
                features.dtype==np.float32 and np.isfinite(features).all() and
                all(old.get(k)==v for k,v in policy.items()) and old['source']==('MJHQ' if method=='reference' else str(BASE/'search1024'/method)),
                'Invalid archived scorer, rows or precision')
        if (cache['ids'].tolist()[:32]!=[r['id'] for r in rows] or old['image_hashes'][:32]!=hashes):
            return None,None
        return features[:32].copy(),dict(path=rel(path),sha256=expected,attestation=rel(REFPROOF if method=='reference' else REPORT))


def export_bank(method,identity,rows,paths,evaluator,old_policy,archived):
    source,previous=reuse(method,rows,identity['image_hashes'],old_policy,archived)
    mode='authenticated_128_prefix' if previous else 'fresh_cpu_extraction'
    policy=dict(old_policy,manifest_sha256=digest(META))
    provenance=dict(policy,method=method,source=mode,source_manifest_sha256=old_policy['manifest_sha256'],
                    archived_config_sha256=identity.get('config_sha256'),archived_metrics_sha256=identity.get('metrics_sha256'),
                    image_hashes=identity['image_hashes'],prefix_bank=previous)
    path=OUT/'features'/(method+'.npz')
    encoded=json.dumps(provenance,sort_keys=True)
    ids=[r['id'] for r in rows]
    if path.exists():
        with np.load(path,allow_pickle=False) as saved:
            features=saved['features']
            require(set(saved.files)=={'ids','features','provenance'} and saved['ids'].tolist()==ids and
                    str(saved['provenance'])==encoded and features.shape==(32,2048) and
                    features.dtype==np.float32 and np.isfinite(features).all() and
                    (source is None or np.array_equal(source,features)), 'Different existing archive for '+method)
    else:
        if source is None:
            source=evaluator.fid_features(paths)
        require(source.shape==(32,2048) and source.dtype==np.float32 and np.isfinite(source).all(),'Invalid CPU features')
        path.parent.mkdir(exist_ok=True,parents=True)
        with NamedTemporaryFile(dir=path.parent,delete=False) as f:
            tmp=Path(f.name)
            try:
                np.savez(f,ids=np.asarray(ids),features=source,provenance=encoded)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        tmp.replace(path)
    return dict(**identity,status='available',feature=rel(path),feature_sha256=digest(path),source_mode=mode,
                prefix_bank=previous, image_paths=[rel(p) for p in paths])


def run():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'Run with CUDA_VISIBLE_DEVICES empty for CPU-only extraction')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    s=read(SCREEN)
    fullpath=ROOT/'artifacts/data/search.json'
    rows=read(META)
    require(s['stage']=='screen' and s['sample_count']==32 and s['search_total_count']==128 and len(rows)==32 and
            digest(fullpath)==s['search_manifest_sha256'] and read(fullpath)[:32]==rows and [r['id'] for r in rows]==s['evaluated_ids'] and
            len({r['id'] for r in rows})==32 and not s['held_out_test_used_for_selection'],'Wrong historical screen')
    entries={Path(r['run']).name:r for r in s['ranking']}
    require(len(entries)==42 and set(entries)|{'bf16'}=={p.name for p in ARCHIVE.iterdir() if p.is_dir()} and
            all(p['run']==str(BASE/'search1024'/k) for k,p in entries.items()),'Wrong historical candidate family')
    old_policy,archive=policy(s)
    evaluator=ImageEvaluator(device='cpu',batch_size=8)
    refpaths=[Path(r['reference_image']) for r in rows]
    ref=export_bank('reference',dict(image_hashes=[digest(p) for p in refpaths]),rows,refpaths,evaluator,old_policy,archive)
    arms,archive_lookup={},{}
    pngs=defaultdict(list)
    states=defaultdict(list)
    cohorts=defaultdict(list)
    for method in ['bf16',*sorted(entries)]:
        identity,paths=inspect(method,rows,entries.get(method),archive_lookup,s)
        if any(p is None for p in paths):
            arms[method]=dict(**identity,status='unavailable',missing=[r['id'] for r,p in zip(rows,paths,strict=True) if p is None])
        else:
            arms[method]=export_bank(method,identity,rows,paths,evaluator,old_policy,archive)
        for row,h in zip(rows,identity['image_hashes'],strict=True):
            pngs[h].append([method,row['id']])
        cohorts[tuple(identity['image_hashes'])].append(method)
        if method!='bf16':
            states[identity['state_fingerprint']].append(method)
        print(method,arms[method]['status'],arms[method].get('source_mode',''),flush=True)
    receipt=dict(n=32,n_candidates=42,n_controls=1,manifest=rel(META),manifest_sha256=digest(META),source_manifest_sha256=digest(fullpath),
                  screen=rel(SCREEN),screen_sha256=digest(SCREEN),driver_sha256=digest(Path(__file__)),
                  archive128_attestations={rel(p):digest(p) for p in [REPORT,REFPROOF]},scorer=dict(old_policy,manifest_sha256=digest(META)),
                  reference=ref,arms=arms,identical_image_groups={k:v for k,v in pngs.items() if len(v)>1},
                  identical_image_cohorts=[v for v in cohorts.values() if len(v)>1],
                  duplicate_archived_checkpoint_fingerprints=[v for v in states.values() if len(v)>1])
    record(OUT/'extraction.json',receipt,immutable=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.extraction.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
