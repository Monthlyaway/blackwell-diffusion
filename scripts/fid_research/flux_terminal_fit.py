"""Select FLUX.1-schnell final-call attention/FF gains using only measured 128-image matched FID."""
import argparse
from collections import Counter
import fcntl
import hashlib
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

import flux_terminal_native as native
import flux_terminal_panel as panel
import search_flux_gains as prior
from blackwell_quant.runtime import encoder_cache_key
from compare_flux_supervisors import label, read, read_feature, row_hash
from pixart_last_step_paired2000 import objhash
from pixart_terminal_gradient import save_tensors
from search_fid_features import cache_features, digest, fid_terms
from single_image_io import atomic_save_png

OUT=panel.OUT/'fit'
BASE=prior.BASE
save=prior.save
require=panel.require


def prepare():
    protocol,rows,_=panel.register()
    design=read(panel.PARENT/'design.json')
    group_path=panel.PARENT/'custom/group_map.json'
    groups=read(group_path)
    require(Counter(groups.values())=={0:152,1:152} and len(rows)==128 and row_hash(rows)==protocol['ordered_rows_sha256']['search']
            and set(map(str,design['generator_tf32']))=={'cudnn','matmul'} and protocol['feature_policy']==design['feature_policy']
            and protocol['generation_tf32']==design['generator_tf32'],'Different registered FID search')
    cfg=panel.PARENT/'custom/search'/label(BASE)/'fid.json'
    ref=panel.PARENT/'search/real.npz'
    h=read(cfg)['ref_features_sha256']
    image_hashes=[digest(Path(r['reference_image'])) for r in rows]
    real,_=read_feature(ref,rows,h,dict(design['feature_policy'],source='real MJHQ',image_hashes=image_hashes))
    require(real.shape==(128,2048) and real.dtype==np.float32 and np.isfinite(real).all()
            and image_hashes==design['search']['reference_image_sha256'],'Incompatible reference features')
    paths=[Path(__file__),Path(native.__file__),Path(panel.__file__),Path(prior.__file__),Path(__file__).with_name('compare_flux_supervisors.py'),
           Path(__file__).with_name('pixart_terminal_gradient.py'),panel.ROOT/'scripts/search_fid_features.py',panel.ROOT/'scripts/single_image_io.py']
    impl=dict(protocol_sha256=digest(panel.OUT/'protocol.json'),parent_design_sha256=digest(panel.PARENT/'design.json'),
              group_map_sha256=digest(group_path),manifest_sha256=digest(panel.SEARCH),ordered_rows_sha256=row_hash(rows),
              reference_sha256=h,reference_image_hashes=objhash(image_hashes),reference_donor_receipt_sha256=digest(cfg),
              source_sha256={str(p.resolve().relative_to(panel.ROOT)):digest(p) for p in paths},generation_tf32=design['generator_tf32'],
              feature_policy=design['feature_policy'],search='Original optimize() two coordinate rounds, incumbent first then A-/A+/F-/F+ at 1/16 and 1/32. '
              'The center uses only the ordinary capture PIL. Subsequent physical candidates use real last-call transformer, scheduler and VAE replays. '
              'Each original is checked against recorded-noise replay; each independent unit suffix repeat is a numerical noise observation.',
              accounting='Wall times use synchronized GPU boundaries for capture, recorded/noisy suffix, non-unit suffix and clean feature extraction. '
              'Completed attempts count even if a restart discards the uncommitted row. Interrupted attempts retain unknown partial work explicitly.')
    path=OUT/'implementation.json'
    require(path.exists() or not any((OUT/k).exists() for k in ('execution.json','captures','candidates','selection.json')),'Bind search before generation')
    save(path,impl,immutable=True)
    return rows,design,real,impl


def png(path,image):
    require(image.mode=='RGB' and image.size==(1024,1024),'Expected a 1024 RGB image')
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic_save_png(image,path)


def rgb(path):
    with Image.open(path) as image:
        require(image.mode=='RGB' and image.size==(1024,1024),'Invalid archived PNG')
        return np.asarray(image)


def timed(folder,kind,run,fn,synchronize):
    folder.mkdir(parents=True,exist_ok=True)
    i=len(list(folder.glob(kind+'-*.json')))
    path=folder/(kind+'-'+str(i)+'.json')
    require(not path.exists(),'Attempt index collision')
    ident=dict(run=run,kind=kind,attempt=i)
    save(path,dict(**ident,status='started'),immutable=True)
    synchronize()
    start=time.perf_counter()
    result=fn()
    synchronize()
    save(path,dict(**ident,status='completed',seconds=time.perf_counter()-start))
    return result


def capture_rows(rows,engine,run,base_hash,sync):
    receipts={}
    for i,r in enumerate(rows,1):
        root=OUT/'captures'/r['filename']
        receipt=root/'row.json'
        cap,org,rep=(root/f for f in ('capture.pt','ordinary.png','unit_suffix.png'))
        ident=dict(run=run,id=r['id'],seed=r['seed'],row_sha256=objhash(r),physical=base_hash)
        if not receipt.exists():
            require(engine is not None,'Missing captured row')
            cn,img=timed(root/'attempts','capture',run,lambda:engine.capture(r),sync)
            expected=timed(root/'attempts','recorded',run,lambda:engine.replay(r,cn,BASE,recorded=True),sync)
            require(expected.mode==img.mode=='RGB' and expected.size==img.size==(1024,1024)
                    and np.array_equal(np.asarray(img),np.asarray(expected)),'Recorded final-noise suffix failed to reproduce original RGB')
            repeat=timed(root/'attempts','unit',run,lambda:engine.replay(r,cn,BASE),sync)
            png(org,img); png(rep,repeat)
            a,b=np.asarray(img),np.asarray(repeat)
            delta=np.abs(a.astype(np.int16)-b.astype(np.int16))
            save_tensors(cap,cn)
            save(receipt,dict(**ident,capture_sha256=digest(cap),ordinary_png=digest(org),unit_png=digest(rep),
                               original_rgb_sha256=hashlib.sha256(a.tobytes()).hexdigest(),recorded_rgb_sha256=hashlib.sha256(np.asarray(expected).tobytes()).hexdigest(),
                               repeat_exact_rgb=bool(np.array_equal(a,b)),repeat_rgb_mae=float(delta.mean()),repeat_max_abs=int(delta.max())),immutable=True)
        saved=read(receipt)
        require(all(saved[k]==v for k,v in ident.items()) and saved['capture_sha256']==digest(cap)
                and saved['ordinary_png']==digest(org) and saved['unit_png']==digest(rep),'Original capture or repeat changed')
        a,b=rgb(org),rgb(rep)
        delta=np.abs(a.astype(np.int16)-b.astype(np.int16))
        require(saved['original_rgb_sha256']==saved['recorded_rgb_sha256']==hashlib.sha256(a.tobytes()).hexdigest()
                and saved['repeat_exact_rgb']==np.array_equal(a,b) and saved['repeat_rgb_mae']==float(delta.mean())
                and saved['repeat_max_abs']==int(delta.max()),'Captured image repeat no longer reproduces')
        receipts[r['id']]=digest(receipt)
        if i%32==0:
            print(f'FLUX capture {i}/{len(rows)}',flush=True)
    return receipts


def feature_bank(root,images,rows,policy,meta,run,evaluator,sync):
    file=root/'features.npz'
    source=dict(policy,**meta,image_hashes=[digest(f) for f in images])
    score_attempts=[read(p) for p in (root/'attempts').glob('score-*.json')]
    if not file.exists() or not any(e['status']=='completed' and e['run']==run for e in score_attempts):
        require(evaluator is not None,'Missing completed clean feature matrix or scoring event')
        def score():
            with prior.scoring_precision():
                if file.exists():
                    # A process may exit between the atomic NPZ write and the accounting receipt.
                    archived,_=read_feature(file,rows,digest(file),source)
                    x=evaluator.fid_features(images)
                    require(x.shape==archived.shape and np.allclose(x,archived,rtol=1e-5,atol=5e-5),'Orphaned score record changed on recovery')
                else:
                    cache_features(file,evaluator,rows,images,policy,meta)
        timed(root/'attempts','score',run,score,sync)
    h=digest(file)
    matrix,_=read_feature(file,rows,h,source)
    require(matrix.shape==(len(rows),2048) and matrix.dtype==np.float32 and np.isfinite(matrix).all(),'Bad clean feature matrix')
    return matrix,h


def candidate_images(rows,point,engine,run,physical,captures,sync):
    key=label(point); root=OUT/'candidates'/key
    images=[]; receipts=[]
    if point==BASE:
        return [OUT/'captures'/r['filename']/'ordinary.png' for r in rows],list(captures.values())
    for row in rows:
        caproot=OUT/'captures'/row['filename']; cap=caproot/'capture.pt'
        src=read(caproot/'row.json')
        dest=root/'images'/(row['filename']+'.png'); receipt=root/'rows'/(row['filename']+'.json')
        identity=dict(run=run,id=row['id'],seed=row['seed'],point=list(point),physical=physical,capture_receipt=captures[row['id']])
        if not receipt.exists():
            require(engine is not None and src['capture_sha256']==digest(cap),'Missing physical replay or changed captured tensor')
            tensors=torch.load(cap,map_location='cpu',weights_only=True,mmap=True)
            im=timed(root/'attempts'/row['filename'],'probe',run,lambda:engine.replay(row,tensors,point),sync)
            png(dest,im)
            save(receipt,dict(**identity,png=digest(dest)),immutable=True)
        require(read(receipt)==dict(**identity,png=digest(dest)),'Candidate row/PNG/physical lineage changed')
        images.append(dest); receipts.append(digest(receipt))
    return images,receipts


def close(old,new):
    if isinstance(new,dict):
        require(isinstance(old,dict) and set(old)==set(new),'Changed result fields')
        for k in new:
            close(old[k],new[k])
    elif isinstance(new,list):
        require(isinstance(old,list) and len(old)==len(new),'Changed list length')
        for a,b in zip(old,new,strict=True):
            close(a,b)
    elif isinstance(new,float):
        require(bool(np.isclose(old,new,rtol=1e-10,atol=1e-7)),'Measured FID or repeat statistic changed')
    else:
        require(old==new,'Changed identity')


def publish(path,data,verify):
    if path.exists():
        close(read(path),data)
    else:
        require(not verify,'Missing required archive '+str(path))
        save(path,data,immutable=True)


def accounting(run):
    counts=Counter(); seconds=Counter(); unknown=[]
    for path in sorted(OUT.rglob('*.json')):
        if 'attempts' not in path.relative_to(OUT).parts:
            continue
        e=read(path); kind=e['kind']
        require(e['run']==run and kind in {'capture','recorded','unit','probe','score'} and e['status'] in {'started','completed'},'Unknown runtime event')
        if e['status']=='started':
            unknown.append(str(path.relative_to(OUT)))
        else:
            require(np.isfinite(e['seconds']) and e['seconds']>=0,'Invalid wall time')
            counts[kind]+=1; seconds[kind]+=e['seconds']
    return dict(completed_operations=dict(counts),completed_wall_seconds_by_operation=dict(seconds),unresolved_attempts=unknown,
                fresh_whole_trajectories=counts['capture'],ordinary_denoiser_calls=4*counts['capture'],
                additional_denoiser_calls=counts['unit']+counts['probe'],
                vae_decodes=sum(counts[k] for k in ('capture','recorded','unit','probe')),
                search_objective_images=counts['capture']+counts['probe'],audit_images=counts['recorded']+counts['unit'],
                scoring_wall_seconds=seconds['score'],generation_wall_seconds=sum(seconds[k] for k in ('capture','recorded','unit','probe')))


def optimize_fit(rows,real,impl,engine,evaluator,run,verify=False,sync=lambda:None):
    # The envelope measures elapsed fit-phase wall time, including file IO and any restart gaps.
    start=OUT/'wall_start.json'; end=OUT/'wall_end.json'
    if not start.exists():
        require(not verify,'Missing fit-phase start time')
        save(start,dict(run=run,unix_seconds=time.time()),immutable=True)
    require(read(start)['run']==run,'Fit-phase start belongs to another execution')
    pts={}; fids={}; physical={}; feature_hashes={}
    def identity(point):
        f=OUT/'candidates'/label(point)/'identity.json'
        origin=read(f)['physical'] if engine is None else None
        if engine is not None:
            engine.prepare([point]); origin=engine.fingerprint(point)
        require(isinstance(origin,str) and len(origin)==64 and all(c in '0123456789abcdef' for c in origin),'Invalid packed-weight fingerprint')
        publish(f,dict(point=list(point),physical=origin,run=run),verify)
        return origin
    center_sha=identity(BASE)
    caps=capture_rows(rows,engine,run,center_sha,sync)
    csha=objhash(list(caps.values()))
    matrices={}
    def measure(point):
        key=label(point); sha=identity(point); root=OUT/'candidates'/key
        require(sha not in physical.values(),'Distinct 1/16 and 1/32 coordinates unexpectedly resolve to the same native bytes')
        imgs,h=candidate_images(rows,point,engine,run,sha,caps,sync)
        meta=dict(run=run,point=list(point),physical=sha,capture_receipts_sha256=csha,ordered_image_receipts=objhash(h))
        matrix,h=feature_bank(root,imgs,rows,impl['feature_policy'],meta,run,evaluator,sync)
        score=dict(gains=list(point),**fid_terms(matrix,real),features_sha256=h,physical=sha)
        publish(root/'score.json',score,verify)
        if point==BASE:
            matrices['ordinary']=matrix
        pts[key]=list(point); physical[key]=sha; fids[key]=score['fid']; feature_hashes[key]=h
        return score
    def frozen(i,log):
        publish(OUT/'rounds'/(str(i)+'.json'),log,verify)
    selected,trace=prior.optimize(measure,2,.0625,frozen)
    repeat_files=[OUT/'captures'/r['filename']/'unit_suffix.png' for r in rows]
    rep,rep_sha=feature_bank(OUT/'unit_repeat',repeat_files,rows,impl['feature_policy'],
                              dict(run=run,source='unit suffix repeat',physical=center_sha,capture_receipts_sha256=csha),run,evaluator,sync)
    feat_delta=rep.astype(np.float64)-matrices['ordinary'].astype(np.float64)
    nrm=np.linalg.norm(feat_delta,axis=1)
    center=fids[label(BASE)]; repeat_score=fid_terms(rep,real)['fid']
    rows_saved=[read(OUT/'captures'/r['filename']/'row.json') for r in rows]
    noise=dict(unit_repeat_fid=repeat_score,ordinary_center_fid=center,repeat_minus_center=repeat_score-center,
               paired_feature_mse=float(np.square(feat_delta).mean()),paired_feature_l2_mean=float(nrm.mean()),
               paired_feature_l2_median=float(np.median(nrm)),paired_feature_l2_by_row=nrm.tolist(),
               paired_feature_array_fid=fid_terms(rep,matrices['ordinary'])['fid'],bit_exact_rgb_rows=sum(r['repeat_exact_rgb'] for r in rows_saved),
               recorded_rgb_exact_rows=len(rows),repeat_feature_sha256=rep_sha)
    budget=accounting(run); counts=budget['completed_operations']
    require(counts.get('capture',0)>=len(rows) and counts.get('unit',0)>=len(rows) and counts.get('recorded',0)>=len(rows)
            and counts.get('probe',0)>=(len(pts)-1)*len(rows) and counts.get('score',0)>=len(pts)+1,'Generation/scoring event ledger is incomplete')
    if not end.exists():
        require(not verify,'Missing fit-phase end time')
        save(end,dict(run=run,unix_seconds=time.time()),immutable=True)
    require(read(end)['run']==run,'Fit-phase end belongs to another execution')
    budget['fit_elapsed_seconds_including_io_and_restart_gaps']=read(end)['unix_seconds']-read(start)['unix_seconds']
    budget['committed_objective_images']=len(rows)*len(pts)
    budget['committed_repeat_images']=len(rows)
    result=dict(n=len(rows),selected=selected,fid=fids,physical=physical,points=pts,features_sha256=feature_hashes,realized_search_scores=trace,
                source_trace=[read(OUT/'rounds'/(str(i)+'.json')) for i in range(2)],source_trace_sha256=[digest(OUT/'rounds'/(str(i)+'.json')) for i in range(2)],
                run=run,protocol_sha256=impl['protocol_sha256'],implementation_sha256=digest(OUT/'implementation.json'),manifest_sha256=impl['manifest_sha256'],
                ordered_rows_sha256=impl['ordered_rows_sha256'],reference_sha256=impl['reference_sha256'],capture_receipts_sha256=csha,
                matched_selected_minus_unit=fids[label(selected)]-center,repeat=noise,cost=budget)
    publish(OUT/'selection.json',result,verify)
    return result


def execute(stage):
    rows,design,real,impl=prepare()
    if stage=='prepare':
        return
    replay=stage=='verify' or (OUT/'selection.json').exists()
    if replay:
        require((OUT/'selection.json').is_file() and (OUT/'execution.json').is_file(),'Missing completed selection')
        gpu=read(OUT/'execution.json')['gpu']
        engine=evaluator=None
    else:
        require(torch.cuda.get_device_capability()==(12,0),'Requires SM120')
        prior.exclusive()
        gpu=torch.cuda.get_device_name()
        torch.backends.cuda.matmul.allow_tf32=design['generator_tf32']['matmul']
        torch.backends.cudnn.allow_tf32=design['generator_tf32']['cudnn']
        prior.encode_manifest('flux',rows)
        campaign=prior.Campaign(SimpleNamespace(model='schnell',output=panel.OUT),design,design['source'],'custom')
        engine=native.TerminalFlux(campaign); evaluator=campaign.evaluator
    require('5090' in gpu and digest(panel.OUT/'custom/group_map.json')==impl['group_map_sha256'],'Device or installed family layout changed')
    cache=panel.ROOT/'artifacts/embeddings/flux'
    ex=dict(gpu=gpu,capability=[12,0],model='schnell',scope='terminal last of four',control='custom',generation_tf32=design['generator_tf32'],
            protocol_sha256=impl['protocol_sha256'],implementation_sha256=digest(OUT/'implementation.json'),
            original_group_map_sha256=impl['group_map_sha256'],rows_sha256=impl['ordered_rows_sha256'],
            embeddings_sha256=objhash([digest(cache/(encoder_cache_key(r)+'.pt')) for r in rows]))
    publish(OUT/'execution.json',ex,replay)
    return optimize_fit(rows,real,impl,engine,evaluator,digest(OUT/'execution.json'),replay,torch.cuda.synchronize if not replay else lambda:None)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','run','verify'))
    stage=parser.parse_args().stage
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    panel.OUT.mkdir(parents=True,exist_ok=True)
    with (panel.OUT/'.terminal-fit.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(stage)
