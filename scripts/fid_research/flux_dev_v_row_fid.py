"""Choose a physical FLUX.1-dev V-row correction by fresh, ordinary 50-step image FID."""
import argparse
from collections import Counter
import fcntl
from functools import lru_cache
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
from statistics import median
import time

import numpy as np
from safetensors.torch import load_file
import torch

from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator
from blackwell_quant.flux_fused import flux_group_specs
from blackwell_quant.research import flux_dev
from compare_flux_supervisors import read, read_feature, row_hash
from flux_terminal_panel import disjoint, require
from paired_fid_sensitivity import paired_sensitivity
from pixart_fid_kid_panel400 import orders
from pixart_last_step_paired2000 import objhash
from pixart_reround_fid import verify_values
from pixart_scope_baselines400 import timing_order, validate_timing
from promote_pixart import complete_references
from search_fid_features import ROOT, cache_features, digest, fid_terms
from search_flux_gains import exclusive, save, scoring_precision, source_metadata
from single_image_io import atomic_save_png

OUT = ROOT/'results/flux_dev/v_row_gain_fid_v1'
SOURCE = OUT.parent/'direct_fid_gains_v1'
ROLES = ('unit','plus','minus')
ALPHA = dict(unit=0,plus=1,minus=-1)
GROUP_SEED = 20261207


def immutable(path, value, verify=False, *, numeric=False):
    if path.is_file():
        if numeric:
            verify_values(read(path),value)
        else:
            require(read(path)==value,'Changed immutable receipt '+str(path))
    else:
        require(not verify,'Missing frozen receipt '+str(path))
        save(path,value,immutable=True)


def v_targets():
    return {name+'.proj_up' for name,parts,_ in flux_group_specs() if len(parts)==3}


def register(verify=False):
    study=read(SOURCE/'design.json')
    src=study['source']
    require((study['model'],study['train_base'],study['steps'],study['guidance'],study['text_length'],
             study['resolution'],study['batch_size'])==('dev','official',50,3.5,512,1024,1)
            and study['generator_tf32']==dict(cudnn=True,matmul=False) and src==source_metadata('dev',None)
            and digest(flux_dev.NATIVE_FILE)==src['official']['native_checkpoint_sha256']==flux_dev.NATIVE_SHA256,
            'Changed released FLUX.1-dev model or native trajectory')
    scorer=study['feature_policy']
    table=read(SOURCE/'official/group_map.json')
    require({n:int('.attn.' not in n) for n,_,_ in flux_group_specs()}==table and len(table)==304
            and len(v_targets())==76 and scorer['mode']=='clean' and scorer['tf32'] is False and scorer['batch_size']==8
            and scorer['device']=='cuda' and scorer['extractor_sha256']==digest(DEFAULT_ASSETS/'inception-2015-12-05.pt')
            and all(digest(ROOT/k)==h for k,h in study['source_sha256'].items())
            and all(digest(flux_dev.BASE/k)==h for k,h in study['base_component_hashes'].items())
            and all(version(k)==v for k,v in study['package_versions'].items()),'Changed groups, source code or clean scorer')
    cohorts, proofs={},{}
    for name,n in [('search',128),('confirm',256)]:
        origin=study[name]
        manifest=Path(origin['path'])
        rows=read(manifest)
        require(len(rows)==origin['count']==n and digest(manifest)==origin['sha256'] and row_hash(rows)==origin['selected_rows_sha256']
                and [digest(Path(r['reference_image'])) for r in rows]==origin['reference_image_sha256']
                and all(Path(r['filename']).name==r['filename'] for r in rows),'Different FLUX prompt, seed or reference order')
        embeddings=[]
        for r in rows:
            flux_dev.read_embeddings(r,src['official']['encoder_provenance']['sha256'])
            embeddings.append(digest(flux_dev.embedding_path(r)))
        cohorts[name]=rows
        proofs[name]=dict(n=n,manifest=str(manifest.relative_to(ROOT)),manifest_sha256=digest(manifest),
                          ordered_rows_sha256=row_hash(rows),reference_images_sha256=objhash(origin['reference_image_sha256']),
                          embeddings_sha256=objhash(embeddings),category_counts=dict(Counter(r['category'] for r in rows)))
    disjoint(cohorts['search'],cohorts['confirm'])
    archive=complete_references(cohorts['search']+cohorts['confirm'])
    historical=SOURCE/'official/search/a1.000000000_f1.000000000/fid.json'
    original=read(historical)
    require(original['gains']==[1.,1.] and original['control']=='official' and original['count']==128,
            'Different historical unit repeat comparator')
    spec=dict(model='FLUX.1-dev',steps=50,guidance=3.5,text_length=512,batch_size=1,resolution=1024,precision='nvfp4',rank=32,
              fused_groups=304,v_groups=76,alpha=ALPHA,arm_order=list(ROLES),source_design_sha256=digest(SOURCE/'design.json'),
              group_map_sha256=digest(SOURCE/'official/group_map.json'),checkpoint_sha256=flux_dev.NATIVE_SHA256,
              encoder_sha256=src['official']['encoder_provenance']['sha256'],generation_tf32=study['generator_tf32'],
              scorer=scorer,cohorts=proofs,reference_archive_sha256=archive,
              historical_unit=dict(path=str(historical.relative_to(ROOT)),sha256=digest(historical),fid=original['fid']),
              exposure='The original official 128 and 256 scores and cohorts are known. Both new physical V directions are unseen. Unit and candidate images for this study are newly generated for every quality arm.',
              optimization='Minimum measured FID to matched real JPEGs after 50 ordinary denoising calls. Fit all 3 arms on 128 common seeds. Ties prefer unit, then plus, then minus. Local weight-error prescription is plus; image FID chooses independently.',
              confirmation='When fit chooses nonunit, render unit and frozen winner fresh on the original separate 256 rows. Lower FID and median seconds <= 1.05 times unit are required to advance. Unit fit winner closes without confirmation images or timings.',
              quality_order='Per-category seeded shuffled cyclic Latin blocks, namespace flux-dev-v-row/<stage>.',
              timing=dict(warmup=3,timed=10,manifest='first 13 original search rows',rows_sha256=row_hash(cohorts['search'][:13]),
                          scope='Fresh co-scheduled synchronized complete image calls; cached text transfer, all 50 calls, VAE and PIL. Fixed state activation occurs before the clock.'),
              uncertainty=dict(groups=8,group_size=32,seed=GROUP_SEED,
                               method='PCG64 permutation of all 256 ordered validation rows into 8 equal groups. Delete the same 32 real, unit and selected rows per group. Sample-space FID, paired jackknife t(7); no category stratification or seed replication.'))
    path=OUT/'protocol.json'
    require(path.exists() or not any((OUT/name).exists() for name in ('implementation.json','fit128','confirm256','selection.json','completion.json')),
            'Register before fitting')
    immutable(path,spec,verify)
    return spec,cohorts


def raw_hash(tensor):
    require(tensor.dtype==torch.bfloat16 and tensor.ndim==2,'Expected a packed BF16 up tensor')
    cpu=tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(cpu)).hexdigest()


def bind(spec,verify=False):
    import flux_dev_v_row_calibration as calib
    receipt=calib.verify_exports()
    path=OUT/'calibration/completion.json'
    targets=v_targets()
    require(receipt==read(path) and receipt['status']=='measured' and receipt['checkpoint_sha256']==spec['checkpoint_sha256']
            and set(receipt['unit_tensor_sha256'])==targets and set(receipt['states'])=={'plus','minus'},
            'Physical calibration or checkpoint differs')
    sources={a:receipt['states'][a]['tensor_sha256'] for a in ('plus','minus')}
    for a,data in receipt['states'].items():
        require(data['alpha']==ALPHA[a] and data['file']=='alpha_'+a+'.safetensors' and set(sources[a])==targets
                and digest(path.parent/data['file'])==data['sha256'],'Wrong physical V-row state')
    physical={a:objhash(data) for a,data in dict(sources,unit=receipt['unit_tensor_sha256']).items()}
    require(len(set(physical.values()))==3,'Expected three distinct jointly deployed native weight states')
    here=Path(__file__).resolve()
    files=[here,Path(calib.__file__),*(here.with_name(x+'.py') for x in ('compare_flux_supervisors','pixart_fid_kid_panel400',
           'pixart_last_step_paired2000','pixart_scope_baselines400','pixart_reround_fid','flux_terminal_panel','promote_pixart')),
           ROOT/'scripts/paired_fid_sensitivity.py',ROOT/'scripts/benchmark_frozen_runs.py']
    prov=dict(protocol_sha256=digest(OUT/'protocol.json'),calibration_sha256=digest(path),physical=physical,
              exports={a:d['sha256'] for a,d in receipt['states'].items()},
              source_sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in files})
    dest=OUT/'implementation.json'
    require(dest.exists() or not any((OUT/n).exists() for n in ('fit128','confirm256','selection.json','completion.json')),
            'Bind calibration before rendering')
    immutable(dest,prov,verify)
    return receipt,physical


class PackedStates:
    """Materialize three static banks before timing. Only the 76 existing up parameters are touched."""
    def __init__(self, targets, receipt, directory):
        unit=receipt['unit_tensor_sha256']
        require(set(targets)==set(unit),'Runtime V projection map differs from the unit tensor receipt')
        self.targets=targets
        self.banks={'unit':{}}
        for k,target in targets.items():
            require(raw_hash(target)==unit[k], 'Native unit up tensor differs: '+k)
            self.banks['unit'][k]=target.detach().clone()
        for a in ('plus','minus'):
            desc=receipt['states'][a]
            path=directory/desc['file']
            require(digest(path)==desc['sha256'] and set(desc['tensor_sha256'])==set(targets),'Changed V-row export signature')
            matrix=load_file(str(path),device='cpu')
            require(set(matrix)==set(targets),'Missing or extra up tensor in physical export')
            self.banks[a]={}
            for k,target in targets.items():
                t=matrix[k]
                require(t.shape==target.shape and raw_hash(t)==desc['tensor_sha256'][k], 'Different physical V-row tensor: '+k)
                self.banks[a][k]=t.to(target.device)
        self.current='unit'

    @torch.no_grad()
    def activate(self,arm):
        require(arm in self.banks,'Unknown physical V-row state')
        if self.current!=arm:
            for k,target in self.targets.items():
                target.copy_(self.banks[arm][k])
            self.current=arm


class Deployment:
    def __init__(self,spec,receipt):
        from nunchaku.models.linear import SVDQW4A4Linear
        exclusive()
        require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name(),'Requires RTX 5090')
        torch.backends.cuda.matmul.allow_tf32=spec['generation_tf32']['matmul']
        torch.backends.cudnn.allow_tf32=spec['generation_tf32']['cudnn']
        self.pipe=flux_dev.load_pipeline('native')
        modules={k:v for k,v in self.pipe.transformer.named_modules() if isinstance(v,SVDQW4A4Linear)}
        require(set(modules)==set(read(SOURCE/'official/group_map.json')) and
                all(m.rank==32 and m.precision=='nvfp4' for m in modules.values()),'Unmatched native V2 deployment')
        targets={k:self.pipe.transformer.get_parameter(k) for k in v_targets()}
        self.packed=PackedStates(targets,receipt,OUT/'calibration')
        self.evaluator=ImageEvaluator(device='cuda',batch_size=8)

    def activate(self,arm):
        self.packed.activate(arm)

    def image(self,arm,row):
        require(self.packed.current==arm,'Active V-row state differs')
        return flux_dev.generate_one(self.pipe,row,resolution=1024,steps=50)


def operation(directory, identity, producer):
    """A crash can leave a started attempt. Only a complete, matching attempt is reusable."""
    paths=sorted(directory.glob('*.json'))
    for i in range(len(paths)):
        path=directory/(str(i)+'.json')
        entry=read(path)
        require(all(entry.get(k)==v for k,v in identity.items()) and entry['attempt']==i
                and entry['status'] in ('started','completed'),'Mismatched operation identity at '+str(path))
        if entry['status']=='completed':
            require(i==len(paths)-1 and np.isfinite(entry['wall_seconds']) and entry['wall_seconds']>=0,
                    'Invalid completed operation at '+str(path))
            return entry,digest(path)
    require(producer is not None,'Missing completed operation at '+str(directory))
    path=directory/(str(len(paths))+'.json')
    info=dict(**identity,attempt=len(paths))
    save(path,dict(**info,status='started'),immutable=True)
    start=time.perf_counter()
    value=producer()
    result=dict(**info,status='completed',wall_seconds=time.perf_counter()-start,**value)
    save(path,result)
    return result,digest(path)


def features(folder,rows,arms,run,policy,live):
    bank,hashes={},{}
    schedule=orders(rows,arms,'flux-dev-v-row/'+folder.name)
    receipts=[]
    sources={a:[] for a in ['reference',*arms]}
    for i,row in enumerate(rows,1):
        sources['reference'].append(Path(row['reference_image']))
        order=schedule[row['id']]
        for arm in order:
            path=folder/'images'/arm/(row['filename']+'.png')
            identity=dict(kind='quality',run=run,arm=arm,id=row['id'],seed=row['seed'],order=order)
            def render():
                live.activate(arm)
                image=live.image(arm,row)
                require(image.mode=='RGB' and image.size==(1024,1024),'Unexpected dev RGB format')
                path.parent.mkdir(parents=True,exist_ok=True)
                atomic_save_png(image,path)
                return dict(png_sha256=digest(path))
            event,h=operation(folder/'attempts/quality'/arm/row['filename'],identity,render if live else None)
            require(digest(path)==event['png_sha256'],'Changed generated FLUX image')
            receipts.append(h)
            sources[arm].append(path)
        if live and i%16==0:
            print(folder.name,i,'/',len(rows),flush=True)
    sum_receipts=objhash(receipts)
    for a,paths in sources.items():
        path=folder/'features'/(a+'.npz')
        meta=dict(run=run,arm=a,ordered_image_receipts_sha256=sum_receipts)
        def score_features():
            with scoring_precision():
                # An orphaned bank has no complete extraction event. Measure and check it on recovery.
                if path.is_file():
                    x=live.evaluator.fid_features(paths)
                    y,_=read_feature(path,rows,digest(path),dict(policy,**meta,image_hashes=[digest(p) for p in paths]))
                    require(x.shape==y.shape and np.allclose(x,y,rtol=1e-5,atol=5e-5),'Unsealed features changed on replay')
                else:
                    cache_features(path,live.evaluator,rows,paths,policy,meta)
            return dict(feature_sha256=digest(path))
        identity=dict(kind='score',run=run,arm=a)
        e,_=operation(folder/'attempts/score'/a,identity,score_features if live else None)
        h=e['feature_sha256']
        x,_=read_feature(path,rows,h,dict(policy,**meta,image_hashes=[digest(p) for p in paths]))
        require(x.shape==(len(rows),2048) and x.dtype==np.float32 and np.isfinite(x).all(),'Bad clean feature bank')
        bank[a],hashes[a]=x,h
    scores={a:fid_terms(bank[a],bank['reference']) for a in arms}
    return bank,dict(scores=scores,feature_sha256=hashes,ordered_receipts_sha256=sum_receipts,
                     order_sha256=objhash(schedule),ordered_rows_sha256=row_hash(rows))


def clock_session(folder,timed,arms,run,live):
    target=folder/'latency.json'
    order=timing_order(timed,arms)
    if not target.is_file():
        require(live is not None,'Missing sealed latency block')
        sessions=folder/'timing_sessions'
        session=len(list(sessions.glob('*')))
        base=sessions/str(session)
        require(not base.exists(),'Timing session path collision')
        save(base/'start.json',dict(run=run,session=session),immutable=True)
        samples={a:[] for a in arms}
        for i,row in enumerate(timed):
            kind='warmup' if i<3 else 'timed'
            for a in order[row['id']]:
                def timed_call():
                    exclusive()
                    live.activate(a)
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    image=live.image(a,row)
                    torch.cuda.synchronize()
                    elapsed=time.perf_counter()-start
                    del image
                    return dict(seconds=elapsed)
                d=dict(kind=kind,run=run,session=session,arm=a,id=row['id'],seed=row['seed'])
                event,_=operation(folder/'attempts'/kind/str(session)/a/row['filename'],d,timed_call)
                if i>=3:
                    samples[a].append(dict(id=row['id'],seed=row['seed'],seconds=event['seconds']))
        save(target,dict(run=run,warmup=3,timed=10,order=order,samples=samples,session=session,
             median_seconds={a:median(s['seconds'] for s in data) for a,data in samples.items()}),immutable=True)
    stored=read(target)
    validate_timing(stored,arms,timed,run,order)
    session=stored['session']
    require(read(folder/'timing_sessions'/str(session)/'start.json')==dict(run=run,session=session),'Wrong retained timing session')
    for i,row in enumerate(timed):
        kind='warmup' if i<3 else 'timed'
        for a in order[row['id']]:
            ident=dict(kind=kind,run=run,session=session,arm=a,id=row['id'],seed=row['seed'])
            e,_=operation(folder/'attempts'/kind/str(session)/a/row['filename'],ident,None)
            require(np.isfinite(e['seconds']) and e['seconds']>0 and
                    (i<3 or e['seconds']==stored['samples'][a][i-3]['seconds']),'Changed interleaved timing sample')
    return stored


def cost(folder,run,n,arms,timed):
    total,seconds=Counter(),Counter()
    unknown,hashes=[],[]
    for p in sorted((folder/'attempts').rglob('*.json')):
        e=read(p)
        k=e['kind']
        require(k in {'quality','score','warmup','timed'} and e['run']==run and e['status'] in ('started','completed')
                and p.relative_to(folder/'attempts').parts[0]==k,'Unrecognized attempt in dev FID execution')
        hashes.append(digest(p))
        if e['status']=='started':
            unknown.append(str(p.relative_to(folder)))
        else:
            require(np.isfinite(e['wall_seconds']) and e['wall_seconds']>=0,'Invalid event duration')
            total[k]+=1
            seconds[k]+=e['wall_seconds']
    require(total['quality']==n*len(arms) and total['score']==len(arms)+1
            and total['warmup']>=3*len(arms)*timed and total['timed']>=10*len(arms)*timed
            and (timed or total['warmup']+total['timed']==0),'Incomplete cost ledger')
    start,end=(read(folder/(k+'.json')) for k in ('wall_start','wall_end'))
    require(start['run']==end['run']==run and end['unix_seconds']>=start['unix_seconds'],'Invalid elapsed-time receipts')
    return dict(committed_quality_images=n*len(arms),committed_timing_calls=13*len(arms)*timed,
                completed_operations=dict(total),completed_wall_seconds_by_operation=dict(seconds),
                ordinary_denoiser_calls=50*(total['quality']+total['warmup']+total['timed']),
                unresolved_attempts=unknown,attempt_receipts_sha256=objhash(hashes),
                elapsed_seconds_including_io_and_restarts=end['unix_seconds']-start['unix_seconds'])


def choose(scores):
    require(set(scores)==set(ROLES) and all(np.isfinite(scores[a]['fid']) for a in ROLES),'Incomplete FID128 scores')
    return min(ROLES,key=lambda a:scores[a]['fid'])


def advances(arm,scores,seconds):
    require(arm in ('plus','minus') and set(scores)==set(seconds)=={'unit',arm}
            and all(np.isfinite(v['fid']) for v in scores.values()) and all(np.isfinite(v) and v>0 for v in seconds.values()),
            'Invalid two-arm confirmation')
    return bool(scores[arm]['fid']<scores['unit']['fid'] and seconds[arm]<=1.05*seconds['unit'])


def phase(stage,spec,cohorts,physical,deploy,replay,winner=None):
    search=stage=='fit128'
    rows=cohorts['search' if search else 'confirm']
    arms=list(ROLES) if search else ['unit',winner]
    folder=OUT/stage
    ex=folder/'execution.json'
    live=None if replay else deploy()
    runtime=(read(ex)['runtime'] if replay else
             dict(torch_num_threads=torch.get_num_threads(),blas_thread_environment={
                 k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')}))
    gpu=read(ex)['gpu'] if replay else torch.cuda.get_device_name()
    require('5090' in gpu,'Wrong hardware for dev native FID')
    ident=dict(model='FLUX.1-dev',ordinary=True,steps=50,stage=stage,arms=arms,physical={a:physical[a] for a in arms},
               protocol_sha256=digest(OUT/'protocol.json'),implementation_sha256=digest(OUT/'implementation.json'),
               checkpoint_sha256=spec['checkpoint_sha256'],generation_tf32=spec['generation_tf32'],gpu=gpu,capability=[12,0],
               cohort=spec['cohorts']['search' if search else 'confirm'],runtime=runtime,
               selection_sha256=None if search else digest(OUT/'selection.json'))
    immutable(ex,ident,replay)
    run=digest(ex)
    start=folder/'wall_start.json'
    if not start.is_file():
        immutable(start,dict(run=run,unix_seconds=time.time()),replay)
    require(read(start)['run']==run,'Invalid phase start')
    scorer=dict(spec['scorer'],blas_thread_environment=runtime['blas_thread_environment'])
    banks,measured=features(folder,rows,arms,run,scorer,live)
    result=dict(n=len(rows),run=run,arms=arms,physical=ident['physical'],implementation_sha256=ident['implementation_sha256'],
                protocol_sha256=ident['protocol_sha256'],**measured)
    if search:
        result.update(winner=choose(measured['scores']),local_weight_error_choice='plus',
                      unit_repeat_minus_historical=measured['scores']['unit']['fid']-spec['historical_unit']['fid'])
    else:
        clock=clock_session(folder,cohorts['search'][:13],arms,run,live)
        contrast=paired_sensitivity(banks[winner],banks['unit'],banks['reference'],8,GROUP_SEED)
        diff=measured['scores'][winner]['fid']-measured['scores']['unit']['fid']
        require(abs(contrast['full']['difference']-diff)<1e-7,'Mismatched paired FID')
        seconds=clock['median_seconds']
        result.update(selected=winner,selection_sha256=ident['selection_sha256'],selected_minus_unit=contrast,
                      median_seconds=seconds,latency_sha256=digest(folder/'latency.json'),advance=advances(winner,measured['scores'],seconds))
    end=folder/'wall_end.json'
    if not end.exists():
        immutable(end,dict(run=run,unix_seconds=time.time()),replay)
    result['cost']=cost(folder,run,len(rows),arms,not search)
    dest=OUT/('selection.json' if search else 'confirmation.json')
    immutable(dest,result,replay,numeric=True)
    return read(dest)


def execute(stage):
    strict=stage=='verify'
    spec,cohorts=register(strict)
    if stage=='prepare':
        return
    receipt,physical=bind(spec,strict)
    if stage=='bind':
        return
    @lru_cache(maxsize=1)
    def deploy():
        return Deployment(spec,receipt)
    selection=OUT/'selection.json'
    if stage=='confirm' or strict:
        require(selection.is_file(),'Freeze the actual FID128 selection before confirmation')
    fit=phase('fit128',spec,cohorts,physical,deploy,strict or selection.exists())
    if stage=='fit':
        return fit
    winner=fit['winner']
    done_path=OUT/'completion.json'
    require(not strict or done_path.is_file(),'Missing complete dev V-row study')
    common=dict(selected=winner,selection_sha256=digest(selection),fit_quality_images=fit['cost']['committed_quality_images'],
                protocol_sha256=digest(OUT/'protocol.json'),implementation_sha256=digest(OUT/'implementation.json'))
    if winner=='unit':
        require(not any((OUT/n).exists() for n in ('confirm256','confirmation.json')),'Ordinary confirmation work after unit choice')
        done=dict(**common,status='closed_unit',advance=False,n=0,new_quality_images=0,new_timing_calls=0)
    else:
        result=phase('confirm256',spec,cohorts,physical,deploy,strict or (OUT/'confirmation.json').is_file(),winner)
        done=dict(**common,status='measured',n=result['n'],advance=result['advance'],confirmation_sha256=digest(OUT/'confirmation.json'),
                  latency_sha256=result['latency_sha256'],new_quality_images=result['cost']['committed_quality_images'],
                  new_timing_calls=result['cost']['committed_timing_calls'])
    immutable(done_path,done,strict)
    print(done['status'],winner,done['n'],flush=True)
    return done


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','bind','fit','confirm','run','verify'))
    choice=parser.parse_args().stage
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.search.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(choice)
