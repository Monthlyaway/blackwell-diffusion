"""Evaluate a frozen FLUX.1-dev V-row candidate on the common final cohort after its FID256 gate."""
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import t
import torch

import flux_dev_unified_final5000 as donor
import flux_dev_v_row_fid as parent
from pixart_kv_final5000 import gaussian_scores
from pixart_last_step_paired2000 import groups
from search_fid_features import ROOT, digest
from search_flux_gains import save

OUT = parent.OUT.parent/'v_row_gain_final5000_v1'
MANIFEST = donor.old.MANIFEST
ARMS = ['unit','selected']
read, require, immutable = parent.read, parent.require, parent.immutable


def register(verify=False):
    rows=donor.old.final_rows()
    p=read(parent.OUT/'protocol.json')
    study=read(parent.SOURCE/'design.json')
    common=read(donor.COMMON)
    require(digest(donor.COMMON)==donor.PLAN and common['files']['final_manifest']==donor.source(MANIFEST)
            and p['model']=='FLUX.1-dev' and (p['steps'],p['guidance'],p['text_length'],p['batch_size'],p['resolution'])==(50,3.5,512,1,1024)
            and p['precision']=='nvfp4' and p['fused_groups']==304 and p['v_groups']==76
            and p['checkpoint_sha256']==study['source']['official']['native_checkpoint_sha256']==parent.flux_dev.NATIVE_SHA256
            and p['scorer']==study['feature_policy'] and p['source_design_sha256']==digest(parent.SOURCE/'design.json'),
            'Different FLUX.1-dev source, panel, or scoring protocol')
    for phase in ['search','confirm']:
        file=ROOT/p['cohorts'][phase]['manifest']
        data=read(file)
        require(digest(file)==p['cohorts'][phase]['manifest_sha256'] and parent.row_hash(data)==p['cohorts'][phase]['ordered_rows_sha256'],
                'Changed dev development rows')
        parent.disjoint(rows,data)
    timed=read(ROOT/p['cohorts']['search']['manifest'])[:13]
    labels=groups(rows)
    require(len(rows)==5000 and len(timed)==13 and parent.row_hash(timed)==p['timing']['rows_sha256']
            and all(Counter(r['category'] for r,g in zip(rows,labels,strict=True) if g==i)==
                    Counter({k:50 for k in {r['category'] for r in rows}}) for i in range(10)),
            'Invalid common delete groups or timing cohort')
    spec=dict(model=p['model'],n=5000,steps=50,resolution=1024,batch_size=1,guidance=3.5,text_length=512,
              precision='nvfp4',checkpoint_sha256=p['checkpoint_sha256'],generation_tf32=p['generation_tf32'],scorer=p['scorer'],
              encoder_sha256=p['encoder_sha256'],parent_protocol_sha256=digest(parent.OUT/'protocol.json'),
              common_control_protocol_sha256=donor.PLAN,manifest=donor.source(MANIFEST),ordered_rows_sha256=parent.row_hash(rows),
              ordered_ids_sha256=parent.row_hash([r['id'] for r in rows]),group_sha256=parent.objhash(labels.tolist()),
              timing_rows_sha256=parent.row_hash(timed),roles=ARMS,weighted_selection=False,
              gate='Fit winner among unit/plus/minus on FID128; promote a nonunit only for strictly lower 50-step FID256 and median <= 1.05 times official.',
              routing='Advance only with completed authenticated common official deployment. Inherit all 5000 unit PNGs/features and reference features. Generate exactly 5000 new images with the selected state.',
              timing='New matched interleaved 3 warmups and 10 measured calls per arm on the original 13 search prompts. Static installation before each timed region.',
              contrast='Selected minus official empirical FID; 10 equal matched delete groups, 50 rows per category per group, jackknife t(9).')
    file=OUT/'protocol.json'
    require(file.exists() or not any((OUT/k).exists() for k in ('implementation.json','selection.json','ordinary','execution.json','completion.json')),
            'Register before any terminal results')
    immutable(file,spec,verify)
    return spec,rows,timed


def bind(spec,verify):
    file=parent.OUT/'implementation.json'
    if not file.is_file():
        raise FileNotFoundError('Awaiting parent implementation '+str(file))
    p=read(parent.OUT/'protocol.json')
    receipt,physical=parent.bind(p,True)
    files=[Path(__file__),Path(parent.__file__),Path(donor.__file__),Path(donor.old.__file__),Path(donor.pooled.__file__),
           Path(__file__).with_name('pixart_kv_final5000.py'),Path(__file__).with_name('pixart_last_step_paired2000.py')]
    identity=dict(protocol_sha256=digest(OUT/'protocol.json'),parent_protocol_sha256=spec['parent_protocol_sha256'],
                  parent_implementation_sha256=digest(file),calibration_sha256=digest(parent.OUT/'calibration/completion.json'),
                  physical=physical,exports={k:v['sha256'] for k,v in receipt['states'].items()},
                  source_sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in files})
    immutable(OUT/'implementation.json',identity,verify)
    return receipt,physical


def gate_values(selection,confirm,done,physical):
    winner=parent.choose(selection['scores'])
    require(winner==selection['winner']==done['selected'] and selection['physical']==physical and
            selection['n']==128 and set(physical)==set(parent.ROLES) and len(set(physical.values()))==3,
            'Frozen dev FID128 winner or physical weights differ')
    if winner=='unit':
        require(confirm is None and done['status']=='closed_unit' and done['n']==0 and done['advance'] is False,
                'Incorrect unit-winner closure')
        return False
    require(done['status']=='measured' and done['n']==confirm['n']==256 and confirm['selected']==winner
            and confirm['physical']=={a:physical[a] for a in ('unit',winner)}
            and done['advance']==confirm['advance']==parent.advances(winner,confirm['scores'],confirm['median_seconds']),
            'Different FID256 winner, latency, or physical weights')
    return done['advance']


def freeze(physical,verify):
    end=parent.OUT/'completion.json'
    if not end.is_file():
        raise FileNotFoundError('Awaiting parent search/confirmation completion '+str(end))
    # The parent strict verifier replays the search, gate and generator evidence without writing.
    done=parent.execute('verify')
    selection=read(parent.OUT/'selection.json')
    confirmation=None if done['selected']=='unit' else read(parent.OUT/'confirmation.json')
    advance=gate_values(selection,confirmation,done,physical)
    require(done==read(end) and done['selection_sha256']==digest(parent.OUT/'selection.json')
            and done['implementation_sha256']==digest(parent.OUT/'implementation.json'),'Unbound parent decision')
    winner=done['selected']
    decision=dict(advance=advance,selected=winner,alpha=parent.ALPHA[winner],fit_fid128=selection['scores'][winner]['fid'],
                  parent_completion_sha256=digest(end),parent_selection_sha256=done['selection_sha256'],
                  parent_confirmation_sha256=done.get('confirmation_sha256'),parent_latency_sha256=done.get('latency_sha256'),
                  physical=dict(unit=physical['unit'],selected=physical[winner]),implementation_sha256=digest(OUT/'implementation.json'))
    immutable(OUT/'selection.json',decision,verify)
    return decision


def donor_banks(rows,spec,decision):
    end=donor.OUT/'completion.json'
    if not end.is_file():
        raise FileNotFoundError('Awaiting completed official FLUX.1-dev common final '+str(end))
    def frozen_numeric(path,value):
        require(path.is_file(),'Missing upstream measurement '+str(path))
        parent.verify_values(read(path),value)
    with ExitStack() as stack:
        for module in (donor.old,donor.pooled):
            stack.enter_context(patch.object(module,'save',donor.frozen))
        stack.enter_context(patch.object(donor,'store_result',frozen_numeric))
        stack.enter_context(patch.object(donor.pooled.poll,'store_result',frozen_numeric))
        receipt=donor.verify()
    src=ROOT/receipt['source_study']
    require(receipt['model']=='flux_dev' and receipt['n']==len(rows)==5000 and receipt['status'] in ('measured','inherited')
            and receipt['protocol_sha256']==donor.PLAN and receipt['steps']==spec['steps'] and receipt['resolution']==1024
            and receipt['common_manifest_sha256']==spec['manifest']['sha256'] and receipt['ordered_ids_sha256']==spec['ordered_ids_sha256']
            and src in (donor.OUT,donor.old.OUT,donor.pooled.OUT),'Mismatched official common panel')
    ref=src/'final5000/real.npz'
    official=receipt['roles']['official']
    folder=src/'official/final5000'/donor.old.label(donor.old.BASE)
    study=read(parent.SOURCE/'design.json')
    require(official['gains']==[1.,1.] and official['physical']==dict(checkpoint_sha256=spec['checkpoint_sha256'],gains=[1.,1.])
            and official['feature_path']==str((folder/'features.npz').relative_to(ROOT)) and official['source']==donor.source(folder/'fid.json')
            and receipt['reference_feature_path']==str(ref.relative_to(ROOT)) and receipt['reference_archive_sha256']==digest(ref)
            and official['quality_receipts']==donor.source(folder/'samples.jsonl'),'Wrong official deployment sources')
    real,h=donor.old.reference(src,study,'final5000',rows)
    unit=donor.old.verified_features(src,study,'final5000',donor.old.BASE,rows,read(folder/'fid.json'),real,h,check_score=False)
    require(h==receipt['reference_archive_sha256'] and official['feature_array_sha256']==donor.array_hash(unit)
            and receipt['reference_array_sha256']==donor.array_hash(real),'Changed official or reference features')
    pngs=[folder/'images'/(r['filename']+'.png') for r in rows]
    route=dict(donor_completion=donor.source(end),source_study=receipt['source_study'],official_fid=official['fid'],
               unit_physical=decision['physical']['unit'],checkpoint_sha256=spec['checkpoint_sha256'],
               reference=donor.source(ref),unit=donor.source(folder/'features.npz'),official_score=official['source'],
               official_configuration=official['config'],quality_receipts=official['quality_receipts'],
               ordered_png_sha256=parent.objhash([digest(p) for p in pngs]),reference_array_sha256=donor.array_hash(real),
               official_array_sha256=donor.array_hash(unit),reference_images_sha256=receipt['reference_images_sha256'],
               ordered_rows_sha256=spec['ordered_rows_sha256'],fresh=['selected'],reused=['unit'])
    return real,unit,route


class Selected:
    def __init__(self,deployment,winner):
        self.deployment=deployment
        self.roles={'unit':'unit','selected':winner}
    def activate(self,role):
        self.deployment.activate(self.roles[role])
    def image(self,role,row):
        return self.deployment.image(self.roles[role],row)


def fresh(rows,run,policy,live):
    folder=OUT/'ordinary'
    paths=[]; hashes=[]
    for i,row in enumerate(rows,1):
        path=folder/'images/selected'/(row['filename']+'.png')
        def render():
            live.activate('selected')
            img=live.image('selected',row)
            require(img.mode=='RGB' and img.size==(1024,1024),'Bad ordinary image')
            path.parent.mkdir(exist_ok=True,parents=True)
            parent.atomic_save_png(img,path)
            return dict(png_sha256=digest(path))
        ident=dict(kind='quality',run=run,arm='selected',id=row['id'],seed=row['seed'])
        event,h=parent.operation(folder/'attempts/quality/selected'/row['filename'],ident,render if live else None)
        require(digest(path)==event['png_sha256'],'Changed V-row final image')
        hashes.append(h);paths.append(path)
        if live and i%100==0:
            print('Final dev V images',i,flush=True)
    target=folder/'features/selected.npz'
    meta=dict(run=run,arm='selected',ordered_receipts_sha256=parent.objhash(hashes))
    image_hashes=[digest(p) for p in paths]
    def extract():
        with parent.scoring_precision():
            if target.exists():
                previous,_=parent.read_feature(target,rows,digest(target),dict(policy,**meta,image_hashes=image_hashes))
                result=live.deployment.evaluator.fid_features(paths)
                require(previous.shape==result.shape and np.allclose(previous,result,atol=5e-5,rtol=1e-5),'Unsealed bank changed')
            else:
                parent.cache_features(target,live.deployment.evaluator,rows,paths,policy,meta)
        return dict(feature_sha256=digest(target))
    e,h=parent.operation(folder/'attempts/score/selected',dict(kind='score',run=run,arm='selected'),extract if live else None)
    bank,_=parent.read_feature(target,rows,e['feature_sha256'],dict(policy,**meta,image_hashes=image_hashes))
    proof=dict(feature=donor.source(target),array_sha256=donor.array_hash(bank),ordered_png_sha256=parent.objhash(image_hashes),
               ordered_receipts_sha256=meta['ordered_receipts_sha256'],score_event_sha256=h)
    return bank,proof


def estimates(unit,selected,real,labels):
    require(unit.shape==selected.shape==real.shape and len(labels)==len(real) and
            Counter(labels.tolist())=={i:len(real)//10 for i in range(10)},'Unmatched banks or delete groups')
    banks=dict(unit=unit,selected=selected)
    scores=[gaussian_scores(banks,real,ix) for ix in (slice(None),*(labels!=i for i in range(10)))]
    full,*d=[s['selected']['fid']-s['unit']['fid'] for s in scores]
    d=np.asarray(d)
    se=float(np.sqrt(.9*np.square(d-d.mean()).sum()))
    w=float(t.ppf(.975,9))*se
    return dict(scores=scores[0],deleted_scores=scores[1:],
                contrasts=dict(selected_minus_unit=dict(candidate='selected',control='unit',delta=full,delete_group_deltas=d.tolist(),
                                                        se=se,approximate_t95=[full-w,full+w])))


def work(folder,run,n):
    counts,seconds=Counter(),Counter()
    unknown=[]; hashes=[]
    for path in sorted((folder/'attempts').rglob('*.json')):
        e=read(path); k=e['kind']
        require(k in ('score','quality','warmup','timed') and path.relative_to(folder/'attempts').parts[0]==k
                and e['arm'] in (['selected'] if k in ('quality','score') else ARMS)
                and e['status'] in ('started','completed') and e['run']==run,'Foreign terminal event')
        hashes.append(digest(path))
        if e['status']=='started':
            unknown.append(str(path.relative_to(folder)))
        else:
            require(np.isfinite(e['wall_seconds']) and e['wall_seconds']>=0,'Nonfinite attempt time')
            counts[k]+=1;seconds[k]+=e['wall_seconds']
    require(counts['quality']==n and counts['score']==1 and counts['warmup']>=6 and counts['timed']>=20,'Missing final events')
    return dict(new_quality_images=n,reused_quality_images=n,reused_reference_features=n,
                quality_by_role=dict(unit=dict(new=0,reused=n),selected=dict(new=n,reused=0)),
                new_timing_calls=26,completed_operations=dict(counts),completed_wall_seconds_by_operation=dict(seconds),
                unresolved_attempts=unknown,attempt_receipts_sha256=parent.objhash(hashes),
                completed_new_denoiser_calls=50*(counts['quality']+counts['warmup']+counts['timed']))


def measure(spec,rows,timed,receipt,decision,replay):
    real,unit,route=donor_banks(rows,spec,decision)
    immutable(OUT/'source_route.json',route,replay)
    require(parent.complete_references(rows)==read(parent.OUT/'protocol.json')['reference_archive_sha256'],'Changed original MJHQ asset')
    live=None
    if not replay:
        parent.flux_dev.encode_rows(rows+timed)
        live=Selected(parent.Deployment(spec,receipt),decision['selected'])
    gpu=read(OUT/'execution.json')['gpu'] if replay else torch.cuda.get_device_name()
    require('5090' in gpu,'Wrong device')
    em=[]
    for r in rows+timed:
        parent.flux_dev.read_embeddings(r,spec['encoder_sha256'])
        em.append(digest(parent.flux_dev.embedding_path(r)))
    ex=dict(ordinary=True,steps=50,selection_sha256=digest(OUT/'selection.json'),implementation_sha256=digest(OUT/'implementation.json'),
            protocol_sha256=digest(OUT/'protocol.json'),source_route_sha256=digest(OUT/'source_route.json'),gpu=gpu,capability=[12,0],
            physical=decision['physical'],checkpoint_sha256=spec['checkpoint_sha256'],generation_tf32=spec['generation_tf32'],
            embeddings_sha256=parent.objhash(em),ordered_rows_sha256=spec['ordered_rows_sha256'],timing_rows_sha256=spec['timing_rows_sha256'])
    immutable(OUT/'execution.json',ex,replay)
    run=digest(OUT/'execution.json')
    folder=OUT/'ordinary'
    candidate,proof=fresh(rows,run,spec['scorer'],live)
    clock=parent.clock_session(folder,timed,ARMS,run,live)
    fitted=estimates(unit,candidate,real,groups(rows))
    require(abs(fitted['scores']['unit']['fid']-route['official_fid'])<1e-6,'Common official FID differs from same-bank replay')
    report=dict(run=run,n=len(rows),selected=decision['selected'],alpha=decision['alpha'],roles=ARMS,physical=decision['physical'],
                selection_sha256=ex['selection_sha256'],final_manifest_sha256=spec['manifest']['sha256'],group_sha256=spec['group_sha256'],
                source_route_sha256=ex['source_route_sha256'],feature_sha256=dict(unit=route['unit']['sha256'],
                selected=proof['feature']['sha256'],reference=route['reference']['sha256']),fresh_proof=proof,
                median_seconds=clock['median_seconds'],latency_sha256=digest(folder/'latency.json'),work=work(folder,run,len(rows)),**fitted)
    immutable(OUT/'confirmation.json',report,replay,numeric=True)
    return report


def execute(stage):
    verify=stage=='verify'
    if verify and not (OUT/'completion.json').is_file():
        raise FileNotFoundError('No completed terminal result')
    spec,rows,timed=register(verify)
    if stage in ('register','prepare'):
        return
    receipt,physical=bind(spec,verify)
    if stage=='bind':
        return
    decision=freeze(physical,verify)
    common=dict(advance=decision['advance'],selected=decision['selected'],protocol_sha256=digest(OUT/'protocol.json'),
                implementation_sha256=digest(OUT/'implementation.json'),selection_sha256=digest(OUT/'selection.json'))
    if not decision['advance']:
        require(not any((OUT/k).exists() for k in ('ordinary','confirmation.json','source_route.json','execution.json')),
                'Closed dev V gate has terminal observations')
        done=dict(**common,status='not_advanced',n=0,new_quality_images=0,reused_quality_images=0,new_timing_calls=0)
    elif stage=='gate':
        return decision
    else:
        r=measure(spec,rows,timed,receipt,decision,verify or (OUT/'confirmation.json').is_file())
        done=dict(**common,status='measured',n=len(rows),run=r['run'],confirmation_sha256=digest(OUT/'confirmation.json'),
                  latency_sha256=r['latency_sha256'],**{k:r['work'][k] for k in ('new_quality_images','reused_quality_images','new_timing_calls')})
    immutable(OUT/'completion.json',done,verify)
    return done


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['register','prepare','bind','gate','run','verify'])
    stage=p.parse_args().stage
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if stage=='verify':
        require((OUT/'completion.json').is_file(),'No completed terminal result')
        print(execute(stage),flush=True)
    else:
        OUT.mkdir(exist_ok=True,parents=True)
        with (OUT/'.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            print(execute(stage),flush=True)
