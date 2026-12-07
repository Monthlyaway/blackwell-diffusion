"""Evaluate one FID-selected FLUX.1-dev smooth floor and the common official unit on MJHQ5000."""
import argparse
import fcntl
import hashlib
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from safetensors.torch import load_file,save_file

import flux_dev_floor_fid as parent
import flux_dev_v_row_final5000 as shared
from search_fid_features import ROOT,digest

OUT=parent.OUT.parent/'text_ff_floor_final5000_v1'
ARMS=['unit','selected']
donor=shared.donor
read,require,immutable=parent.read,parent.require,parent.immutable


def register(verify=False):
    # Shared register only checks pre-existing registration metadata and the canonical manifest.
    # It does not read any final images, feature banks, parent fit results, or final FIDs.
    baseline,rows,timed=shared.register(verify=True)
    p=read(parent.OUT/'protocol.json')
    require(p['target']==parent.TARGET and p['changed_columns']==492 and p['floors']==parent.FLOORS
            and p['ordered_arms']==parent.ARMS and p['original_only_below']==.0001
            and all(baseline[k]==p[k] for k in ('model','steps','resolution','batch_size','guidance','text_length','precision',
                                                'checkpoint_sha256','generation_tf32','scorer','encoder_sha256'))
            and p['cohorts']==read(shared.parent.OUT/'protocol.json')['cohorts'] and ARMS==shared.ARMS,
            'Incompatible floor FID experiment or common dev cohort')
    asset=read(ROOT/'artifacts/data/image_assets.json')['files'][0]
    require(digest(Path(asset['path']))==asset['sha256']==p['reference_archive_sha256'],'Wrong source MJHQ archive')
    with ZipFile(asset['path']) as archive:
        refs=[hashlib.sha256(archive.read(r['category']+'/'+r['filename']+'.jpg')).hexdigest() for r in rows]
    spec={k:baseline[k] for k in ('model','n','steps','resolution','batch_size','guidance','text_length','precision',
          'checkpoint_sha256','generation_tf32','scorer','encoder_sha256','manifest','ordered_rows_sha256','ordered_ids_sha256',
          'group_sha256','timing_rows_sha256','common_control_protocol_sha256','timing','contrast','roles')}
    spec.update(target=parent.TARGET,floors=parent.FLOORS,changed_columns=p['changed_columns'],active_packed_sha256=p['active_packed_sha256'],
                pretrained_original_sha256=p['orig_sha256'],reference_archive_sha256=asset['sha256'],reference_images_sha256=parent.row_hash(refs),
                parent_protocol_sha256=digest(parent.OUT/'protocol.json'),common_dev_implementation_sha256=digest(donor.OUT/'implementation.json'),
                populations_from=digest(shared.OUT/'protocol.json'),fit_scope='A frozen p13 or p7 static block-one text FF smooth floor from ordinary FID128; final rows are excluded from selection.',
                gate='Unit FID128 closes; otherwise require same-session FID256 strictly below fresh unit and median latency <= 1.05 times fresh unit before any final generation.',
                routing='On promotion require the completed official unified dev final proof, use its canonical real feature bank and 5000 official PNGs/features in place. Never generate official quality twice. Generate the selected floor only. All final time samples are fresh in one unit/selected session.',
                expected=dict(new_quality_images=5000,inherited_official_images=5000,new_unit_timing_calls=13,new_selected_timing_calls=13,new_denoiser_calls=251300))
    file=OUT/'protocol.json'
    require(file.is_file() or not any((q).exists() for q in (parent.OUT/'selection.json',OUT/'selection.json',OUT/'ordinary',OUT/'execution.json',OUT/'completion.json')),
            'Reserve terminal protocol before learning floor preferences')
    immutable(file,spec,verify)
    return spec,rows,timed


def export(arm,state,verify):
    folder=OUT/'exports'
    path=folder/(arm+'.safetensors')
    if not path.is_file():
        require(not verify,'Missing frozen floor export')
        folder.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder,delete=False) as f:
            temporary=Path(f.name)
        try:
            save_file({parent.TARGET:state.detach().cpu().contiguous()},str(temporary))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    stored=load_file(str(path),device='cpu')
    require(set(stored)=={parent.TARGET} and stored[parent.TARGET].dtype==torch.bfloat16 and torch.equal(state,stored[parent.TARGET]),
            'Changed exported static floor weights')
    return dict(file=donor.source(path),parameter=parent.TARGET,packed_sha256=parent.tensor_digest(state))


def bind(spec,verify=False):
    p=read(parent.OUT/'protocol.json')
    states=parent.bind(p,strict=True)
    require({k:parent.tensor_digest(x) for k,x in states.items()}==spec['active_packed_sha256'],'Reconstructed floors differ from registration')
    files=[Path(__file__),Path(parent.__file__),Path(shared.__file__),Path(shared.parent.__file__),
           Path(donor.__file__),Path(donor.old.__file__),Path(donor.pooled.__file__),
           Path(__file__).with_name('pixart_kv_final5000.py'),Path(__file__).with_name('pixart_last_step_paired2000.py')]
    shared_impl=read(shared.OUT/'implementation.json')
    require(shared_impl['source_sha256'][str(Path(shared.__file__).resolve().relative_to(ROOT))]==digest(Path(shared.__file__))
            and read(donor.OUT/'implementation.json')['protocol']==spec['common_control_protocol_sha256'],
            'Unregistered common terminal code')
    identity=dict(protocol_sha256=digest(OUT/'protocol.json'),parent_protocol_sha256=spec['parent_protocol_sha256'],
                  parent_implementation_sha256=digest(parent.OUT/'implementation.json'),target=parent.TARGET,
                  physical=spec['active_packed_sha256'],original_sha256=spec['pretrained_original_sha256'],
                  exports={a:export(a,states[a],verify) for a in parent.ARMS[1:]},
                  source_sha256={str(f.resolve().relative_to(ROOT)):digest(f) for f in files})
    immutable(OUT/'implementation.json',identity,verify)
    return states


def gate_values(fit,confirm,done,physical):
    winner=parent.choose(fit['scores'])
    require(fit['n']==128 and winner==fit['winner']==done['selected'] and fit['physical']==physical
            and set(physical)==set(parent.ARMS) and len(set(physical.values()))==3
            and done['fit_new_quality_images']==fit['cost']['committed_quality_images']==256
            and done['fit_reused_quality_images']==128,'Floor selection or physical FID128 costs differ')
    if winner=='unit':
        require(confirm is None and done['status']=='closed_unit' and done['advance'] is False
                and (done['n'],done['new_quality_images'],done['new_timing_calls'])==(0,0,0),'Incorrect unit-winner closure')
        return False
    require(confirm is not None and done['status']=='measured' and done['n']==confirm['n']==256
            and done['new_quality_images']==512 and done['new_timing_calls']==26 and confirm['physical']==physical
            and confirm['selected']==winner and confirm['fresh_roles']==['unit',winner] and confirm['same_generation_session_as_unit']
            and confirm['advance']==done['advance']==parent.advance(winner,confirm['scores'],confirm['median_seconds']),
            'Independent FID256 or latency gate differs')
    return done['advance']


def freeze(spec,verify):
    path=parent.OUT/'completion.json'
    if not path.is_file():
        raise FileNotFoundError(f'Awaiting ordinary floor FID128/256 completion at {path}')
    done=parent.execute('verify')
    fit=read(parent.OUT/'selection.json')
    confirm=None if fit['winner']=='unit' else read(parent.OUT/'confirmation.json')
    physical=spec['active_packed_sha256']
    admitted=gate_values(fit,confirm,done,physical)
    require(done==read(path) and done['selection_sha256']==digest(parent.OUT/'selection.json')
            and done['fit_source_sha256']==digest(parent.OUT/'fit_source.json')
            and done['protocol_sha256']==spec['parent_protocol_sha256'] and done['implementation_sha256']==digest(parent.OUT/'implementation.json'),
            'Unbound floor study lineage')
    if confirm:
        require(done['confirmation_sha256']==digest(parent.OUT/'confirmation.json') and done['latency_sha256']==digest(parent.OUT/'confirm256/latency.json')
                and confirm['fixed_transformer_sha256']==fit['fixed_transformer_sha256'],'Different validation bytes')
    winner=fit['winner']
    decision=dict(advance=admitted,selected=winner,floor=parent.FLOORS[winner],target=parent.TARGET,fit_fid128=fit['scores'][winner]['fid'],
                  selected_export=read(OUT/'implementation.json')['exports'].get(winner),
                  physical=dict(unit=physical['unit'],selected=physical[winner]),fixed_transformer_sha256=fit['fixed_transformer_sha256'],
                  parent_completion_sha256=digest(path),parent_selection_sha256=done['selection_sha256'],parent_fit_source_sha256=done['fit_source_sha256'],
                  parent_confirmation_sha256=done.get('confirmation_sha256'),parent_latency_sha256=done.get('latency_sha256'),
                  implementation_sha256=digest(OUT/'implementation.json'))
    immutable(OUT/'selection.json',decision,verify)
    return decision


def fresh(folder,rows,run,policy,live):
    ops=parent.common
    paths=[]
    events=[]
    for i,row in enumerate(rows,1):
        png=folder/'images/selected'/(row['filename']+'.png')
        def render():
            live.activate('selected')
            img=live.image('selected',row)
            require(img.mode=='RGB' and img.size==(1024,1024),'Unexpected ordinary dev image')
            png.parent.mkdir(parents=True,exist_ok=True)
            ops.atomic_save_png(img,png)
            return dict(png_sha256=digest(png))
        identity=dict(kind='quality',arm='selected',run=run,id=row['id'],seed=row['seed'])
        event,h=ops.operation(folder/'attempts/quality/selected'/row['filename'],identity,render if live else None)
        require(digest(png)==event['png_sha256'],'Changed archived ordinary floor image')
        events.append(h)
        paths.append(png)
        if live and i%100==0:
            print(f'FLUX dev floor FID5000 {i}/{len(rows)}',flush=True)
    feature=folder/'features/selected.npz'
    images=[digest(p) for p in paths]
    meta=dict(run=run,arm='selected',ordered_receipts_sha256=parent.objhash(events))
    fields=dict(policy,**meta,image_hashes=images)
    def score():
        with ops.scoring_precision():
            if feature.exists():
                saved,_=ops.read_feature(feature,rows,digest(feature),fields)
                actual=live.deployment.evaluator.fid_features(paths)
                require(actual.shape==saved.shape and np.allclose(saved,actual,atol=5e-5,rtol=1e-5),'Orphaned floor bank differs')
            else:
                ops.cache_features(feature,live.deployment.evaluator,rows,paths,policy,meta)
        return dict(feature_sha256=digest(feature))
    event,h=ops.operation(folder/'attempts/score/selected',dict(kind='score',arm='selected',run=run),score if live else None)
    bank,_=ops.read_feature(feature,rows,event['feature_sha256'],fields)
    return bank,dict(feature=donor.source(feature),array_sha256=donor.array_hash(bank),ordered_png_sha256=parent.objhash(images),
                     ordered_receipts_sha256=meta['ordered_receipts_sha256'],score_event_sha256=h)


def measure(spec,rows,timed,states,decision,replay):
    if replay:
        require(all((OUT/f).is_file() for f in ('source_route.json','execution.json','ordinary/latency.json','confirmation.json')),
                'Incomplete archived final measurement')
    # Donor verification is reached only after promotion and never creates final controls.
    real,unit,route=shared.donor_banks(rows,spec,decision)
    require(route['fresh']==['selected'] and route['reused']==['unit'] and route['reference_images_sha256']==spec['reference_images_sha256']
            and route['checkpoint_sha256']==spec['checkpoint_sha256'] and route['unit_physical']==decision['physical']['unit']
            and len(rows)==real.shape[0]==unit.shape[0] and real.shape==unit.shape,'Mismatched canonical unit or reference evidence')
    require(parent.common.complete_references(rows)==spec['reference_archive_sha256'],'Original JPEGs differ from the registered archive')
    route=dict(route,target=parent.TARGET,selected_export=decision['selected_export'],common_implementation_sha256=spec['common_dev_implementation_sha256'])
    immutable(OUT/'source_route.json',route,replay)
    require({k:os.environ.get(k) for k in spec['scorer']['blas_thread_environment']}==spec['scorer']['blas_thread_environment'],
            'Use the registered BLAS/OMP environment')
    # Both ordinary clock arms and quality use the CPU setting of the official common final generator.
    torch.set_num_threads(4)
    live=None
    if not replay:
        parent.common.exclusive()
        require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name(),'Requires single SM120 RTX 5090')
        parent.flux_dev.encode_rows(rows+timed)
        deploy=parent.Deployment(read(parent.OUT/'protocol.json'),states)
        live=shared.Selected(deploy,decision['selected'])
        gpu=torch.cuda.get_device_name()
        fixed=deploy.fixed
    else:
        execution=read(OUT/'execution.json')
        gpu,fixed=execution['gpu'],execution['fixed_transformer_sha256']
    require('5090' in gpu and fixed==decision['fixed_transformer_sha256'],'Different accelerator or unchanged transformer bytes')
    for r in rows+timed:
        parent.flux_dev.read_embeddings(r,spec['encoder_sha256'])
    emb=parent.objhash([digest(parent.flux_dev.embedding_path(r)) for r in rows+timed])
    ex=dict(ordinary=True,steps=50,selection_sha256=digest(OUT/'selection.json'),protocol_sha256=digest(OUT/'protocol.json'),
            implementation_sha256=digest(OUT/'implementation.json'),source_route_sha256=digest(OUT/'source_route.json'),gpu=gpu,capability=[12,0],
            physical=decision['physical'],fixed_transformer_sha256=fixed,target=parent.TARGET,selected_export=decision['selected_export'],
            checkpoint_sha256=spec['checkpoint_sha256'],generation_tf32=spec['generation_tf32'],generation_cpu_threads=4,
            embeddings_sha256=emb,ordered_rows_sha256=spec['ordered_rows_sha256'],timing_rows_sha256=spec['timing_rows_sha256'])
    immutable(OUT/'execution.json',ex,replay)
    run=digest(OUT/'execution.json')
    folder=OUT/'ordinary'
    try:
        candidate,proof=fresh(folder,rows,run,spec['scorer'],live)
        clock=parent.common.clock_session(folder,timed,ARMS,run,live)
    finally:
        if live is not None:
            live.deployment.restore_and_check()
    result=shared.estimates(unit,candidate,real,shared.groups(rows))
    require(abs(result['scores']['unit']['fid']-route['official_fid'])<1e-6,'Different canonical official FID')
    report=dict(n=len(rows),run=run,selected=decision['selected'],floor=decision['floor'],target=parent.TARGET,roles=ARMS,
                physical=decision['physical'],fixed_transformer_sha256=fixed,selected_export=decision['selected_export'],
                selection_sha256=ex['selection_sha256'],final_manifest_sha256=spec['manifest']['sha256'],group_sha256=spec['group_sha256'],
                source_route_sha256=ex['source_route_sha256'],feature_sha256=dict(unit=route['unit']['sha256'],selected=proof['feature']['sha256'],
                reference=route['reference']['sha256']),fresh_proof=proof,median_seconds=clock['median_seconds'],
                latency_sha256=digest(folder/'latency.json'),work=shared.work(folder,run,len(rows)),**result)
    immutable(OUT/'confirmation.json',report,replay,numeric=True)
    return report


def execute(stage):
    verify=stage=='verify'
    if verify and not (OUT/'completion.json').is_file():
        raise FileNotFoundError('No complete floor FID5000 outcome')
    spec,rows,timed=register(verify)
    if stage=='prepare':
        return
    states=bind(spec,verify)
    if stage=='bind':
        return
    decision=freeze(spec,verify)
    info=dict(advance=decision['advance'],selected=decision['selected'],protocol_sha256=digest(OUT/'protocol.json'),
              implementation_sha256=digest(OUT/'implementation.json'),selection_sha256=digest(OUT/'selection.json'))
    if not decision['advance']:
        require(not any((OUT/p).exists() for p in ('source_route.json','execution.json','ordinary','confirmation.json')),
                'Closed floor gate has terminal measurements')
        done=dict(**info,status='not_advanced',n=0,new_quality_images=0,reused_quality_images=0,new_timing_calls=0)
    elif stage=='gate':
        return decision
    else:
        report=measure(spec,rows,timed,states,decision,verify or (OUT/'confirmation.json').is_file())
        done=dict(**info,status='measured',n=len(rows),run=report['run'],confirmation_sha256=digest(OUT/'confirmation.json'),
                  latency_sha256=report['latency_sha256'],**{k:report['work'][k] for k in ('new_quality_images','reused_quality_images','new_timing_calls')})
    immutable(OUT/'completion.json',done,verify)
    return done


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','bind','gate','run','verify'))
    stage=parser.parse_args().stage
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.lock').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(execute(stage),flush=True)
