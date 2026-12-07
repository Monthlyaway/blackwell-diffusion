"""Evaluate a promoted four-step FLUX.1-schnell terminal FID policy on the reserved MJHQ5000."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path
from statistics import median
import time
from unittest.mock import patch

import numpy as np
from scipy.stats import t
import torch

import flux_final5000 as common
import flux_terminal_fit as fit
import flux_terminal_confirm as confirm
import flux_terminal_panel as panel
import pixart_kv_fid_search as ordinary
import unified_sana_flux_final5000 as unified
from compare_flux_supervisors import read, read_feature, row_hash
from pixart_kv_final5000 import gaussian_scores
from pixart_last_step_paired2000 import groups, objhash
from pixart_reround_fid import verify_values
from promote_pixart import complete_references
from search_fid_features import ROOT, digest
from search_flux_gains import save

OUT = panel.OUT.parent / 'terminal_gain_final5000_v1'
DONOR = unified.out('flux')
ARMS = list(panel.ROLES)
require = panel.require


def register():
    protocol = read(panel.OUT/'protocol.json')
    study = read(panel.PARENT/'design.json')
    prior = read(common.OUT/'protocol.json')
    rows = common.final_rows()
    timed = common.load_manifest(unified.TIMED['flux'])[:13]
    labels = groups(rows)
    require(len(rows)==prior['n']==5000 and len(timed)==13
            and all(sorted(Counter(r['category'] for r,g in zip(rows,labels,strict=True) if g==j).values())==[50]*10 for j in range(10))
            and protocol['manifest_sha256']['final']==prior['panel_sha256']==digest(common.MANIFEST)
            and prior['feature_policy']==protocol['feature_policy']==study['feature_policy']
            and prior['search_design_sha256']==digest(panel.PARENT/'design.json')
            and prior['ordered_ids_sha256']==row_hash([r['id'] for r in rows])
            and read(DONOR/'implementation.json')['protocol']==digest(unified.COMMON)==unified.POLICY,
            'Changed registered final panel, common control provenance, model or scorer')
    spec = dict(model=protocol['model'],n=5000,steps=4,resolution=1024,batch_size=1,text_length=256,guidance=0,
                checkpoint=study['source']['official']['native_checkpoint_sha256'],custom_state=study['source']['custom']['state_fingerprint'],
                generation_tf32=study['generator_tf32'],scorer=prior['feature_policy'],packages=study['package_versions'],
                protocol_inputs={str(p.relative_to(ROOT)):digest(p) for p in [panel.OUT/'protocol.json',panel.PARENT/'design.json',
                    panel.STATIC,common.OUT/'protocol.json',unified.COMMON,DONOR/'implementation.json',common.MANIFEST,
                    ROOT/'artifacts/data/image_assets.json',unified.TIMED['flux']]},reference_archive=read(ROOT/'artifacts/data/image_assets.json')['files'][0]['sha256'],
                final_manifest_sha256=prior['panel_sha256'],ordered_rows_sha256=objhash(rows),groups_sha256=objhash(labels.tolist()),
                role_order=ARMS,static=protocol['static_winner'],calls=dict(unit=['custom_unit']*4,terminal=['custom_unit']*3+['frozen_terminal_fit'],
                    static=['original_static_fit']*4,official=['released_unit']*4),gate=protocol['final_gate'],
                closed='Publish n=0 and zero final work immediately on unit FID128 or nonqualifying ordinary FID400.',
                source_assignment='Require a completed common final receipt after promotion. Reuse custom_unit and official. Also reuse selected for static only when all four calls use the same custom state and the exact original all-step FID winner gains. Always generate terminal through the full ordinary four-call path. Freeze the routing before any final generation. Incompatible controls invalidate the run.',
                primary='terminal minus original all-step static, with paired secondary differences against custom unit and official. No final selection.',
                uncertainty='Empirical 2048-D Gaussian FID in float64 on the full panel and ten delete groups shared by real and all arms. Each group removes 50 of each category. Report delta +/- t(9,.975) * sqrt(9/10 * sum((delete_delta-mean_delete_delta)^2)).',
                timing=dict(warmup=3,repeats=10,timed_rows_sha256=objhash(timed),row_ids=[r['id'] for r in timed],
                    interleaving_sha256=objhash(ordinary.timing_order(timed,ARMS)),scope='One fresh interleaved session. Synchronized complete ordinary batch-one image including cached embedding transfer, all denoising calls, VAE, PIL, terminal hook setup, projection switch and restore. Fixed model selection outside timing.'))
    path = OUT/'protocol.json'
    require(path.exists() or not any(p.exists() for p in (confirm.FIT/'selection.json',panel.OUT/'completion.json',OUT/'selection.json')),
            'Register before terminal FID selection')
    save(path,spec,immutable=True)
    return rows,timed,spec


def bind(spec):
    parent = read(panel.OUT/'confirm_implementation.json')
    custom = read(panel.PARENT/'design.json')
    donor = read(DONOR/'implementation.json')
    score = parent['scoring']
    require(all(spec['scorer'][k]==score[k] for k in ('device','mode','batch_size','tf32'))
            and score['weights']==spec['scorer']['extractor_sha256']==donor['extractor']['sha256']
            and score['torch']==spec['scorer']['packages']['torch']
            and ordinary.policy()==score and custom['source_sha256']['src/blackwell_quant/evaluation.py']==score['extractor_sha256'],
            'Incompatible clean-feature evaluator, precision or weights')
    frozen_sources=(custom['source_sha256'],donor['sources'],parent['source_sha256'])
    require(all(digest(ROOT/k)==v for source in frozen_sources for k,v in source.items()),'Upstream implementation differs from its registration')
    source = {k:v for original in frozen_sources for k,v in original.items()}
    scripts = Path(__file__).resolve().parent
    more = (Path(__file__).resolve(),*(scripts/name for name in ('pixart_kv_final5000.py','pixart_reround_fid.py',
            'pixart_fid_kid_panel400.py','pixart_bias_search.py','sana_radius_supervisor.py')))
    source.update({str(p.relative_to(ROOT)):digest(p) for p in more})
    require(all(digest(ROOT/k)==h for k,h in source.items()) and all(digest(ROOT/k)==h for k,h in spec['protocol_inputs'].items())
            and parent['protocol_sha256']==digest(panel.OUT/'protocol.json')
            and parent['fit_implementation_sha256']==digest(confirm.FIT/'implementation.json')
            and parent['roles']==ARMS,'Changed code, model registration or scorer')
    path = OUT/'implementation.json'
    require(path.exists() or not (OUT/'selection.json').exists(),'Bind before making the final selection')
    save(path,dict(protocol_sha256=digest(OUT/'protocol.json'),validation_sha256=digest(panel.OUT/'confirm_implementation.json'),
                   scorer=score,inputs=source),immutable=True)


def freeze(spec):
    parent = panel.OUT
    for path in (parent/'completion.json',parent/'confirm_selection.json',confirm.FIT/'selection.json'):
        if not path.is_file():
            raise FileNotFoundError(f'Awaiting completed terminal FID128/400 gate at {path}')
    end, selection = read(parent/'completion.json'),read(parent/'confirm_selection.json')
    require(end['confirm_selection_sha256']==digest(parent/'confirm_selection.json')
            and selection['fit_selection_sha256']==digest(confirm.FIT/'selection.json')
            and selection['implementation_sha256']==digest(parent/'confirm_implementation.json')
            and selection['static']==spec['static'], 'Upstream terminal selection changed')
    files = ['completion.json','confirm_selection.json','fit/selection.json']
    if end['status']=='measured':
        files += ['confirmation.json','ordinary/latency.json','ordinary/execution.json']
    require(all((parent/p).is_file() for p in files), 'Incomplete ordinary validation')
    fit.execute('verify')
    with patch.object(confirm,'save',unified.frozen):
        confirm.run('verify')
    output = dict(selected=selection['selected'],static=selection['static'],advance=end['advance'],
                  gate_status=end['status'],gate_receipts={p:digest(parent/p) for p in files},validation_n=end['n'],
                  implementation_sha256=digest(OUT/'implementation.json'))
    if end['status']=='closed_unit':
        require(end['n']==0 and selection['selected']==list(panel.BASE) and not end['advance'],'Invalid unit FID128 closure')
        return output
    report, ex = read(parent/'confirmation.json'),read(parent/'ordinary/execution.json')
    require(end['status']=='measured' and end['n']==report['n']==400 and selection['selected']!=list(panel.BASE)
            and end['confirmation_sha256']==digest(parent/'confirmation.json')
            and end['latency_sha256']==report['latency_sha256']==digest(parent/'ordinary/latency.json')
            and end['advance']==report['advance']==confirm.qualifies(report['scores'],report['median_seconds'])
            and ex['physical']==report['physical'] and ex['physical']['terminal']==selection['physical']
            and set(ex['physical'])==set(ARMS) and len(set(ex['physical'].values()))==4
            and ex['checkpoint_sha256']==spec['checkpoint'] and ex['svd_fingerprint']==spec['custom_state'],
            'Independent gate, source, physical schedules or validation latency changed')
    return dict(output,physical=ex['physical'],validation_fid={a:s['fid'] for a,s in report['scores'].items()},
                validation_seconds=report['median_seconds'])


def routes(common_roles, static):
    require({'custom_unit','official'}<=set(common_roles),'Missing required shared native controls')
    require(common_roles['custom_unit']['gains']==common_roles['official']['gains']==list(panel.BASE),
            'Required common controls have nonunit gains')
    reused = dict(unit='custom_unit',official='official')
    if 'selected' in common_roles and common_roles['selected']['gains']==static:
        reused['static']='selected'
    return reused,[a for a in ARMS if a not in reused]


def donor_arm(rows,spec,root,kind,gains,receipt,ref_sha,src):
    folder = unified.arm_folder('flux',root,kind,gains)
    cfg = folder/'config.json'
    design = root/'design.json'
    expected = dict(model='flux',execution_kind='native',execution_system='nunchaku_fused_flux_v2',denoising_steps=4,
                    encoder_provenance=src['official']['encoder_provenance'],generation_batch_size=1,resolution=1024,
                    guidance=0.,max_sequence_length=256,gains=gains,control=kind,design_sha256=digest(design),sample_count=len(rows))
    physical = dict(native_base=spec['checkpoint'],groups_sha256=digest(panel.PARENT/kind/'group_map.json'),precision='nvfp4')
    if kind=='custom':
        physical['state_fingerprint']=spec['custom_state']
    score = read(folder/'fid.json')
    path = folder/'features.npz'
    require(receipt['gains']==gains and receipt['config']==unified.proof(cfg) and read(cfg)==expected
            and read(folder/'manifest.json')==rows and receipt['physical']==physical
            and read(design)['source']==src and digest(root/kind/'group_map.json')==physical['groups_sha256']
            and receipt['source']==unified.proof(folder/'fid.json') and score['control']==kind and score['gains']==gains
            and score['count']==len(rows) and score['ref_features_sha256']==ref_sha and score['fid']==receipt['fid']
            and receipt['feature_path']==str(path.relative_to(ROOT)) and score['features_sha256']==receipt['feature_sha256']
            and receipt['quality_receipts']==unified.proof(folder/'samples.jsonl'),'Incompatible final control or physical source')
    unified.quality_seconds(folder/'samples.jsonl',rows)
    bank = unified.sana.picture_features(path,rows,receipt['feature_sha256'],dict(spec['scorer'],config_sha256=digest(cfg)),
                                        [folder/'images'/(r['filename']+'.png') for r in rows])
    require(unified.array_hash(bank)==receipt['feature_array_sha256'] and bank.shape[0]==len(rows),'Control feature bytes changed')
    return bank


def donor_data(rows,timed,spec):
    done = DONOR/'completion.json'
    if not done.is_file():
        raise FileNotFoundError(f'Promoted. Awaiting compatible completed common FLUX controls at {done}')
    # The completed upstream evaluation binds the raw images, features and design for each role. Reopen
    # just the three eligible controls and recompute their FIDs jointly with the terminal arm below.
    report = read(done)
    oldspec = read(common.OUT/'protocol.json')
    decision, reported = unified.gate('flux',oldspec,timed)
    origins = unified.routed_controls('flux',reported)
    missing = [r for r in unified.CONTROLS['flux'] if origins[r]==DONOR]
    require(report['model']=='flux' and report['n']==len(rows) and report['steps']==spec['steps'] and report['resolution']==spec['resolution']
            and report['status']==('measured' if missing else 'inherited') and report['generated_roles']==missing
            and report['new_images']==len(rows)*len(missing) and report['selected_role']==decision['selected_role']
            and report['protocol_sha256']==unified.POLICY and report['implementation_sha256']==digest(DONOR/'implementation.json')
            and report['gate_sources']=={k:unified.proof(common.OUT/(k+'.json')) for k in ('protocol','selection','completion')}
            and set(report['roles'])==set(origins) and report['common_manifest_sha256']==spec['final_manifest_sha256']
            and report['ordered_ids_sha256']==row_hash([r['id'] for r in rows])
            and report['design']==unified.proof((DONOR if missing else common.OUT)/'design.json'),
            'Incomplete or changed common terminal controls')
    source = read(panel.PARENT/'design.json')['source']
    pngs = [Path(r['reference_image']) for r in rows]
    require(report['reference_images_sha256']==row_hash([digest(p) for p in pngs]),'Changed common real JPEG order or bytes')
    if 'selected' in report['roles']:
        require(report['roles']['selected']['gains']==decision['gains'], 'Reported all-step gains conflict with frozen common selection')
    reused,fresh = routes(report['roles'],spec['static'])
    selected_refs,banks,proof = {},{},{}
    for role,old in reused.items():
        root = origins[old]
        receipt = report['roles'][old]
        kind,gains = unified.role_info('flux',old,decision)
        expected = spec['static'] if role=='static' else list(panel.BASE)
        require(gains==expected and kind==('official' if role=='official' else 'custom')
                and receipt['source_study']==str(root.relative_to(ROOT)),'Common control uses different native gains, scope or model')
        if root not in selected_refs:
            unified.check_design('flux',root,rows,timed,oldspec,decision,missing)
            ref = unified.ref_path('flux',root)
            ref_sha = digest(ref)
            if root==common.OUT:
                require(read(root/'confirmation.json')['reference_sha256']==ref_sha,'Changed original real feature bank')
            real = unified.sana.picture_features(ref,rows,ref_sha,dict(spec['scorer'],source='real MJHQ'),pngs)
            ref_record = dict(path=str(ref.relative_to(ROOT)),sha256=ref_sha,array_sha256=unified.array_hash(real))
            require(ref_record['array_sha256']==report['reference_array_sha256'],'Common real feature bytes differ')
            if 'reference' in banks:
                require(np.array_equal(real,banks['reference']),'Inconsistent real features between control sources')
            else:
                banks['reference']=real
            selected_refs[root]=ref_record
        reference = selected_refs[root]
        require(receipt['reference']==reference,'Control references a different bank')
        banks[role]=donor_arm(rows,spec,root,kind,gains,receipt,reference['sha256'],source)
        proof[role]=dict(donor_role=old,source=receipt['source'],native=receipt['physical'],gains=gains,
                         config=receipt['config'],feature=unified.proof(ROOT/receipt['feature_path']),feature_array_sha256=receipt['feature_array_sha256'],
                         samples=receipt['quality_receipts'],reference=reference,fid=receipt['fid'])
    canonical = next(root for root in (common.OUT,DONOR) if root in origins.values())
    ref = unified.ref_path('flux',canonical)
    require(str(ref.relative_to(ROOT))==report['reference_feature_path'] and digest(ref)==report['reference_archive_sha256'],
            'Changed canonical common reference file')
    if canonical not in selected_refs:
        unified.check_design('flux',canonical,rows,timed,oldspec,decision,missing)
        real = unified.sana.picture_features(ref,rows,digest(ref),dict(spec['scorer'],source='real MJHQ'),pngs)
        require(np.array_equal(real,banks['reference']),'Canonical and inherited reference features differ')
    return banks,dict(donor=unified.proof(done),reused=reused,fresh=fresh,arms=proof,
                      reference=dict(path=report['reference_feature_path'],sha256=report['reference_archive_sha256'],array_sha256=report['reference_array_sha256']))


def attempt(folder,role,row,run):
    folder.mkdir(parents=True,exist_ok=True)
    index=len(list(folder.glob('*.json')))
    path=folder/(str(index)+'.json')
    require(not path.exists(),'Attempt index collision')
    info=dict(run=run,arm=role,id=row['id'],seed=row['seed'],attempt=index)
    save(path,dict(**info,status='started'),immutable=True)
    return path,info


def clock(rows,live,run):
    path=OUT/'latency.json'
    order=ordinary.timing_order(rows,ARMS)
    if not path.exists():
        require(live is not None,'Missing completed four-arm timing session')
        samples={a:[] for a in ARMS}
        for i,row in enumerate(rows):
            for a in order[row['id']]:
                kind='warmup' if i<3 else 'timed'
                marker,info=attempt(OUT/'attempts'/kind/a/row['filename'],a,row,run)
                ordinary.exclusive()
                live.activate(a)
                torch.cuda.synchronize()
                start=time.perf_counter()
                image=live.image(a,row)
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
                del image
                save(marker,dict(**info,status='completed',seconds=elapsed))
                if i>=3:
                    samples[a].append(dict(id=row['id'],seed=row['seed'],seconds=elapsed))
        save(path,dict(run=run,warmup=3,timed=10,order=order,samples=samples,
                       median_seconds={a:median(x['seconds'] for x in v) for a,v in samples.items()}),immutable=True)
    result=read(path)
    ordinary.validate_timing(result,ARMS,rows,run,order)
    return result['median_seconds']


def attempts(rows,timed,fresh,run):
    expected={'quality':[(a,r) for a in fresh for r in rows],
              'warmup':[(a,r) for a in ARMS for r in timed[:3]],'timed':[(a,r) for a in ARMS for r in timed[3:]]}
    counts,unknown,sums={},[],{}
    latency=read(OUT/'latency.json')
    kept={(a,row['id']):row['seconds'] for a,data in latency['samples'].items() for row in data}
    for k,calls in expected.items():
        completed=0
        hashes=[]
        expected_paths=set()
        for a,r in calls:
            folder=OUT/'attempts'/k/a/r['filename']
            paths=list(folder.glob('*.json'))
            good=0
            for i in range(len(paths)):
                p=folder/(str(i)+'.json')
                entry=read(p)
                require(entry['run']==run and entry['id']==r['id'] and entry['seed']==r['seed'] and entry['arm']==a
                        and entry['attempt']==i and entry['status'] in ('started','completed'), 'Unmatched generation attempt')
                hashes.append(digest(p))
                expected_paths.add(p)
                if entry['status']=='completed':
                    if k!='quality':
                        require(np.isfinite(entry['seconds']) and entry['seconds']>0, 'Invalid timing attempt')
                    good+=1
                else:
                    unknown.append(str(p.relative_to(OUT)))
            require(good>=1,'No completed attempt for a retained image or timed call')
            if k=='timed':
                require(entry['status']=='completed' and kept[a,r['id']]==entry['seconds'],'Timing summary differs from retained session')
            completed+=good
        require(expected_paths==set((OUT/'attempts'/k).rglob('*.json')),'Unexpected physical generation attempt')
        counts[k]=completed
        sums[k]=objhash(hashes)
    return dict(completed_attempts=counts,unresolved_attempts=unknown,attempt_receipts_sha256=sums)


def fresh_banks(rows,arms,run,scorer,live):
    folder = OUT/'ordinary'
    order = ordinary.orders(rows,arms,'flux-terminal/final5000')
    receipts = []
    for i,r in enumerate(rows,1):
        # A separate atomic receipt per arm permits resuming between the two fresh image calls.
        for a in order[r['id']]:
            arm_dir=folder/'quality'/a
            sealed=(arm_dir/'rows'/(r['filename']+'.json')).is_file()
            if sealed:
                receipts.append(ordinary.row_images(arm_dir,r,[a],run,None))
            else:
                require(live is not None,'Missing archived final PNG or receipt')
                path,info=attempt(OUT/'attempts'/'quality'/a/r['filename'],a,r,run)
                receipts.append(ordinary.row_images(arm_dir,r,[a],run,live))
                save(path,dict(**info,status='completed'))
            # An interruption may follow the durable PNG receipt but precede the attempt completion.
            if sealed and live is not None:
                last_folder=OUT/'attempts'/'quality'/a/r['filename']
                path=last_folder/(str(len(list(last_folder.glob('*.json')))-1)+'.json')
                entry=read(path)
                if entry['status']=='started':
                    require(entry['run']==run and entry['id']==r['id'] and entry['seed']==r['seed'] and entry['arm']==a,
                            'Cannot associate recovered PNG with last attempt')
                    save(path,dict(entry,status='completed'))
        if live is not None and i%100==0:
            print(f'FLUX terminal FID5000 {i}/{len(rows)}',flush=True)
    summed = objhash(receipts)
    banks,proof = {},{}
    for arm in arms:
        pngs = [folder/'quality'/arm/'images'/arm/(r['filename']+'.png') for r in rows]
        path = folder/'features'/(arm+'.npz')
        metadata = dict(run=run,source=arm,ordered_receipts_sha256=summed)
        if not path.is_file() and live is not None:
            with ordinary.score_precision():
                ordinary.cache_features(path,live.custom.evaluator,rows,pngs,scorer,metadata)
        sha = digest(path)
        banks[arm],actual = read_feature(path,rows,sha,dict(scorer,**metadata,image_hashes=[digest(p) for p in pngs]))
        proof[arm]=dict(feature=unified.proof(path),array_sha256=unified.array_hash(banks[arm]),pngs_sha256=objhash(actual['image_hashes']))
    return banks,dict(features=proof,ordered_receipts_sha256=summed,order_sha256=objhash(order))


def estimates(banks,real,labels):
    require(set(banks)==set(ARMS) and Counter(labels.tolist())=={j:len(labels)//10 for j in range(10)}
            and len(real)==len(labels) and all(x.shape==real.shape for x in banks.values()),'Unpaired feature banks or delete groups')
    fits = [gaussian_scores(banks,real,i) for i in (slice(None),*(labels!=j for j in range(10)))]
    contrasts={}
    for a in ('static','unit','official'):
        full,*drops = [s['terminal']['fid']-s[a]['fid'] for s in fits]
        d = np.array(drops)
        se = float(np.sqrt(.9*np.square(d-d.mean()).sum()))
        h = float(t.ppf(.975,9)*se)
        contrasts['terminal_minus_'+a]=dict(candidate='terminal',control=a,delta=full,delete_group_deltas=drops,
                                             se=se,approximate_t95=[full-h,full+h])
    return dict(scores=fits[0],deleted_scores=fits[1:],contrasts=contrasts)


def measure(rows,timed,spec,decision,replay):
    if replay:
        require(all((OUT/p).is_file() for p in ('execution.json','source_route.json','confirmation.json','latency.json')),
                'Missing archived final evidence')
    banks,route = donor_data(rows,timed,spec)
    require(complete_references(rows)==spec['reference_archive'], 'Ground-truth JPEG or MJHQ archive changed')
    selection = digest(OUT/'selection.json')
    save(OUT/'source_route.json',dict(**route,selection_sha256=selection),immutable=True)
    fresh = route['fresh']
    live = None
    if not replay:
        ordinary.exclusive()
        require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name(), 'Requires RTX 5090')
        torch.backends.cuda.matmul.allow_tf32=spec['generation_tf32']['matmul']
        torch.backends.cudnn.allow_tf32=spec['generation_tf32']['cudnn']
        ordinary.encode_manifest('flux',rows+timed)
        # Use exactly the FID400 deployments while retaining their group-map receipts within this study.
        with patch.object(confirm,'OUT',OUT/'ordinary'):
            live = confirm.Deployments(decision['selected'],decision['static'])
        require(live.physical==decision['physical'],'Final deployed weights or timestep assignment differ from FID400')
        gpu = torch.cuda.get_device_name()
    else:
        gpu = read(OUT/'execution.json')['gpu']
    require('5090' in gpu and all(digest(OUT/'ordinary'/kind/'group_map.json')==digest(panel.PARENT/kind/'group_map.json')
                                  for kind in ('custom','official')), 'Different accelerator or native group layout')
    design = read(panel.PARENT/'design.json')
    ex = dict(selection_sha256=selection,implementation_sha256=digest(OUT/'implementation.json'),protocol_sha256=digest(OUT/'protocol.json'),
              source_route_sha256=digest(OUT/'source_route.json'),ordered_rows_sha256=objhash(rows),timing_rows_sha256=objhash(timed),
              embeddings_sha256=unified.embedding_hash('flux',rows+timed),physical=decision['physical'],gpu=gpu,capability=[12,0],
              generation_tf32=spec['generation_tf32'],checkpoint_sha256=spec['checkpoint'],custom_state=spec['custom_state'],
              model_files=design['base_component_hashes'],feature_policy=spec['scorer'])
    save(OUT/'execution.json',ex,immutable=True)
    run = digest(OUT/'execution.json')
    generated,proof = fresh_banks(rows,fresh,run,spec['scorer'],live)
    banks.update(generated)
    real = banks.pop('reference')
    times = clock(timed,live,run)
    values = estimates(banks,real,groups(rows))
    for a in route['reused']:
        require(abs(values['scores'][a]['fid']-route['arms'][a]['fid'])<=1e-7,'Inherited feature-space FID differs from common control')
    hashes={a:p['feature']['sha256'] for a,p in (route['arms']|proof['features']).items()}
    work=dict(new_quality_images=len(rows)*len(fresh),reused_quality_images=len(rows)*len(route['reused']),
              unique_quality_rows=len(rows),new_quality_images_by_role={a:len(rows) if a in fresh else 0 for a in ARMS},
              new_timing_calls=len(timed)*len(ARMS),fresh_warmup_calls=3*len(ARMS),fresh_timed_calls=10*len(ARMS),**attempts(rows,timed,fresh,run))
    report = dict(n=len(rows),run=run,roles=ARMS,selected=decision['selected'],static=decision['static'],physical=decision['physical'],
                  final_manifest_sha256=spec['final_manifest_sha256'],source_route_sha256=ex['source_route_sha256'],
                  selection_sha256=selection,groups_sha256=spec['groups_sha256'],reused=route['reused'],fresh=fresh,
                  fresh_proofs=proof,feature_sha256=dict(hashes,reference=route['reference']['sha256']),work=work,median_seconds=times,
                  latency_ratios={a:times['terminal']/times[a] for a in ('unit','static','official')},latency_sha256=digest(OUT/'latency.json'),**values)
    if replay:
        verify_values(read(OUT/'confirmation.json'),report)
    else:
        save(OUT/'confirmation.json',report,immutable=True)
    return work


def execute(stage):
    rows,timed,spec = register()
    bind(spec)
    if stage=='prepare':
        return
    if stage=='verify':
        require((OUT/'completion.json').is_file() and (OUT/'selection.json').is_file(),'Missing final decision or outcome')
    decision = freeze(spec)
    save(OUT/'selection.json',decision,immutable=True)
    end = dict(status='not_advanced',advance=decision['advance'],n=0,protocol_sha256=digest(OUT/'protocol.json'),
               implementation_sha256=digest(OUT/'implementation.json'),selection_sha256=digest(OUT/'selection.json'),
               new_quality_images=0,reused_quality_images=0,new_timing_calls=0)
    if decision['advance']:
        if stage=='gate':
            print('Promoted. Common controls and ordinary final execution required.',flush=True)
            return
        work = measure(rows,timed,spec,decision,stage=='verify' or (OUT/'confirmation.json').is_file())
        end.update(status='measured',n=len(rows),run=digest(OUT/'execution.json'),confirmation_sha256=digest(OUT/'confirmation.json'),
                   latency_sha256=digest(OUT/'latency.json'),**{k:work[k] for k in ('new_quality_images','reused_quality_images','new_timing_calls')})
    else:
        require(not any((OUT/p).exists() for p in ('ordinary','attempts','source_route.json','execution.json','latency.json','confirmation.json')),
                'Final work conflicts with closed gate')
    save(OUT/'completion.json',end,immutable=True)
    print(end['status'],end['n'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','gate','run','verify'))
    stage=parser.parse_args().stage
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(stage)
