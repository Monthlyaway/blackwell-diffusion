"""Evaluate the gated SANA depth FID winner against its initialization and SVD32 on MJHQ5000."""
import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

import sana_centered_key_final5000 as donor
import sana_depth_confirm as confirm
import sana_depth_panel as panel
import sana_depth_weights as weights
import sana_masked_kv_final5000 as masked
from audit_next_round_data import lexical

study, ordinary = masked.study, masked.ordinary
read, digest, record, require = masked.read, masked.digest, masked.record, masked.require
ROOT, OUT = masked.ROOT, panel.OUT.parent/'depth_final5000_v1'
ROLES = ('baseline','anchor','selected')


def register():
    fit, line, validation, design = panel.load_panels()
    rows = masked.final_rows()
    for field, key in [('id',str),('prompt',lexical)]:
        require(not {key(r[field]) for r in rows}.intersection(key(r[field]) for r in fit+line+validation),
                'Final panel overlaps the depth optimization or independent confirmation')
    source = read(masked.OUT/'protocol.json')
    holdout = read(panel.OUT/'confirmation_protocol.json')
    groups = study.groups(rows)
    require(len(rows)==source['n']==5000 and source['model']==design['model']=='SANA-1.6B'
            and digest(masked.MANIFEST)==design['final_manifest']==source['final_manifest_sha256']
            and source['ordered_rows_sha256']==study.objhash(rows) and source['assignments_sha256']==study.objhash(groups.tolist())
            and holdout['scorer']==source['scorer']==study.policy() and source['archive_sha256']==design['reference_archive']
            and holdout['source_config_sha256']==source['source_config_sha256']==design['source_selection']
            and source['deployment']==dict(steps=20,resolution=1024,guidance=4.5,batch_size=1,native_projections=200,rank=32)
            and all(sorted(Counter(r['category'] for r,g in zip(rows,groups,strict=True) if g==i).values())==[50]*10 for i in range(10)),
            'Incompatible final panel, scorer, model, deployment, or paired groups')
    spec = {k:source[k] for k in ('n','model','deployment','final_manifest_sha256','ordered_rows_sha256','assignments_sha256',
                                  'scorer','archive_sha256','source_config_sha256','native_assets','packages','timing','uncertainty')}
    spec.update(design_sha256=digest(panel.OUT/'design.json'),confirmation_protocol_sha256=digest(panel.OUT/'confirmation_protocol.json'),
                masked_final_protocol_sha256=digest(masked.OUT/'protocol.json'),role_order=list(ROLES),gate=design['confirm'],
                contrasts=['selected_minus_baseline','selected_minus_anchor'],
                controls='Compare the frozen global FID160 winner with SVD32 and its FID400-chosen initialization. Identical physical checkpoints share all images and timing calls.',
                reuse='Reuse completed ordinary masked-K/V MJHQ5000 arms by exact packed identity, model and package versions, ordered rows/seeds, embeddings, references, PNG and clean-feature provenance. Render every unmatched physical arm, freeze source assignments before rendering, and retime all distinct arms in this experiment.',
                primary='Paired ordinary FID5000 of the frozen selected checkpoint minus SVD32 on the common rows. Also report selected minus initialization; never choose a winner on these 5000 rows.')
    path = OUT/'protocol.json'
    if not path.exists():
        require(not any((panel.OUT/f).exists() for f in ('fit_selection.json','line_selection.json','confirmation.json'))
                and not any((OUT/f).exists() for f in ('selection.json','ordinary','source_route.json','execution.json','completion.json')),
                'Register the final protocol before depth FID selection')
    record(path,spec,immutable=True)
    return rows,spec


def bind(spec):
    impl = read(masked.PARENT/'fid_implementation.json')
    search = read(panel.OUT/'search_implementation.json')
    holdout = read(panel.OUT/'confirmation_protocol.json')
    source = read(masked.OUT/'protocol.json')
    native = read(study.CONFIG)
    masked_binding = dict(protocol_sha256=spec['masked_final_protocol_sha256'],implementation_sha256=digest(masked.PARENT/'fid_implementation.json'),
                          weights_sha256=digest(masked.PARENT/'proposals.safetensors'),calibration_sha256=digest(masked.PARENT/'calibration_receipt.json'),
                          state_fingerprint=impl['state_fingerprint'],physical_sha256=impl['physical_sha256'])
    require(read(masked.OUT/'implementation.json')==masked_binding, 'Masked donor candidate bank is not the same native model')
    require(all(version(k)==v for k,v in spec['packages'].items()), 'Run the ordinary final with the registered deployment packages')
    require(holdout['state_fingerprint']==impl['state_fingerprint']==native['state_fingerprint']==study.state_fingerprint(ROOT/native['state_dir'])
            and search['parent_implementation']==holdout['parent_implementation_sha256']==digest(masked.PARENT/'fid_implementation.json')
            and source['source_config_sha256']==impl['source_config_sha256']==digest(study.CONFIG)
            and source['native_assets']==impl['model_files_sha256']
            and all(digest(ROOT/'artifacts/models/sana'/k)==v for k,v in spec['native_assets'].items())
            and all(digest(ROOT/'src/blackwell_quant'/k)==v for k,v in native['runtime_sha256'].items())
            and all(digest(ROOT/k)==v for receipt,key in ((source,'sources'),(impl,'sources'),(search,'sources'),(holdout,'source_sha256'))
                    for k,v in receipt[key].items()), 'Native state, implementation, SANA assets or ordinary measurement changed')
    files = [Path(__file__),Path(donor.__file__),Path(confirm.__file__),Path(weights.__file__),
             Path(__file__).with_name('search_gains.py'),Path(__file__).with_name('sana_depth_search.py')]
    proof = dict(protocol_sha256=digest(OUT/'protocol.json'),design_sha256=spec['design_sha256'],
                 masked_final_implementation_sha256=digest(masked.OUT/'implementation.json'),
                 search_implementation_sha256=digest(panel.OUT/'search_implementation.json'), state_fingerprint=impl['state_fingerprint'],
                 sources={str(p.resolve().relative_to(ROOT)):digest(p) for p in files})
    path = OUT/'implementation.json'
    if not path.exists():
        require(not (OUT/'execution.json').exists(), 'Bind the implementation before final generation')
    record(path,proof,immutable=True)


def physical_arms(identities):
    require(set(identities)==set(ROLES), 'Broken final role set')
    seen = {}
    aliases = {r:seen.setdefault(identities[r],r) for r in ROLES}
    return aliases,list(seen.values())


def freeze():
    confirm.execute('verify')
    folder = panel.OUT
    end = read(folder/'completion.json')
    assignment, result = read(folder/'confirmation_assignment.json'),read(folder/'confirmation.json')
    identities = {r:assignment['physical'][r] for r in ROLES}
    points = {r:assignment['points'][r] for r in ROLES}
    aliases, arms = physical_arms(identities)
    eligible = confirm.advance(assignment['roles'],assignment['physical'],result['scores'],result['median_seconds'])
    sums = {k:digest(folder/f) for k,f in [('selection_sha256','line_selection.json'),('confirmation_sha256','confirmation.json'),
            ('assignment_sha256','confirmation_assignment.json'),('run','confirm400/execution.json'),('latency_sha256','confirm400/latency.json')]}
    require(end==dict(status='measured',n=400,advance=eligible,**sums) and result['advance']==eligible
            and assignment['line_selection_sha256']==sums['selection_sha256'] and assignment['physical']==result['physical']
            and assignment['roles']==result['roles'] and assignment['points']==result['points']
            and assignment['confirmation_protocol_sha256']==digest(folder/'confirmation_protocol.json')
            and result['selected']==assignment['logical_winners']['selected'], 'Depth final gate or physical winner changed')
    return dict(advance=eligible,logical_winner=result['selected'],roles=aliases,physical_arms=arms,physical=identities,points=points,
                validation_fid={r:result['scores'][assignment['roles'][r]]['fid'] for r in ROLES},
                validation_median_seconds={r:result['median_seconds'][assignment['roles'][r]] for r in ROLES},
                validation_receipts=end,validation_completion_sha256=digest(folder/'completion.json'),
                implementation_sha256=digest(OUT/'implementation.json'))


def donor_data(rows,spec,evidence):
    parent = read(masked.PARENT/'selection.json')
    physical = read(masked.PARENT/'fid_implementation.json')['physical_sha256']
    decision = dict(parent_role=parent['winner'],parent_gains=parent['gains'],
                    parent_fid128_sha256=digest(masked.PARENT/'selection.json'),parent_fid400_sha256=digest(masked.PARENT/'confirmation.json'),
                    roles=dict(baseline=physical[masked.BASE],parent=physical[parent['winner']]))
    return donor.donor_data(rows,spec,decision,evidence)


def routes(arms,physical,donor_physical):
    lookup = {sha:a for a,sha in donor_physical.items()}
    require(len(lookup)==len(donor_physical) and len({physical[a] for a in arms})==len(arms),
            'Duplicate physical checkpoint in candidate arms or donor')
    reused = {a:lookup[physical[a]] for a in arms if physical[a] in lookup}
    return reused, [a for a in arms if a not in reused]


def source_route(rows,spec,decision,evidence,replay):
    path = OUT/'source_route.json'
    sealed = read(path) if path.is_file() else None
    require(not replay or sealed is not None, 'Missing original final image-source assignment')
    arms, physical = decision['physical_arms'],decision['physical']
    banks, proof = {},None
    if sealed is None:
        reason = 'No completed masked K/V final at routing time'
        if (masked.OUT/'completion.json').is_file():
            try:
                banks,proof = donor_data(rows,spec,evidence)
                reason = 'Verified ordinary masked K/V final'
            except (ValueError,OSError,KeyError,EOFError) as error:
                reason = 'Incompatible masked K/V final: '+str(error)
    else:
        reason = sealed['reason']
        if sealed['donor'] is not None:
            banks,proof = donor_data(rows,spec,evidence)
    reused,fresh = routes(arms,physical,{} if proof is None else proof['physical'])
    route = dict(selection_sha256=digest(OUT/'selection.json'),reason=reason,donor=proof,reused=reused,fresh=fresh)
    record(path,route,immutable=True)
    if reused:
        return {a:banks[old] for a,old in reused.items()}|{'reference':banks['reference']},route
    return {},route


def fresh_banks(rows,arms,scorer,run,deployment):
    folder = OUT/'ordinary'
    order = ordinary.orders(rows,arms,'sana-depth/final5000')
    receipts = []
    for i,row in enumerate(rows,1):
        archived = (folder/'rows'/(row['filename']+'.json')).is_file()
        receipts.append(ordinary.row_images(folder,row,order[row['id']],run,None if archived else deployment))
        if i%100==0:
            print(f'SANA depth ordinary FID5000 {i}/{len(rows)}',flush=True)
    receipt_sha = study.objhash(receipts)
    banks, hashes = {},{}
    evaluator = None
    for arm in ['reference',*arms]:
        files = [Path(r['reference_image']) if arm=='reference' else folder/'images'/arm/(r['filename']+'.png') for r in rows]
        path = folder/'features'/(arm+'.npz')
        meta = dict(run=run,source=arm,ordered_receipts_sha256=receipt_sha)
        if not path.exists() and deployment is not None:
            if evaluator is None:
                evaluator = ordinary.ImageEvaluator(device='cuda',batch_size=8)
            with ordinary.score_precision():
                ordinary.cache_features(path,evaluator,rows,files,scorer,meta)
        hashes[arm]=digest(path)
        banks[arm],_ = masked.read_feature(path,rows,hashes[arm],dict(scorer,**meta,image_hashes=[digest(p) for p in files]))
        require(banks[arm].shape==(len(rows),2048) and banks[arm].dtype==np.float32 and np.isfinite(banks[arm]).all(),
                'Invalid ordinary Clean-FID features')
    return banks,dict(feature_sha256=hashes,ordered_receipts_sha256=receipt_sha,order_sha256=study.objhash(order))


def estimates(banks,real,groups,roles):
    require(set(roles)==set(ROLES) and set(banks)==set(roles.values()) and len(banks) in (2,3)
            and roles['selected'] not in {roles['baseline'],roles['anchor']}
            and real.ndim==2 and len(groups)==len(real) and np.isfinite(real).all()
            and Counter(groups.tolist())=={j:len(groups)//10 for j in range(10)}
            and all(v.shape==real.shape and np.isfinite(v).all() for v in banks.values()), 'Invalid paired feature banks or groups')
    fits = [masked.gaussian_scores(banks,real,ix) for ix in [slice(None),*(groups!=j for j in range(10))]]
    contrasts = {}
    for role in ('baseline','anchor'):
        deltas = [s[roles['selected']]['fid']-s[roles[role]]['fid'] for s in fits]
        d = np.array(deltas[1:])
        se = float(np.sqrt(.9*np.square(d-d.mean()).sum()))
        half_width = float(masked.t.ppf(.975,9)*se)
        contrasts['selected_minus_'+role]=dict(delta=deltas[0],delete_group_deltas=deltas[1:],se=se,
                                               approximate_t95=[deltas[0]-half_width,deltas[0]+half_width])
    return dict(scores=fits[0],deleted_scores=fits[1:],contrasts=contrasts)


def measure(rows,spec,decision,replay):
    require(masked.complete_references(rows)==spec['archive_sha256'], 'Common final reference bytes or archive changed')
    if replay:
        require(all((OUT/f).is_file() for f in ('execution.json','confirmation.json','latency.json','source_route.json')),
                'Missing ordinary final evidence')
        gpu = read(OUT/'execution.json')['gpu']
    else:
        require(torch.cuda.get_device_capability()==(12,0), 'Expected single SM120')
        study.exclusive()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=True
        study.encode_manifest('sana',rows)
        gpu = torch.cuda.get_device_name()
    require('5090' in gpu, 'Expected RTX 5090')
    evidence = dict(gpu=gpu,embeddings_sha256=masked.embedding_hash(rows),
                    references_sha256=study.objhash([digest(Path(r['reference_image'])) for r in rows]))
    reused,route = source_route(rows,spec,decision,evidence,replay)
    roles,arms,fresh = decision['roles'],decision['physical_arms'],route['fresh']
    packed = {a:decision['physical'][a] for a in arms}
    deployment = None
    if not replay:
        deployment = weights.DepthDeployment(None,{a:decision['points'][a] for a in arms},stable=False)
        require(not deployment.stable and deployment.physical==packed,'Ordinary deployment physical identity differs from validation')
    ex = dict(**evidence,protocol_sha256=digest(OUT/'protocol.json'),implementation_sha256=digest(OUT/'implementation.json'),
              selection_sha256=digest(OUT/'selection.json'),source_route_sha256=digest(OUT/'source_route.json'),roles=roles,physical=packed,
              arms=arms,fresh=fresh,stable=False,matmul_tf32=False,cudnn_tf32=True)
    record(OUT/'execution.json',ex,immutable=True)
    run = digest(OUT/'execution.json')
    generated,proof = fresh_banks(rows,fresh,spec['scorer'],run,deployment) if fresh else ({},{})
    if generated and reused:
        require(np.array_equal(generated['reference'],reused['reference']), 'Donor and fresh reference Inception matrices differ')
    banks = {**reused,**generated}
    real = banks.pop('reference')
    seconds = ordinary.benchmark(OUT,deployment,rows,arms,run)
    summary = estimates(banks,real,study.groups(rows),roles)
    hashes = dict(proof.get('feature_sha256',{}))
    if reused:
        source_hashes = route['donor']['feature_sha256']
        hashes.update({a:source_hashes[old] for a,old in route['reused'].items()})
        hashes.setdefault('reference',source_hashes['reference'])
    result = dict(n=len(rows),run=run,roles=roles,physical=packed,points=decision['points'],logical_winner=decision['logical_winner'],
                  selection_sha256=ex['selection_sha256'],final_manifest_sha256=spec['final_manifest_sha256'],
                  source_route_sha256=ex['source_route_sha256'],fresh=proof,feature_sha256=hashes,median_seconds=seconds,
                  latency_ratio=seconds[roles['selected']]/seconds[roles['baseline']],latency_sha256=digest(OUT/'latency.json'),**summary)
    if replay:
        old = read(OUT/'confirmation.json')
        require(set(old)==set(result) and all(old[k]==v for k,v in result.items() if k not in summary),'Changed final lineage or timing')
        confirm.verify_numbers(summary,{k:old[k] for k in summary})
    else:
        record(OUT/'confirmation.json',result,immutable=True)


def run(stage):
    rows,spec=register()
    bind(spec)
    if stage=='prepare':
        return
    if stage=='verify':
        require((OUT/'selection.json').is_file() and (OUT/'completion.json').is_file(),'Missing final decision or completion')
    decision=freeze()
    record(OUT/'selection.json',decision,immutable=True)
    end=dict(status='not_advanced',n=0,selection_sha256=digest(OUT/'selection.json'),protocol_sha256=digest(OUT/'protocol.json'))
    if decision['advance']:
        measure(rows,spec,decision,stage=='verify' or (OUT/'confirmation.json').exists())
        end.update(status='measured',n=len(rows),run=digest(OUT/'execution.json'),confirmation_sha256=digest(OUT/'confirmation.json'),
                   latency_sha256=digest(OUT/'latency.json'))
    else:
        require(not any((OUT/f).exists() for f in ('source_route.json','ordinary','execution.json','confirmation.json','latency.json')),
                'Final artifacts conflict with closed FID400 gate')
    record(OUT/'completion.json',end,immutable=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','run','verify'))
    stage=parser.parse_args().stage
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(stage)
