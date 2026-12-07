"""Evaluate the gated SANA centered-key selection on the common native MJHQ5000."""
import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

import sana_centered_key_fid as centered
import sana_centered_key_fit as fit
import sana_masked_kv_final5000 as masked
from sana_masked_kv_deploy import packed_hash

study, ordinary = masked.study, masked.ordinary
read, digest, record, require = masked.read, masked.digest, masked.record, masked.require
ROOT = masked.ROOT
OUT = centered.OUT.parent / 'centered_key_final5000_v1'


def register():
    parent = read(masked.OUT / 'protocol.json')
    experiment = read(centered.OUT / 'fid_protocol.json')
    rows = masked.final_rows()
    labels = study.groups(rows)
    require(parent['n'] == len(rows) == 5000 and parent['final_manifest_sha256'] == digest(masked.MANIFEST)
            and parent['assignments_sha256'] == study.objhash(labels.tolist())
            and parent['ordered_rows_sha256'] == study.objhash(rows)
            and parent['scorer'] == study.policy(), 'Different common final panel, scorer or omissions')
    require(all(sorted(Counter(r['category'] for r, g in zip(rows, labels, strict=True) if g == j).values()) == [50]*10
                for j in range(10)), 'Unbalanced omitted group')
    require(experiment['parent_design_sha256'] == parent['design_sha256']
            and experiment['centered_archive_sha256'] == digest(fit.ARCHIVE)
            and experiment['centered_fit_sha256'] == digest(fit.RECEIPT), 'Different frozen candidate bank')
    spec = dict(n=len(rows), model=parent['model'], masked_final_protocol_sha256=digest(masked.OUT / 'protocol.json'),
                centered_protocol_sha256=digest(centered.OUT / 'fid_protocol.json'), final_manifest_sha256=parent['final_manifest_sha256'],
                assignments_sha256=parent['assignments_sha256'], ordered_rows_sha256=parent['ordered_rows_sha256'],
                scorer=parent['scorer'], archive_sha256=parent['archive_sha256'], deployment=parent['deployment'],
                gate=experiment['gate'], primary='Centered FID128 winner minus SVD32 baseline, paired common FID5000.',
                controls='Reuse baseline and parent winner only from a completed masked K/V final on these exact rows, seeds, references, physical weights, native execution, and clean features. Otherwise render the baseline and centered winner fresh. The optional parent contrast never triggers extra final images.',
                timing='Fresh interleaved matched batch-one calls for baseline and centered winner, plus the parent only when its final features were reused. Three warm-ups and ten timed calls per physical arm.',
                uncertainty=parent['uncertainty'], inherited_packages=parent['packages'], inherited_native_assets=parent['native_assets'])
    path = OUT / 'protocol.json'
    if not path.exists():
        require(not any(p.exists() for p in (centered.PARENT / 'selection.json', centered.OUT / 'selection.json',
                                             OUT / 'selection.json', OUT / 'completion.json')),
                'Register the centered final before either FID128 winner is known')
    record(path, spec, immutable=True)
    return rows, spec


def bind(spec):
    search, confirm, design = masked.load_panels()
    impl = read(centered.PARENT / 'fid_implementation.json')
    contract = read(centered.OUT / 'fid_protocol.json')
    cfg = read(study.CONFIG)
    assets = ROOT / 'artifacts/models/sana'
    packages = spec['inherited_packages']
    require(all(version(k) == v for k, v in packages.items()) and all(digest(assets / k) == v for k,v in spec['inherited_native_assets'].items())
            and all(digest(ROOT / k) == v for k, v in impl['sources'].items())
            and all(digest(Path(centered.__file__).parent / k) == v for k,v in contract['sources'].items())
            and impl['source_config_sha256'] == digest(study.CONFIG) and all(digest(ROOT / 'src/blackwell_quant' / k) == v for k,v in cfg['runtime_sha256'].items())
            and cfg['state_fingerprint'] == impl['state_fingerprint'] == study.state_fingerprint(ROOT / cfg['state_dir'])
            and impl['scorer'] == spec['scorer'] and impl['reference_hashes'] == design['reference_hashes'],
            'Native deployment, measurements, package versions or source files changed')
    parent_bank = fit.parent.load_proposals()
    centered_bank = fit.load_proposals()
    actual = {study.label(p):packed_hash(parent_bank,*p) for p in study.GRID}
    centered_actual = {study.label((k,v)):packed_hash(centered_bank,k,v) for k in centered.K_VALUES for v in centered.V_VALUES}
    require(impl['physical_sha256'] == actual and contract['centered_physical_sha256'] == centered_actual
            and contract['parent_implementation_sha256'] == digest(centered.PARENT / 'fid_implementation.json'),
            'Frozen K/V packed bytes or parent search implementation changed')
    files = [Path(__file__), Path(centered.__file__), Path(fit.__file__), Path(masked.__file__), Path(ordinary.__file__),
             Path(__file__).with_name('pixart_kv_final5000.py'), Path(__file__).with_name('compare_flux_supervisors.py')]
    proof = dict(protocol_sha256=digest(OUT/'protocol.json'), centered_study_sha256=digest(centered.OUT/'fid_protocol.json'),
                 parent_study_sha256=digest(centered.PARENT/'fid_implementation.json'), parent_final_sha256=digest(masked.OUT/'implementation.json'),
                 masked_protocol_sha256=digest(masked.OUT/'protocol.json'), native_state=impl['state_fingerprint'],
                 baseline_physical=actual[masked.BASE], centered_physical=centered_actual,
                 sources={str(p.resolve().relative_to(ROOT)):digest(p) for p in files})
    record(OUT/'implementation.json',proof,immutable=True)
    return search, confirm, parent_bank, centered_bank, impl, contract


def promotion(selected, ids, scores, times):
    return masked.gate(ids[selected] not in {ids['baseline'], ids['parent']}, scores[selected]['fid'],
                       scores['baseline']['fid'], times[selected], times['baseline'])


def check_contrast(actual, archived):
    if isinstance(actual, dict):
        require(isinstance(archived, dict) and set(actual) == set(archived), 'Different paired contrast fields')
        for key, value in actual.items():
            check_contrast(value, archived[key])
    elif isinstance(actual, (list,tuple)) and actual and isinstance(actual[0],dict):
        require(len(actual) == len(archived), 'Different omitted-group count')
        for a, b in zip(actual,archived,strict=True):
            check_contrast(a,b)
    else:
        require(np.allclose(actual,archived,atol=1e-7,rtol=1e-10), 'Paired FID contrast differs')


def freeze(search, confirm, impl, contract):
    selection = read(centered.OUT/'selection.json')
    result = read(centered.OUT/'confirmation.json')
    end = read(centered.OUT/'completion.json')
    upstream, known, _, proofs, reference, prior = centered.parent_search(search,impl)
    require(prior['embeddings_sha256'] == masked.embedding_hash(search), 'Changed parent search embeddings')
    points, ids = centered.role_points(upstream,contract)
    new = centered.new_arms(centered.ROLES,ids,known)
    assignment = read(centered.OUT/'search_assignment.json')
    parent_sha = digest(centered.PARENT/'selection.json')
    protocol_sha = digest(centered.OUT/'fid_protocol.json')
    require(assignment == dict(protocol_sha256=protocol_sha,parent_selection_sha256=parent_sha,
            points={k:[name,list(p)] for k,(name,p) in points.items()},physical=ids,new_arms=new,
            parent_features={sha:p for sha,p in proofs.items() if sha in ids.values()}), 'Changed centered FID128 assignment')
    if new:
        folder = centered.OUT/'search128'
        ex, banks, report = centered.execution(folder,'search',search,impl,protocol_sha,ids)
        require(ex['arms']==new and ex['assignment_sha256']==digest(centered.OUT/'search_assignment.json')
                and all(ex[k]==v for k,v in prior.items()), 'Incorrect centered search data or native execution')
        ref = centered.retain(known,{},proofs,folder,ex['physical'],banks,report)
        require(np.array_equal(reference,ref), 'Unpaired centered search reference')
    selected = centered.choose(ids,known)
    require(selection['n']==len(search)==128 and selection['winner']==selected and selection['weights_sha256']==ids[selected]
            and selection['protocol_sha256']==protocol_sha and selection['parent_selection_sha256']==parent_sha
            and selection['assignment_sha256']==digest(centered.OUT/'search_assignment.json')
            and selection['roles']==ids and selection['features']=={a:proofs[ids[a]] for a in centered.ROLES}
            and masked.close_scores(selection['scores'],{a:known[ids[a]] for a in centered.ROLES})
            and selection['gains']==list(points[selected][1]) and selection['new_images']==len(new)*len(search),
            'Centered FID128 decision differs from scored physical features')
    ids = dict(ids,baseline=impl['physical_sha256'][masked.BASE])
    points['baseline'] = ('parent',study.BASE)
    roles = list(dict.fromkeys(('baseline','parent',selected)))
    unique = centered.new_arms(roles,ids,set())
    p = centered.PARENT
    parent_end = read(p/'completion.json')
    parent_report = read(p/'confirmation.json')
    require(parent_end['status']=='measured' and parent_end['n']==len(confirm)==400
            and parent_end['selection_sha256']==parent_sha and parent_end['confirmation_sha256']==digest(p/'confirmation.json'),
            'Parent confirmation is incomplete')
    folder = p/'confirm400'
    ex, banks, measured = centered.execution(folder,'confirm',confirm,impl,digest(p/'fid_implementation.json'),impl['physical_sha256'])
    centered.matches(measured,parent_report)
    require(parent_report['selection_sha256']==ex['selection_sha256']==parent_sha
            and ex['arms']==list(dict.fromkeys((masked.BASE,upstream['winner'])))
            and ex['physical'][parent_report['roles']['selected']]==ids['parent']
            and ex['physical'][parent_report['roles']['baseline']]==ids['baseline'], 'Mismatched FID400 control weights')
    scores, features, refs = {},{},{}
    real = centered.retain(scores,features,refs,folder,ex['physical'],banks,measured)
    prior = {k:ex[k] for k in ('gpu','references_sha256','embeddings_sha256')}
    require(prior['embeddings_sha256']==masked.embedding_hash(confirm), 'Changed confirmation embeddings')
    selsum = digest(centered.OUT/'selection.json')
    binding = dict(prior,implementation_sha256=protocol_sha,selection_sha256=selsum,parent_confirmation_sha256=parent_end['confirmation_sha256'])
    new = centered.new_arms(roles,ids,scores)
    if new:
        folder = centered.OUT/'confirm400'
        ex,banks,measured = centered.execution(folder,'confirm',confirm,impl,protocol_sha,ids)
        require(ex['arms']==new and all(ex[k]==v for k,v in binding.items()), 'Unmatched centered confirmation')
        second = centered.retain(scores,features,refs,folder,ex['physical'],banks,measured)
        require(np.array_equal(second,real), 'Different confirmation reference')
    clock = centered.OUT/'timing'
    timing = read(clock/'latency.json')
    require(read(clock/'execution.json')==dict(binding,arms=unique,physical={a:ids[a] for a in unique}),
            'Centered timing measured a different checkpoint or source')
    masked.validate_timing(timing,unique,confirm,digest(clock/'execution.json'),masked.timing_order(confirm,unique))
    by_id = {ids[a]:timing['median_seconds'][a] for a in unique}
    seconds = {a:by_id[ids[a]] for a in roles}
    role_scores = {a:scores[ids[a]] for a in roles}
    advance = promotion(selected,ids,role_scores,seconds)
    labels = study.groups(confirm)
    for a in ('baseline','parent'):
        check_contrast(study.paired_estimates(features[ids[selected]],features[ids[a]],real,labels),result['candidate_minus'][a])
    require(result['selected']==selected and result['n']==400 and result['gains']==selection['gains']
            and result['selection_sha256']==selsum and result['parent_confirmation_sha256']==parent_end['confirmation_sha256']
            and result['roles']=={a:ids[a] for a in roles} and result['features']=={a:refs[ids[a]] for a in roles}
            and result['group_assignments_sha256']==study.objhash(labels.tolist()) and result['new_confirmation_images']==len(new)*400
            and masked.close_scores(result['scores'],role_scores) and result['median_seconds']==seconds and result['advance']==advance
            and result['latency_sha256']==digest(clock/'latency.json') and end==dict(status='measured',n=400,advance=advance,
                confirmation_sha256=digest(centered.OUT/'confirmation.json'),selection_sha256=selsum), 'Centered FID400/latency gate differs')
    return dict(advance=advance, selected=selected, gains=selection['gains'], roles={a:ids[a] for a in roles},
                centered_completion_sha256=digest(centered.OUT/'completion.json'), centered_confirmation_sha256=end['confirmation_sha256'],
                parent_fid128_sha256=parent_sha, parent_role=upstream['winner'], parent_gains=upstream['gains'], parent_fid400_sha256=parent_end['confirmation_sha256'],
                centered_fid128_sha256=selsum, seconds400=seconds, fids400={a:result['scores'][a]['fid'] for a in roles},
                implementation_sha256=digest(OUT/'implementation.json'))


def estimates(banks, real, labels):
    if set(banks)=={'baseline','selected'}:
        return masked.estimates(banks,real,labels,dict(baseline='baseline',selected='selected'))
    require(set(banks)=={'baseline','selected','parent'} and real.ndim==2 and len(labels)==len(real)
            and Counter(labels.tolist())=={g:len(real)//10 for g in range(10)}
            and np.isfinite(real).all() and all(x.shape==real.shape and np.isfinite(x).all() for x in banks.values()),
            'Invalid paired final controls or features')
    fits = [masked.gaussian_scores(banks,real,ix) for ix in [slice(None),*(labels!=g for g in range(10))]]
    contrasts = {}
    for a in ('baseline','parent'):
        deltas = [v['selected']['fid']-v[a]['fid'] for v in fits]
        d = np.asarray(deltas[1:])
        se = float(np.sqrt(.9 * np.square(d-d.mean()).sum()))
        half_width = float(masked.t.ppf(.975,9)*se)
        contrasts['selected_minus_'+a] = dict(delta=deltas[0],delete_group_deltas=deltas[1:],
                                               se=se,approximate_t95=[deltas[0]-half_width,deltas[0]+half_width])
    return dict(scores=fits[0],deleted_scores=fits[1:],contrasts=contrasts)


def controls(ids, source):
    roles = source['roles']
    require(set(roles)=={'baseline','selected'} and roles['baseline']==masked.BASE and roles['selected']!=masked.BASE
            and roles['selected'] in {study.label(p) for p in study.GRID}, 'Unverified final baseline or parent label')
    labels = {'baseline':roles['baseline'], 'parent':roles['selected']}
    require(source['packed_sha256']=={label:ids[name] for name,label in labels.items()}, 'Different packed final control')
    return labels


def donor_data(rows,spec,decision,evidence):
    folder = masked.OUT
    end = read(folder/'completion.json')
    req = lambda k: digest(folder/k)
    require(end['status']=='measured' and end['n']==5000 and end['protocol_sha256']==spec['masked_final_protocol_sha256']==req('protocol.json')
            and end['selection_sha256']==req('selection.json') and end['confirmation_sha256']==req('confirmation.json')
            and end['run']==req('execution.json') and end['latency_sha256']==req('latency.json'), 'Masked final is incomplete')
    sel = read(folder/'selection.json')
    out = read(folder/'confirmation.json')
    ex = read(folder/'execution.json')
    old_roles = {'baseline':masked.BASE, 'selected':decision['parent_role']}
    packed = {old_roles['baseline']:decision['roles']['baseline'], old_roles['selected']:decision['roles']['parent']}
    require(len(packed)==2 and sel['advance'] and sel['roles']==out['roles']==ex['roles']==old_roles
            and sel['packed_sha256']==out['packed_sha256']==ex['packed_sha256']==packed
            and sel['gains']==out['gains']==decision['parent_gains']
            and sel['parent_receipts']['selection_sha256']==decision['parent_fid128_sha256']
            and sel['parent_receipts']['confirmation_sha256']==decision['parent_fid400_sha256']
            and sel['parent_completion_sha256']==digest(centered.PARENT/'completion.json')
            and req('implementation.json')==sel['implementation_sha256']==ex['implementation_sha256']
            and ex['protocol_sha256']==end['protocol_sha256'] and ex['selection_sha256']==out['selection_sha256']==end['selection_sha256']
            and ex['matmul_tf32'] is False and ex['cudnn_tf32'] is True
            and all(ex[k]==v for k,v in evidence.items()) and out['n']==len(rows)==5000 and out['run']==end['run'],
            'Masked final physical weights, panel or native provenance mismatch')
    arms = list(old_roles.values())
    masked.validate_timing(read(folder/'latency.json'),arms,rows,end['run'],masked.timing_order(rows,arms))
    banks, proof = masked.final_banks(rows,arms,spec['scorer'],end['run'],None)
    require(all(out[k]==v for k,v in proof.items()) and all(b.shape==(len(rows),2048) and np.isfinite(b).all() for b in banks.values()),
            'Masked source rows, PNGs or upstream feature report differ')
    labels = dict(controls(decision['roles'],sel),reference='reference')
    return {k:banks[a] for k,a in labels.items()}, dict(kind='masked_final',completion_sha256=req('completion.json'),
            run=end['run'],source_arms=labels,feature_sha256={k:proof['feature_sha256'][a] for k,a in labels.items()},
            physical={'baseline':decision['roles']['baseline'],'parent':decision['roles']['parent']},
            ordered_receipts_sha256=proof['ordered_receipts_sha256'],order_sha256=proof['order_sha256'])


def source_route(rows, spec, decision, evidence):
    path = OUT/'source_route.json'
    sealed = read(path) if path.is_file() else None
    if sealed is not None and sealed['kind']=='fresh':
        return {}, sealed
    if sealed is None and not (masked.OUT/'completion.json').is_file():
        banks,route = {},dict(kind='fresh',reason='No completed masked final at routing time')
    else:
        try:
            banks,route = donor_data(rows,spec,decision,evidence)
        except (ValueError, OSError, KeyError, EOFError) as exc:
            if sealed is not None:
                raise ValueError('Previously bound masked final no longer verifies') from exc
            banks,route = {},dict(kind='fresh',reason='Masked final unavailable for reuse: '+str(exc))
    record(path,route,immutable=True)
    return banks,route


def fresh_banks(rows, arms, scorer, run, deployment):
    folder = OUT/'ordinary'
    order = ordinary.orders(rows,arms,'sana-centered-key/final5000')
    receipt_hashes = []
    for i,row in enumerate(rows,1):
        complete = (folder/'rows'/(row['filename']+'.json')).is_file()
        receipt_hashes.append(ordinary.row_images(folder,row,order[row['id']],run,None if complete else deployment))
        if i%100==0:
            print('SANA centered-key final',i,'/',len(rows),flush=True)
    receipts = study.objhash(receipt_hashes)
    evaluator = None
    banks, digests = {},{}
    for arm in ['reference',*arms]:
        files=[Path(r['reference_image']) if arm=='reference' else folder/'images'/arm/(r['filename']+'.png') for r in rows]
        path = folder/'features'/(arm+'.npz')
        meta = dict(run=run,source=arm,ordered_receipts_sha256=receipts)
        if not path.exists() and deployment is not None:
            if evaluator is None:
                evaluator = ordinary.ImageEvaluator(device='cuda',batch_size=8)
            with ordinary.score_precision():
                ordinary.cache_features(path,evaluator,rows,files,scorer,meta)
        digests[arm]=digest(path)
        banks[arm],_ = masked.read_feature(path,rows,digests[arm],dict(scorer,**meta,image_hashes=[digest(p) for p in files]))
        require(banks[arm].dtype==np.float32 and banks[arm].shape==(len(rows),2048) and np.isfinite(banks[arm]).all(),
                'Invalid final clean feature matrix')
    return banks, dict(ordered_receipts_sha256=receipts, order_sha256=study.objhash(order), feature_sha256=digests)


def measure(rows, spec, decision, parent_bank, centered_bank, impl, replay):
    require(masked.complete_references(rows)==spec['archive_sha256'], 'Final reference archive changed')
    if replay:
        gpu=read(OUT/'execution.json')['gpu']
    else:
        require(torch.cuda.get_device_capability()==(12,0), 'Expected single SM120')
        study.exclusive()
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=True
        study.encode_manifest('sana',rows)
        gpu=torch.cuda.get_device_name()
    require('5090' in gpu,'Expected RTX 5090 final')
    binding=dict(gpu=gpu,embeddings_sha256=masked.embedding_hash(rows),
                 references_sha256=study.objhash([digest(Path(r['reference_image'])) for r in rows]))
    control,route = source_route(rows,spec,decision,binding)
    fresh = ['selected'] if control else ['baseline','selected']
    timed = ['baseline','selected','parent'] if control else ['baseline','selected']
    roles = {a:a for a in timed}
    packed = {'baseline':decision['roles']['baseline'], 'selected':decision['roles'][decision['selected']]}
    points = {'baseline':('parent',study.BASE), 'selected':('centered',tuple(decision['gains']))}
    if control:
        packed['parent']=decision['roles']['parent']
        points['parent']=('parent',tuple(decision['parent_gains']))
    require(len(set(packed.values()))==len(timed), 'Duplicated physical final checkpoint')
    deployment = None if replay else centered.SwitchWeights(parent_bank,centered_bank,impl,points,packed)
    ex=dict(**binding,protocol_sha256=digest(OUT/'protocol.json'),implementation_sha256=digest(OUT/'implementation.json'),
            selection_sha256=digest(OUT/'selection.json'),source_route_sha256=digest(OUT/'source_route.json'),
            roles=roles,packed_sha256=packed,fresh_arms=fresh,matmul_tf32=False,cudnn_tf32=True)
    record(OUT/'execution.json',ex,immutable=True)
    run=digest(OUT/'execution.json')
    banks,proof=fresh_banks(rows,fresh,spec['scorer'],run,deployment)
    real=banks.pop('reference')
    sha=dict(proof['feature_sha256'])
    if control:
        require(np.array_equal(real,control.pop('reference')), 'Fresh and masked final references differ')
        banks.update(control)
        sha.update({a:route['feature_sha256'][a] for a in control})
    summary=estimates(banks,real,study.groups(rows))
    if replay:
        require((OUT/'latency.json').is_file(), 'Missing frozen final latency')
    medians=ordinary.benchmark(OUT,deployment,rows,timed,run)
    report=dict(n=len(rows),run=run,roles=roles,packed_sha256=packed,gains=decision['gains'],final_manifest_sha256=spec['final_manifest_sha256'],
                selection_sha256=ex['selection_sha256'],parent_role=decision['parent_role'],fresh_arms=fresh,
                source_route_sha256=ex['source_route_sha256'],ordered_receipts_sha256=proof['ordered_receipts_sha256'],
                order_sha256=proof['order_sha256'],feature_sha256=sha,median_seconds=medians,latency_ratio=medians['selected']/medians['baseline'],
                latency_sha256=digest(OUT/'latency.json'),**summary)
    if replay:
        old=read(OUT/'confirmation.json')
        require(all(old[k]==v for k,v in report.items() if k not in summary), 'Changed final provenance or latency')
        check_contrast(summary,{k:old[k] for k in summary})
    else:
        record(OUT/'confirmation.json',report,immutable=True)


def run(stage):
    rows,spec=register()
    search,confirm,parent_bank,centered_bank,impl,contract=bind(spec)
    if stage=='prepare':
        return
    decision=freeze(search,confirm,impl,contract)
    if stage=='verify':
        require((OUT/'selection.json').is_file() and (OUT/'completion.json').is_file(),'No frozen centered final completion')
    record(OUT/'selection.json',decision,immutable=True)
    end=dict(status='not_advanced',n=0,selection_sha256=digest(OUT/'selection.json'),protocol_sha256=digest(OUT/'protocol.json'))
    if decision['advance']:
        measure(rows,spec,decision,parent_bank,centered_bank,impl,stage=='verify' or (OUT/'confirmation.json').exists())
        end.update(status='measured',n=len(rows),run=digest(OUT/'execution.json'),confirmation_sha256=digest(OUT/'confirmation.json'),
                   latency_sha256=digest(OUT/'latency.json'))
    else:
        require(not any((OUT/k).exists() for k in ('ordinary','latency.json','execution.json','confirmation.json','source_route.json')),
                'Final generation conflicts with closed centered FID400 gate')
    record(OUT/'completion.json',end,immutable=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','run','verify'))
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.stage)
