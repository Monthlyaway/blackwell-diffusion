"""One interleaved ordinary timing for the SANA local/FID picks and their three precision controls."""
import argparse
import fcntl
from pathlib import Path

import numpy as np

from compare_flux_supervisors import read_feature
import sana_local_vs_fid_confirm as objective
import sana_scope400 as scope

parent, shared, masked = scope.study,scope.centered,scope.masked
read,record,digest,require = scope.read,scope.record,scope.digest,scope.require
OUT=scope.OUT.parent/'joint_objectives_scope400_v1'
ROLES=(scope.BF16,scope.MIXED,'baseline','local_mse','image_fid')
DONORS={'baseline':'baseline','local_mse':'local','image_fid':'adaptive'}


def prepare():
    rows,spec=scope.register()
    choice=read(objective.OUT/'selection.json')
    impl=read(scope.PARENT/'fid_implementation.json')
    s=read(scope.PARENT/'selection.json')
    require(choice['parent_selection_sha256']==digest(scope.PARENT/'selection.json') and
            choice['local_selection_sha256']==digest(objective.OUT/'local_selection.json') and
            choice['protocol_sha256']==digest(objective.OUT/'implementation.json') and
            choice['physical']['adaptive']==s['physical_sha256'] and spec['ordered_rows_sha256']==parent.objhash(rows)
            and spec['manifest_sha256']==digest(scope.PARENT/'confirm400.json') and spec['scorer']==parent.policy(),
            'SANA search choices or matched timing cohort differ')
    physical={scope.BF16:parent.objhash(dict(scope=scope.BF16,model_files=impl['model_files_sha256'])),
              scope.MIXED:parent.objhash(dict(scope=scope.MIXED,native_state=impl['state_fingerprint'],model_files=impl['model_files_sha256'],
                                              bf16=spec['protected_layers']))}
    grid={parent.label(p):list(p) for p in parent.GRID}
    gains={}
    for role,source in DONORS.items():
        arm=choice['roles'][source]
        gains[role]=grid[arm]
        physical[role]=impl['physical_sha256'][arm]
        require(physical[role]==choice['physical'][source], 'Wrong FID or local physical choice')
    arms=shared.new_arms(ROLES,physical,set())
    unique={physical[a]:a for a in arms}
    role_map={a:unique[physical[a]] for a in ROLES}
    meta=read(parent.CONFIG.with_name('layer_metadata.json'))
    coverage={a:scope.cover(a,meta) for a in arms}
    require(all(coverage[a]['total']==200 and coverage[a]['native']==(0 if a==scope.BF16 else 160 if a==scope.MIXED else 200)
                for a in arms), 'Wrong SANA native projection counts')
    select=dict(arms=arms,roles=role_map,physical={a:physical[a] for a in arms},gains=gains,
                owner={a:'parent' for a in DONORS},coverage=coverage,
                objective_selection_sha256=digest(objective.OUT/'selection.json'),scope_protocol_sha256=digest(scope.OUT/'protocol.json'),
                parent_design_sha256=spec['parent_design_sha256'],manifest_sha256=spec['manifest_sha256'],reference_inputs_sha256=spec['real_sha256'],
                ordered_rows_sha256=spec['ordered_rows_sha256'],full_fid_matches_five=choice['physical']['adaptive']==choice['physical']['five_fid'])
    record(OUT/'selection.json',select,immutable=True)
    record(OUT/'implementation.json',dict(selection_sha256=digest(OUT/'selection.json'),
           sources={p.name:digest(p) for p in (Path(__file__),Path(scope.__file__),Path(objective.__file__),Path(shared.__file__),
                        Path(parent.__file__),Path(__file__).with_name('pixart_kv_fid_search.py'))},
           timing='Single randomized interleaved ordinary session with 3 warmups and 10 synchronized batch-one calls per distinct checkpoint. No reuse of donor timings.',
           quality='All choices fixed by their FID128 or local reconstruction objective. Reuse the scores from identical FID400 rows and verify reference images, feature hashes and checkpoint identities after timing.'),
           immutable=True)
    return rows,spec,select,impl


def check_timing(rows,sel):
    path=OUT/'latency.json'
    require(path.is_file(),'Missing joint SANA latency')
    times=read(path)
    run=digest(OUT/'execution.json')
    masked.validate_timing(times,sel['arms'],rows,run,masked.timing_order(rows,sel['arms']))
    return times


def time_joint(rows,sel,impl,replay):
    parent_run=read(scope.PARENT/'confirm400/execution.json')
    binding={k:parent_run[k] for k in ('gpu','embeddings_sha256','references_sha256')}
    require('5090' in binding['gpu'] and binding['embeddings_sha256']==masked.embedding_hash(rows)
            and binding['references_sha256']==sel['reference_inputs_sha256'],'Joint timing conditioning differs')
    record(OUT/'execution.json',dict(binding,selection_sha256=digest(OUT/'selection.json'),
           implementation_sha256=digest(OUT/'implementation.json'),arms=sel['arms'],physical=sel['physical'],
           ordered_rows_sha256=sel['ordered_rows_sha256']),immutable=True)
    if not (OUT/'latency.json').exists():
        if replay:
            raise ValueError('Missing joint SANA latency')
        shared.device_binding('confirm',rows,binding)
        from sana_masked_kv_proposal import load_proposals
        original=load_proposals()
        live=scope.Deployment(sel,original,original,impl)
        require(live.coverage==sel['coverage'],'Joint timing deployed a different precision scope')
        parent.benchmark(OUT,live,rows,sel['arms'],digest(OUT/'execution.json'))
    return check_timing(rows,sel)


def source_report(folder):
    end=read(folder/'completion.json')
    require(end['status']=='measured' and end['n']==400 and end['confirmation_sha256']==digest(folder/'confirmation.json')
            and end['selection_sha256']==digest(folder/'selection.json'), 'Incomplete measured SANA donor')
    return read(folder/'confirmation.json')


def quality(rows,spec,sel):
    sr,lr=source_report(scope.OUT),source_report(objective.OUT)
    require(lr['selection_sha256']==sel['objective_selection_sha256'] and sr['selection_sha256']==digest(scope.OUT/'selection.json')
            and sr['n']==lr['n']==len(rows)==400 and sr['group_assignments_sha256']==lr['group_assignments_sha256']==parent.objhash(parent.groups(rows).tolist()),
            'Different SANA donor selections or FID400 omission groups')
    jpeg_hashes=[digest(Path(r['reference_image'])) for r in rows]
    require(parent.objhash(jpeg_hashes)==sel['reference_inputs_sha256'],'Different FID400 JPEGs')
    reference=None
    banks,proofs,refs={},{},{}
    for a in sel['arms']:
        if a in scope.NEW:
            source=sr['roles'][a]
            sha=sr['physical'][source]
            proof=sr['sources'][source]
            archived=sr['scores'][source]['fid']
        else:
            source=DONORS[a]
            sha=lr['physical'][source]
            proof=lr['features'][source]
            archived=lr['scores'][source]['fid']
        require(sha==sel['physical'][a],'FID donor and timed checkpoint are different')
        path=scope.ROOT/proof['feature']
        folder=path.parent.parent
        if a in scope.NEW:
            require(folder==scope.OUT/'ordinary' and path.stem==a,'BF16 donor lineage differs')
            ex_path=scope.OUT/'execution.json'
        else:
            require(folder in (objective.OUT/'confirm400',scope.PARENT/'confirm400'),'Unexpected native FID400 donor')
            ex_path=folder/'execution.json'
        execution=read(ex_path)
        require(execution['physical'][path.stem]==sha and proof['run']==digest(ex_path)
                and execution['references_sha256']==sel['reference_inputs_sha256']
                and execution['ordered_rows_sha256']==sel['ordered_rows_sha256'],'Wrong donor identity or ordered data')
        pngs=[digest(folder/'images'/path.stem/(r['filename']+'.png')) for r in rows]
        bank,_=read_feature(path,rows,proof['sha256'],dict(spec['scorer'],run=proof['run'],source=path.stem,image_hashes=pngs))
        ref_path=path.parent/'reference.npz'
        key=str(ref_path.relative_to(scope.ROOT))
        if key not in refs:
            refs[key]=digest(ref_path)
            real,_=read_feature(ref_path,rows,refs[key],dict(spec['scorer'],run=proof['run'],source='reference',image_hashes=jpeg_hashes))
            if reference is not None and not np.array_equal(reference,real):
                raise ValueError('Different real feature realizations between SANA FID400 donors')
            reference=real
        require(abs(parent.fid_terms(bank,reference)['fid']-archived)<1e-7,'Archived FID400 disagrees with its feature bytes')
        banks[a]=bank
        proofs[a]=proof
    return scope.statistics(banks,reference,parent.groups(rows)),proofs,refs


def run(stage):
    rows,spec,sel,impl=prepare()
    if stage=='prepare':
        return
    times=time_joint(rows,sel,impl,stage=='verify')
    summary,proofs,refs=quality(rows,spec,sel)
    seconds=times['median_seconds']
    result=dict(n=len(rows),selection_sha256=digest(OUT/'selection.json'),run=digest(OUT/'execution.json'),
                manifest_sha256=sel['manifest_sha256'],latency_sha256=digest(OUT/'latency.json'),median_seconds=seconds,
                speedup_vs_bf16={a:seconds[scope.BF16]/seconds[a] for a in sel['arms']},coverage=sel['coverage'],
                group_assignments_sha256=parent.objhash(parent.groups(rows).tolist()),sources=proofs,reference_sources=refs,
                donor_receipts={p.name:digest(p/'completion.json') for p in (scope.OUT,objective.OUT)},**summary)
    path=OUT/'confirmation.json'
    if path.exists() or stage=='verify':
        prev=read(path)
        require(all(prev[k]==v for k,v in result.items() if k not in summary) and masked.close_scores(prev['scores'],summary['scores'])
                and set(prev['contrasts'])==set(summary['contrasts']),'Changed joint SANA results')
        scope.upstream.check_contrast(summary['deleted_fids'],prev['deleted_fids'])
        for k,c in summary['contrasts'].items():
            require(all(prev['contrasts'][k][role]==c[role] for role in ('candidate','control')),'Reversed contrast')
            scope.upstream.check_contrast({f:v for f,v in c.items() if f not in ('candidate','control')},
                                          {f:v for f,v in prev['contrasts'][k].items() if f not in ('candidate','control')})
    else:
        record(path,result,immutable=True)
    record(OUT/'completion.json',dict(status='measured',n=len(rows),run=result['run'],selection_sha256=result['selection_sha256'],
           latency_sha256=result['latency_sha256'],confirmation_sha256=digest(path)),immutable=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','measure','verify'))
    stage=parser.parse_args().stage
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.joint.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(stage)
