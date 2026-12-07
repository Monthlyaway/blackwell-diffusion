"""Conditional independent FID5000 for the PixArt full-trajectory FID update."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.stats import t
import torch

from audit_next_round_data import lexical
from flux_final5000 import MANIFEST, final_rows
import pixart_kv_final5000 as previous
import pixart_trajectory_gain as study
from pixart_trajectory_panel import load
from pixart_terminal_gradient import digest, record
from pixart_last_step_fit import read

grid = study.grid
BASE, CENTER, MIXED = study.BASE, study.CENTER, grid.MIXED
OUT = study.OUT.parent/'trajectory_gain_final5000_v1'
ROLE_ORDER = ['full',BASE,CENTER,MIXED]
PAIRS = [('full',b) for b in (BASE,CENTER,MIXED)] + [(CENTER,BASE),(MIXED,BASE)]
OLD_ROLES = {BASE:BASE,CENTER:'fid',MIXED:MIXED}


def prepare():
    parent, panels = load()
    rows = final_rows()
    earlier = sum(panels.values(),[])
    for path in (previous.fit.OUT/'fit_manifest.json',previous.fit.OUT/'diagnostic_manifest.json',
                 grid.OUT/'search200.json',grid.OUT/'confirm800.json',
                 study.ROOT/'results/fid_protocol/real_fit2500/manifest.json'):
        earlier += read(path)
    if ({r['id'] for r in rows}.intersection(r['id'] for r in earlier)
            or {lexical(r['prompt']) for r in rows}.intersection(lexical(r['prompt']) for r in earlier)):
        raise ValueError('Final prompt overlap with trajectory or calibration development data')
    old = read(previous.OUT/'protocol.json')
    labels = study.groups(rows)
    if (old['final_manifest_sha256'] != digest(MANIFEST) or old['labels_sha256'] != study.objhash(labels.tolist())
            or old['scorer'] != parent['scorer'] or old['settings'] != parent['settings']
            or any(sorted(Counter(r['category'] for r,l in zip(rows,labels) if l==g).values()) != [50]*10
                   for g in range(10))):
        raise ValueError('Final deployment, scorer or group definitions differ from grid controls')
    paths = [Path(__file__).resolve(),Path(previous.__file__),Path(grid.__file__),
             Path(__file__).with_name('flux_final5000.py'),Path(__file__).with_name('compare_flux_supervisors.py')]
    spec = dict(n=5000,model='PixArt-Σ',manifest=digest(MANIFEST),ids=study.objhash([r['id'] for r in rows]),
        labels=study.objhash(labels.tolist()),settings=parent['settings'],scorer=parent['scorer'],
        objective_protocol=digest(study.OUT/'protocol.json'),prior_final_protocol=digest(previous.OUT/'protocol.json'),
        grid_selection=parent['grid_selection'],calibration=parent['calibration'],archive_sha256=old['archive_sha256'],
        grid_implementation=old['parent_implementation_sha256'],roles=ROLE_ORDER,pairs=[list(x) for x in PAIRS],
        gate='Freeze the FID100-selected full-gradient physical weights. Advance only if distinct from both the original '
             'SVD32 and the grid center, strictly lower than both on ordinary independent FID400, and median deployment '
             'latency at most 1.05 times original SVD32. The terminal-only optimizer is a FID400 secondary comparison.',
        reuse='Reuse original, grid-center and protected text K/V together only from a completed and verified same-panel '
              'ordinary grid FID5000 with matching packed weights, model, settings, embeddings, references, physical '
              'images and extractor. Otherwise generate all unique arms fresh. Fix reuse mode before generating any final row.',
        timing='Time every unique arm again in interleaved ordinary deployment, three warmups and ten timed calls per arm.',
        uncertainty='Use common 2048-dimensional reference covariance square roots, ten balanced joint delete groups '
                    'and t(9) paired intervals conditional on fixed prompts/seeds. Reuse is across generation sessions.',
        sources={str(p.resolve().relative_to(study.ROOT)):digest(p) for p in paths})
    path = OUT/'protocol.json'
    if path.is_file():
        if read(path)['spec'] != spec:
            raise ValueError('Final trajectory evaluation protocol changed')
    else:
        if any((study.OUT/k).exists() for k in ('fit/execution.json','search/selection.json','confirm/completion.json')):
            raise ValueError('Register the terminal evaluation before trajectory training starts')
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(), spec=spec,
            grid800_scored=(grid.OUT/'confirmation.json').is_file(), grid800_rows=len(list((grid.OUT/'confirm/rows').glob('*.json'))),
            pilot_started=(study.OUT/'pilot/execution.json').is_file(), trajectory_fit_started=False),immutable=True)
    return spec,rows,parent,panels


def gate(roles,hashes,quality,seconds):
    physical = [hashes[roles[k]] for k in ('full',BASE,CENTER)]
    needed = [roles[k] for k in ('full',BASE,CENTER)]
    if any(not np.isfinite(quality[a]) or not np.isfinite(seconds[a]) or seconds[a]<=0 for a in needed):
        raise ValueError('Nonfinite FID or invalid latency')
    full,base,center = needed
    return bool(physical[0] not in physical[1:] and quality[full]<min(quality[base],quality[center])
                and seconds[full]<=1.05*seconds[base])


def verified_stage(name,rows,roles,points,hashes,fit_sha,impl,parent,selection_sha=None):
    folder=study.OUT/name
    path=folder/('selection.json' if name=='search' else 'completion.json')
    report=read(path)
    execution=read(folder/'execution.json')
    run=digest(folder/'execution.json')
    arms=list(dict.fromkeys(roles.values()))
    if (execution['impl']!=impl or execution['fit']!=fit_sha or execution['roles']!=roles
            or execution['selection']!=selection_sha or execution['physical']!=hashes
            or execution['manifest']!=parent['panels'][name]['manifest']
            or execution['deterministic_reduction']!=(name=='search') or '5090' not in execution['device']
            or report['points']!=points or report['n']!=len(rows)):
        raise ValueError('Changed trajectory training, search, or confirmation evidence')
    _, rechecked=grid.measure(folder,rows,arms,run,parent['scorer'])
    if (any(report[k]!=v for k,v in rechecked.items() if k!='scores') or set(arms)!=set(report['scores'])
            or any(not np.isfinite(report['scores'][a]['fid']) for a in arms)
            or any(abs(report['scores'][a]['fid']-rechecked['scores'][a]['fid'])>1.e-7 for a in arms)):
        raise ValueError('Final gate does not reproduce scores from the physical search or confirmation images')
    return report


def freeze(spec,parent,panels):
    impl=study.implementation()
    fitpath=study.OUT/'fit/completion.json'
    fit=read(fitpath)
    fitex=read(study.OUT/'fit/execution.json')
    fit_sha=digest(fitpath)
    points=study.proposals(parent['center'],{k:fit[k+'_gradient'] for k in study.FAMILIES})
    if (fit['n']!=len(panels['fit']) or fitex['rows']!=[r['id'] for r in panels['fit']] or fitex['impl']!=impl
            or fit['run']!=digest(study.OUT/'fit/execution.json') or fit['points']!=points
            or parent['calibration']!=digest(previous.fit.OUT/'completion.json')):
        raise ValueError('Fit points or calibration differ from registered objective')
    weights,aliases,hashes=study.packed_weights(points)
    query=verified_stage('search',panels['search'],aliases,points,hashes,fit_sha,impl,parent)
    winners=study.choose(points,aliases,query['scores'])
    qsha=digest(study.OUT/'search/selection.json')
    if (query['winners']!=winners or query['physical']!=hashes or query['aliases']!=aliases or query['fit']!=fit_sha):
        raise ValueError('FID100 selection differs from the measured search')
    roles400={BASE:BASE,CENTER:aliases[CENTER],**{k:aliases[v] for k,v in winners.items()},MIXED:MIXED}
    report=verified_stage('confirm',panels['confirm'],roles400,points,hashes,fit_sha,impl,parent,qsha)
    timing_path=study.OUT/'confirm/latency.json'
    timing=read(timing_path)
    arms=list(dict.fromkeys(roles400.values()))
    grid.validate_timing(timing,arms,panels['confirm'],report['run'],grid.timing_order(panels['confirm'],arms))
    if (report['status']!='measured' or report['roles']!=roles400 or report['latency']!=digest(timing_path)
            or report['seconds']!=timing['median_seconds'] or report['selection']!=qsha):
        raise ValueError('Confirmation status, winner or timing differs')
    roles={k:roles400[k] for k in ROLE_ORDER}
    quality={k:v['fid'] for k,v in report['scores'].items()}
    return dict(advance=gate(roles,hashes,quality,timing['median_seconds']), roles=roles,
        winner=winners['full'],gain=points[winners['full']],weights_sha256={a:hashes[a] for a in roles.values() if a!=MIXED},
        fid400={k:quality[v] for k,v in roles.items()}, seconds400={k:timing['median_seconds'][v] for k,v in roles.items()},
        final_protocol=digest(OUT/'protocol.json'),trajectory_implementation=impl, fit=fit_sha,
        search=qsha,confirm=digest(study.OUT/'confirm/completion.json'),timing=digest(timing_path)),weights


def previous_controls(spec,rows,decision,embeddings,references):
    """Verify source images and features before reusing any of the three ordinary controls."""
    donepath=previous.OUT/'completion.json'
    done=read(donepath)
    if done['status']!='measured' or done['n']!=len(rows):
        raise ValueError('Grid final was not measured on the complete panel')
    protocol=read(previous.OUT/'protocol.json')
    chosen=read(previous.OUT/'selection.json')
    execution=read(previous.OUT/'execution.json')
    report=read(previous.OUT/'confirmation.json')
    grid_winner=read(grid.OUT/'selection.json')
    source_roles={BASE:BASE,'fid':grid_winner['winner'],MIXED:MIXED}
    source_arms=list(source_roles.values())
    run=digest(previous.OUT/'execution.json')
    selection=digest(previous.OUT/'selection.json')
    expected_hashes={source_roles[OLD_ROLES[r]]:decision['weights_sha256'][decision['roles'][r]] for r in (BASE,CENTER)}
    if (done['run']!=run or done['protocol_sha256']!=digest(previous.OUT/'protocol.json')
            or done['selection_sha256']!=selection or done['confirmation_sha256']!=digest(previous.OUT/'confirmation.json')
            or done['latency_sha256']!=digest(previous.OUT/'latency.json') or done['protocol_sha256']!=spec['prior_final_protocol']
            or protocol['scorer']!=spec['scorer'] or protocol['settings']!=spec['settings']
            or protocol['final_manifest_sha256']!=spec['manifest'] or protocol['parent_implementation_sha256']!=spec['grid_implementation']
            or execution['roles']!=source_roles or execution['arms']!=source_arms or '5090' not in execution['gpu']
            or execution['protocol_sha256']!=done['protocol_sha256'] or execution['selection_sha256']!=selection
            or execution['weights_sha256']!=expected_hashes or execution['embeddings_sha256']!=embeddings
            or execution['references_sha256']!=references or chosen['roles']!=source_roles or not chosen['advance']
            or chosen['weights_sha256']!=expected_hashes or chosen['gains']!=grid_winner['gains']
            or chosen['fit_checkpoint_sha256']!=digest(previous.fit.OUT/'weights.safetensors')
            or chosen['parent_files_sha256']!={k:digest(grid.OUT/(k+'.json')) for k in ('selection','confirmation','latency','completion')}
            or report['n']!=len(rows) or report['run']!=run or report['selection_sha256']!=selection
            or report['roles']!=source_roles or report['latency_sha256']!=done['latency_sha256']):
        raise ValueError('Grid FID5000 source deployment, physical weights or bindings differ')
    # No evaluator is initialized. This verifies ordered row receipts, hashes of all source PNGs,
    # reference bytes, feature checksums, complete scorer policy, and identities of all rows.
    banks,proof=previous.banks_for(rows,source_arms,run,spec['scorer'])
    if any(report[k]!=v for k,v in proof.items()):
        raise ValueError('Source final feature checksum or ordered receipts differ from its published report')
    mapping={decision['roles'][r]:source_roles[OLD_ROLES[r]] for r in OLD_ROLES}
    return {a:banks[b] for a,b in {'reference':'reference',**mapping}.items()},dict(
        mode='verified_grid5000',source_completion=digest(donepath),source_run=run,mapping=mapping,proof=proof)


def reuse(spec,rows,decision,embeddings,references):
    path=OUT/'reuse.json'
    saved=read(path) if path.is_file() else None
    if saved and saved['mode']=='fresh':
        return {},saved
    try:
        banks,choice=previous_controls(spec,rows,decision,embeddings,references)
    except (ValueError,KeyError,OSError,EOFError,BadZipFile) as err:
        if saved:
            raise ValueError('Previously bound grid FID5000 reuse failed revalidation') from err
        banks,choice={},dict(mode='fresh',reason=str(err))
    record(path,choice,immutable=True)
    return banks,choice


def fresh_banks(rows,arms,run,scorer,deploy,need_reference):
    folder=OUT/'ordinary'
    order=grid.orders(rows,arms,'trajectory-gain/final5000')
    receipts=[]
    for i,r in enumerate(rows):
        receipts.append(grid.row_images(folder,r,order[r['id']],run,deploy))
        if (i+1)%100==0:
            print('Full-trajectory final',i+1,'/',len(rows),flush=True)
    receipt=study.objhash(receipts)
    ev=grid.ImageEvaluator(device='cuda',batch_size=8)
    banks,hashes={},{}
    for a in (['reference'] if need_reference else [])+arms:
        files=[Path(r['reference_image']) if a=='reference' else folder/'images'/a/(r['filename']+'.png') for r in rows]
        path=folder/'features'/(a+'.npz')
        with grid.score_precision():
            banks[a]=grid.cache_features(path,ev,rows,files,scorer,dict(run=run,source=a,ordered_receipts_sha256=receipt))
        if banks[a].dtype!=np.float32 or banks[a].shape!=(len(rows),2048) or not np.isfinite(banks[a]).all():
            raise ValueError(f'Invalid Clean-FID features for {a}')
        hashes[a]=digest(path)
    return banks,dict(fresh_arms=arms,order_sha256=study.objhash(order),ordered_receipts_sha256=receipt,feature_sha256=hashes)


def estimates(banks,ref,labels,roles):
    sizes=Counter(labels.tolist())
    if (len(ref)!=len(labels) or set(sizes)!=set(range(10)) or len(set(sizes.values()))!=1
            or any(len(v)!=len(labels) for v in banks.values()) or set(roles.values())!=set(banks)):
        raise ValueError('Incomplete final features or unequal paired deletion groups')
    full=previous.gaussian_scores(banks,ref,slice(None))
    deleted=[previous.gaussian_scores(banks,ref,labels!=i) for i in range(10)]
    contrasts={}
    for a,b in PAIRS:
        x,y=roles[a],roles[b]
        delta=full[x]['fid']-full[y]['fid']
        d=np.array([s[x]['fid']-s[y]['fid'] for s in deleted])
        se=float(np.sqrt(.9*np.square(d-d.mean()).sum()))
        half=float(t.ppf(.975,9))*se
        contrasts[a+'_minus_'+b]=dict(candidate=x,control=y,delta=delta,delete_group_deltas=d.tolist(),
                                      se=se,approximate_t95=[delta-half,delta+half])
    return dict(scores=full,deleted_scores=deleted,contrasts=contrasts)


def measured(spec,rows,decision,weights):
    study.runtime()
    source=read(grid.OUT/'protocol.json')
    if grid.bind(source)!=spec['grid_implementation'] or grid.complete_references(rows)!=spec['archive_sha256']:
        raise ValueError('Grid physical source, runtime or reference archive changed')
    embeddings=study.embeddings(rows)
    references=study.objhash([digest(Path(r['reference_image'])) for r in rows])
    roles=decision['roles']
    arms=list(dict.fromkeys(roles.values()))
    banks,old=reuse(spec,rows,decision,embeddings,references)
    fresh=[a for a in arms if a not in banks]
    deploy=grid.Deployment({a:weights[a] for a in arms if a!=MIXED},mixed=True)
    record(OUT/'execution.json',dict(final_protocol=digest(OUT/'protocol.json'),selection_sha256=digest(OUT/'selection.json'),
            physical=decision['weights_sha256'],reuse=digest(OUT/'reuse.json'),embeddings=embeddings,references=references,
            roles=roles,arms=arms,new_arms=fresh,gpu=torch.cuda.get_device_name(),ordinary_deployment=True),immutable=True)
    run=digest(OUT/'execution.json')
    new,proof=fresh_banks(rows,fresh,run,spec['scorer'],deploy,need_reference='reference' not in banks)
    banks.update(new)
    ref=banks.pop('reference')
    summary=estimates(banks,ref,study.groups(rows),roles)
    times=grid.benchmark(OUT,deploy,rows,arms,run)
    hashes=dict(proof['feature_sha256'])
    if old['mode']=='verified_grid5000':
        hashes.update({a:old['proof']['feature_sha256'][k] for a,k in {'reference':'reference',**old['mapping']}.items()})
    record(OUT/'confirmation.json',dict(n=len(rows),run=run,roles=roles,median_seconds=times,**summary,
            fresh=proof,reuse=old,feature_sha256=hashes,selection_sha256=digest(OUT/'selection.json'),
            latency_sha256=digest(OUT/'latency.json')),immutable=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec,rows,parent,panels=prepare()
        if args.prepare:
            return
        decision,weights=freeze(spec,parent,panels)
        record(OUT/'selection.json',decision,immutable=True)
        end=dict(status='not_advanced',n=0,protocol_sha256=digest(OUT/'protocol.json'),selection_sha256=digest(OUT/'selection.json'))
        if decision['advance']:
            measured(spec,rows,decision,weights)
            end.update(status='measured',n=len(rows),run=digest(OUT/'execution.json'),
                       confirmation_sha256=digest(OUT/'confirmation.json'),latency_sha256=digest(OUT/'latency.json'))
        record(OUT/'completion.json',end,immutable=True)


if __name__=='__main__':
    main()
