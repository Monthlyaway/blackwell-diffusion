"""Prospective single-winner FID5000 for the PixArt physical-FID gain policies."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t

import pixart_gain_finite_difference as fd
import pixart_local_secant_evaluate as local
import pixart_poll_winner as poll
import pixart_trajectory_final5000 as full
import pixart_trajectory_gain as parent
from compare_flux_supervisors import read_feature
from pixart_last_step_fit import read
from pixart_terminal_gradient import digest,record

grid, previous = parent.grid, full.previous
BASE,CENTER,MIXED = full.BASE,full.CENTER,full.MIXED
METHODS = ('physical_fd','observed_poll','local_secant')
ROLES = ('physical',BASE,CENTER,MIXED)
OUT = parent.OUT.parent/'trajectory_physical_final5000_v1'


def final_started():
    for root in (OUT,previous.OUT,full.OUT):
        if ((root/'execution.json').exists() or (root/'confirmation.json').exists()
                or next((root/'ordinary').glob('**/*.png'),None) is not None):
            return True
    return False


def register():
    fspec = read(full.OUT/'protocol.json')['spec']
    spec,panels = full.load()
    rows = full.final_rows()
    if (fspec['manifest']!=digest(full.MANIFEST) or fspec['ids']!=parent.objhash([r['id'] for r in rows])
            or fspec['labels']!=parent.objhash(parent.groups(rows).tolist()) or fspec['settings']!=spec['settings']
            or fspec['scorer']!=spec['scorer'] or len(panels['confirm'])!=400 or len(rows)!=5000):
        raise ValueError('Registered validation and final protocol mismatch')
    paths = [parent.OUT/'protocol.json',fd.OUT/'protocol.json',poll.OUT/'protocol.json',
             local.OUT/'evaluation_protocol.json',full.OUT/'protocol.json',previous.OUT/'protocol.json']
    plan = dict(model='PixArt-Σ', n=5000, final_manifest_sha256=fspec['manifest'], final_ids_sha256=fspec['ids'],
        labels_sha256=fspec['labels'], references=fspec['archive_sha256'], scorer=fspec['scorer'], settings=fspec['settings'],
        confirm_manifest=spec['panels']['confirm']['manifest'], search_manifest=spec['panels']['search']['manifest'],
        policies=list(METHODS), roles=list(ROLES), source_protocols={str(p.relative_to(parent.ROOT)):digest(p) for p in paths},
        design_timing='After measured FID40 physical endpoints; before the held-out FID100/400 outcomes or any image from the two prior registered final5000 runs.',
        gate='Use each method’s own FID100 selection. The local method additionally requires its pre-existing admissibility gate. '
             'The candidate must differ physically from original SVD32 and the half-grid center, beat both strictly in canonical ordinary FID400, '
             'and take at most 1.05 times median latency of center in its own timing block. Among passing candidates choose lowest FID400, '
             'breaking exact ties in policy order. Record every policy including aliases, nonadvancements and all validation inputs. Freeze one winner before final generation.',
        final='Use independent ordinary 5000 prompts from registered grid protocol, same ranks, reference bytes/features and diverse delete groups. '
              'Require verified completed grid controls and real features. Reuse a winner bank from full-trajectory FID5000 only if identical packed weights and its complete '
              'same-protocol source is verified. Generate only a missing winner. Reuse published compatible interleaved timing and paired scores for a complete identical '
              'comparison, otherwise interleave three warmups and ten measured ordinary calls for each unique arm. Publish primary paired contrasts vs half-grid and original, '
              'also vs protected K/V. A closed gate completes with n=0. Missing input remains pending; failed provenance is fatal.')
    path = OUT/'protocol.json'
    if path.exists():
        if read(path)['plan'] != plan:
            raise ValueError('Frozen physical FID5000 plan differs')
    else:
        if (final_started() or any((root/stage/file).exists() for root in (parent.OUT,fd.OUT,poll.OUT,local.OUT)
                for stage,file in (('search','execution.json'),('search','selection.json'),('confirm','completion.json')))):
            raise ValueError('Prospective physical final must precede FID100 and final generation')
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(), plan=plan,
                         physical_fid40_fit=digest(fd.OUT/'fit/completion.json'), fid100_started=False, final_started=False),immutable=True)
    return plan,spec,panels,rows


def alias_plan():
    p=OUT/'alias_protocol.json'
    rule=dict(order=list(METHODS), rule='Group methods selecting the same packed checkpoint. For duplicate measured weights use the first eligible policy in fixed method order as representative, before comparing its gate or FID. Preserve later reports as diagnostics; a different repeated draw cannot rescue or reorder the same checkpoint.',
              protocol=digest(OUT/'protocol.json'))
    if not p.is_file():
        if final_started() or any((root/'search/execution.json').exists() for root in (parent.OUT,fd.OUT,poll.OUT,local.OUT)):
            raise ValueError('Alias rule must precede validation')
        record(p,dict(rule=rule,registered_utc=datetime.now(timezone.utc).isoformat()),immutable=True)
    elif read(p)['rule']!=rule:
        raise ValueError('Final candidate alias rule changed')


def pick(entries,baseline,center):
    representatives={}
    candidates={}
    passing=[]
    for name in METHODS:
        entry=entries[name]
        if entry['status']!='measured':
            if name!='local_secant' or entry['status'] not in ('fit_gate_closed','center_won_search'):
                raise ValueError('Unexpected unmeasured policy status')
            candidates[name]=dict(**entry,representative=None,passes=False)
            continue
        fid,svd,grid_fid,seconds,grid_seconds=[entry[k] for k in ('fid','svd_fid','center_fid','seconds','center_seconds')]
        if not np.isfinite([fid,svd,grid_fid,seconds,grid_seconds]).all() or min(seconds,grid_seconds)<=0:
            raise ValueError('Invalid matched FID or latency')
        rep=representatives.setdefault(entry['physical'],name)
        distinct=entry['physical'] not in (baseline,center)
        gate=bool(distinct and fid<min(svd,grid_fid) and seconds<=1.05*grid_seconds)
        candidates[name]=dict(**entry,representative=rep,physically_distinct=distinct,individual_gate=gate,
                              passes=gate and rep==name)
        if gate and rep==name:
            passing.append(name)
    winner=min(passing,key=lambda k:candidates[k]['fid']) if passing else None
    return candidates,winner


def lock_files(paths):
    return {str(p.relative_to(parent.ROOT)):digest(p) for p in paths}


def check_sources(files):
    if any(digest(parent.ROOT/name)!=h for name,h in files.items()):
        raise ValueError('Frozen source receipt changed')


def timing(report, labels, root, rows, latency_key):
    reps={}
    roles={a:reps.setdefault(report['physical'][a],a) for a in labels}
    arms=list(reps.values())
    p=root/'confirm/latency.json'
    observed=read(p)
    grid.validate_timing(observed,arms,rows,report['run'],grid.timing_order(rows,arms))
    if (report[latency_key]!=digest(p) or report['seconds']!={k:observed['median_seconds'][a] for k,a in roles.items()}):
        raise ValueError('Published latency differs from the matched timing session')
    return report['seconds'],p


def measured_entry(report,arm,seconds,clock,root,base,ref,center_sha):
    sel=root/'search/selection.json'
    if (report['reference_sha256']!=ref or report['n']!=400 or report['status']!='measured'
            or report['selection']!=digest(sel) or report['physical'][CENTER]!=center_sha
            or abs(report['scores'][CENTER]['fid']-base['fid400'][CENTER])>1.e-7):
        raise ValueError('Candidate differs from FID400 canonical reference or grid control')
    src=[sel,root/'confirm/completion.json',root/'confirm/execution.json',root/'search/execution.json',clock]
    return dict(status='measured',physical=report['physical'][arm],gains=report['points'][arm],
                fid=report['scores'][arm]['fid'],center_fid=report['scores'][CENTER]['fid'],svd_fid=base['fid400'][BASE],
                seconds=seconds[arm],center_seconds=seconds[CENTER],search_winner=read(sel)['winner'],
                search_reference=read(sel)['reference_sha256'],reference_sha256=ref,
                features=report['sources'][arm],sources=lock_files(src))


class Pending(RuntimeError):
    pass


def require_files(paths):
    missing=[str(p) for p in paths if not p.is_file()]
    if missing:
        raise Pending('Awaiting '+', '.join(missing))


def freeze(plan,spec,panels,impl):
    import plot_fid_latency as plot
    import plot_pixart_secant as fds
    import plot_pixart_poll as polls
    import plot_pixart_local_secant as loc
    donepaths=[r/'confirm/completion.json' for r in (parent.OUT,fd.OUT,poll.OUT,local.OUT)]
    require_files(donepaths)
    base,_=full.freeze(read(full.OUT/'protocol.json')['spec'],spec,panels)
    q,c=panels['search'],panels['confirm']
    orig_report=read(donepaths[0])
    ref=orig_report['feature_sha256']['reference']
    base_sha,center_sha=[base['weights_sha256'][base['roles'][k]] for k in (BASE,CENTER)]
    checks={}

    fd_impl=fd.OUT/'implementation.json'
    loc.verify_bound(plot,fd_impl,fd.OUT/'protocol.json')
    params,fit_proof=fds.gradient_evidence(plot,spec,panels['fit'],digest(fd_impl))
    sel=fd.OUT/'search/selection.json'
    query,*_=fds.stage_banks(plot,'search',spec,q,list(fd.OPTIONS),params,digest(fd_impl),None)
    winner=fd.winner(query['scores'])
    if query['winner']!=winner or query['gains']!=params[winner]:
        raise ValueError('Registered physical FID100 rule differs')
    original=read(parent.OUT/'search/selection.json')
    params=dict(params,secant=params[winner],full=original['points'][original['winners']['full']])
    labels=['secant',CENTER,'full']
    report,*_=fds.stage_banks(plot,'confirm',spec,c,labels,params,digest(fd_impl),digest(sel))
    sec,clock=timing(report,labels,fd.OUT,c,'latency')
    checks['physical_fd']=measured_entry(report,'secant',sec,clock,fd.OUT,base,ref,center_sha)

    fit=polls.accepted_fit(plot,spec,panels['fit'])
    sel=poll.OUT/'search/selection.json'
    query,*_=polls.stage_banks(plot,'search',spec,q,fit['gains'],fit['physical'],None)
    winner=poll.query_winner(query['scores'])
    if (query['winner']!=winner or query['gains']!=query['points'][winner]
            or query['selected_physical']!=query['physical'][winner]):
        raise ValueError('Registered observed endpoint FID100 choice differs')
    report,*_=polls.stage_banks(plot,'confirm',spec,c,query['gains'],query['selected_physical'],digest(sel))
    clock,_=polls.clock_source(plot,report,c)
    checks['observed_poll']=measured_entry(report,poll.POLL,clock['seconds'],parent.ROOT/clock['path'],poll.OUT,base,ref,center_sha)

    sel=local.OUT/'search/selection.json'
    local_fit=read(local.OUT/'fit.json')
    # The fit producer binds the row receipts and measured FID directions. Verify the current producer,
    # including any prospectively identified execution repair, via the same reader as its own panel.
    evidence=loc.direction(plot,panels['fit'],spec)
    points=local.proposals(spec['center'],local_fit['gradient'])
    reason='fit_gate_closed'
    if evidence['advance']:
        labels=[*local.OPTIONS,'full','finite_difference']
        query,*_=loc.stage_measurements(plot,'search',spec,q,points,labels)
        winner=local.winner(query['scores'])
        if query['winner']!=winner or query['gains']!=points[winner]:
            raise ValueError('Registered local FID100 selection differs')
        reason='center_won_search' if winner==CENTER else None
    if reason:
        for stage,p in (('search',sel),('confirm',donepaths[3])):
            if reason=='fit_gate_closed' or stage=='confirm':
                expected=dict(fit=digest(local.OUT/'fit.json'),impl=digest(local.OUT/'evaluation_implementation.json'),
                              stage=stage,manifest=spec['panels'][stage]['manifest'],status=reason,n=0,new_images=0)
                if reason=='center_won_search':
                    expected['selection']=digest(sel)
                if read(p)!=expected:
                    raise ValueError('Missing local closed-gate receipt')
        checks['local_secant']=dict(status=reason,n=0,physical=center_sha,gains=spec['center'],
                                    sources=lock_files([local.OUT/'fit.json',sel,donepaths[3]]))
    else:
        points['local']=points[winner]
        labels=['local',*local.CONTROLS]
        report,*_=loc.stage_measurements(plot,'confirm',spec,c,points,labels,sel)
        sec,clock=timing(report,labels,local.OUT,c,'latency_sha256')
        checks['local_secant']=measured_entry(report,'local',sec,clock,local.OUT,base,ref,center_sha)
    candidates,winner=pick(checks,base_sha,center_sha)
    chosen=candidates[winner] if winner else None
    hashes={BASE:base_sha,CENTER:center_sha}
    if chosen:
        hashes['physical']=chosen['physical']
    common=[parent.OUT/'fit/completion.json', parent.OUT/'search/selection.json',parent.OUT/'confirm/latency.json',
            fd.OUT/'fit/completion.json',poll.OUT/'fit.json',local.OUT/'fit.json',*donepaths]
    return dict(advance=winner is not None,winner=winner,gains=chosen['gains'] if winner else None,candidates=candidates,
                roles={a:a for a in ROLES},weights_sha256=hashes,manifest=plan['confirm_manifest'],reference_sha256=ref,
                full_ste_gate=base,sources=lock_files(common),implementation=impl,protocol=digest(OUT/'protocol.json'),
                alias_rule=digest(OUT/'alias_protocol.json'),training=fit_proof['fit_sha256'])


def bind():
    source=Path(__file__).resolve()
    helpers=[source,Path(full.__file__),Path(previous.__file__),Path(grid.__file__),Path(parent.__file__),
             Path(fd.__file__),Path(local.__file__),Path(poll.__file__)]
    helpers.extend(source.with_name(x+'.py') for x in (
        'plot_pixart_secant','plot_pixart_poll','plot_pixart_local_secant','plot_pixart_trajectory_final'))
    p=OUT/'implementation.json'
    record(p,dict(protocol=digest(OUT/'protocol.json'),aliases=digest(OUT/'alias_protocol.json'),
                  sources=lock_files(helpers)),immutable=True)
    return digest(p)


def selection(plan,spec,panels,impl,create=False):
    p=OUT/'selection.json'
    if not p.exists():
        if not create:
            raise Pending('Awaiting prior physical-FID selection')
        if final_started():
            raise ValueError('Cannot freeze a new candidate after final generation began')
        result=freeze(plan,spec,panels,impl)
        if final_started():
            raise ValueError('Final generation began during candidate validation')
        record(p,dict(**result,frozen_utc=datetime.now(timezone.utc).isoformat(),final_generation_started=False),immutable=True)
    decision=read(p)
    if (decision['implementation']!=impl or decision['protocol']!=digest(OUT/'protocol.json')
            or decision['alias_rule']!=digest(OUT/'alias_protocol.json') or decision['final_generation_started'] is not False):
        raise ValueError('Frozen selection implementation or protocol changed')
    check_sources(decision['sources'])
    for item in decision['candidates'].values():
        check_sources(item['sources'])
    keys=('representative','physically_distinct','individual_gate','passes')
    simple={a:{k:v for k,v in row.items() if k not in keys} for a,row in decision['candidates'].items()}
    candidates,winner=pick(simple,decision['weights_sha256'][BASE],decision['weights_sha256'][CENTER])
    if (candidates!=decision['candidates'] or winner!=decision['winner'] or decision['advance']!=(winner is not None)
            or (winner is not None and (decision['gains']!=candidates[winner]['gains']
                 or decision['weights_sha256']['physical']!=candidates[winner]['physical']))):
        raise ValueError('Final selection differs from validated candidates')
    if not decision['advance']:
        record(OUT/'completion.json',dict(status='not_advanced',n=0,new_images=0,protocol_sha256=digest(OUT/'protocol.json'),
                                          selection_sha256=digest(p)),immutable=True)
    return decision


def reuse_candidate(physical,parent_decision):
    return bool(parent_decision['advance'] and parent_decision['weights_sha256'][parent_decision['roles']['full']]==physical)


def final_public(plan,rows,decision):
    fspec=read(full.OUT/'protocol.json')['spec']
    require_files([previous.OUT/'completion.json', full.OUT/'completion.json'])
    full_gate=read(full.OUT/'selection.json')
    full_done=read(full.OUT/'completion.json')
    if (full_gate!=decision['full_ste_gate'] or full_done['protocol_sha256']!=digest(full.OUT/'protocol.json')
            or full_done['selection_sha256']!=digest(full.OUT/'selection.json')
            or (full_done['status'],full_done['n'])!=(('measured',len(rows)) if full_gate['advance'] else ('not_advanced',0))):
        raise ValueError('Full-STE final source disagrees with its selection or completion')
    final_inputs=lock_files([previous.OUT/(f+'.json') for f in ('protocol','selection','execution','confirmation','completion','latency')]
                             +[full.OUT/'selection.json',full.OUT/'completion.json'])
    cache=parent.ROOT/'artifacts/embeddings/pixart'
    em=parent.objhash([digest(cache/(parent.encoder_cache_key(r)+'.pt')) for r in rows])
    refs=parent.objhash([digest(Path(r['reference_image'])) for r in rows])
    controls,evidence=full.previous_controls(fspec,rows,decision,em,refs)
    original_report=read(previous.OUT/'confirmation.json')
    gridroles=evidence['mapping']
    arms=list(read(previous.OUT/'selection.json')['roles'].values())
    grid.validate_timing(read(previous.OUT/'latency.json'),arms,rows,evidence['source_run'],grid.timing_order(rows,arms))
    sources={a:dict(path=str((previous.OUT/'ordinary/features'/(sa+'.npz')).relative_to(parent.ROOT)),
                    archive=evidence['proof']['feature_sha256'][sa],generation=evidence['source_run'])
             for a,sa in dict(reference='reference',**gridroles).items()}
    scores={a:[v[sa] for v in [original_report['scores'],*original_report['deleted_scores']]] for a,sa in gridroles.items()}
    timing_reused=None
    if reuse_candidate(decision['weights_sha256']['physical'],full_gate):
        import plot_fid_latency as plot
        from plot_pixart_trajectory_final import feature_inputs
        report=read(full.OUT/'confirmation.json')
        ex=read(full.OUT/'execution.json')
        run=digest(full.OUT/'execution.json')
        clock=full.OUT/'latency.json'
        true_roles=full_gate['roles']
        names=list(dict.fromkeys(true_roles.values()))
        if (full_done['run']!=run or full_done['confirmation_sha256']!=digest(full.OUT/'confirmation.json')
                or full_done['latency_sha256']!=digest(clock) or ex['roles']!=report['roles'] or ex['roles']!=true_roles
                or ex['physical']!=full_gate['weights_sha256'] or ex['references']!=refs or ex['embeddings']!=em
                or ex['arms']!=names or ex['ordinary_deployment'] is not True or '5090' not in ex['gpu']
                or ex['final_protocol']!=digest(full.OUT/'protocol.json') or ex['selection_sha256']!=full_done['selection_sha256']
                or report['n']!=len(rows) or report['run']!=run or report['selection_sha256']!=ex['selection_sha256']
                or report['latency_sha256']!=full_done['latency_sha256']):
            raise ValueError('Full-STE final candidate source metadata changed')
        banks,files,sessions=feature_inputs(plot,fspec,rows,full_gate,ex,report)
        name=true_roles['full']
        controls['physical']=banks[name]
        sources['physical']=dict(path=str(files[name].relative_to(parent.ROOT)),archive=report['feature_sha256'][name],
                                 generation=sessions[name])
        if np.array_equal(banks['reference'],controls['reference']):
            scores['physical']=[v[name] for v in [report['scores'],*report['deleted_scores']]]
        role_map={'physical':name,**{k:true_roles[k] for k in (BASE,CENTER,MIXED)}}
        timing_src=read(clock)
        grid.validate_timing(timing_src,names,rows,run,grid.timing_order(rows,names))
        if report['median_seconds']!=timing_src['median_seconds']:
            raise ValueError('Published full-STE FID5000 latency differs from timed samples')
        timing_reused=dict(path=str(clock.relative_to(parent.ROOT)),sha256=digest(clock),run=run,arms=role_map,
                           median_seconds={a:timing_src['median_seconds'][b] for a,b in role_map.items()},reused=True)
        final_inputs.update(lock_files([full.OUT/(f+'.json') for f in ('execution','confirmation','reuse','latency')]))
    return controls,scores,sources,timing_reused,dict(embeddings=em,references=refs,grid=evidence,sources=final_inputs)


def fresh_candidate(rows,run,scorer,deploy):
    folder=OUT/'ordinary'
    arm='physical'
    order=grid.orders(rows,[arm],'physical-FID/final5000')
    receipts=[]
    paths=[]
    for i,r in enumerate(rows):
        receipt=folder/'rows'/(r['filename']+'.json')
        path=folder/'images'/arm/(r['filename']+'.png')
        if path.exists() and not receipt.is_file():
            raise ValueError(f'Unreceipted physical candidate image {path}')
        receipts.append(grid.row_images(folder,r,order[r['id']],run,None if receipt.is_file() else deploy))
        paths.append(path)
        if (i+1)%100==0:
            print('Physical FID5000',i+1,'/',len(rows),flush=True)
    meta=dict(run=run,source=arm,ordered_receipts_sha256=parent.objhash(receipts))
    p=folder/'features'/(arm+'.npz')
    lock=folder/'feature_receipt.json'
    if not p.exists():
        if lock.exists() or deploy is None:
            raise ValueError('Missing previously produced candidate features')
        ev=grid.ImageEvaluator(device='cuda',batch_size=8)
        with grid.score_precision():
            grid.cache_features(p,ev,rows,paths,scorer,meta)
    h=digest(p)
    source=dict(path=str(p.relative_to(parent.ROOT)),archive=h,generation=run)
    bank,_=read_feature(p,rows,h,dict(scorer,**meta,image_hashes=[digest(f) for f in paths]))
    record(lock,dict(meta,order_sha256=parent.objhash(order),source=source),immutable=True)
    return bank,source


def summary(banks,scores,labels):
    sizes=Counter(labels.tolist())
    if (set(sizes)!=set(range(10)) or len(set(sizes.values()))!=1 or set(banks)!=set(ROLES)|{'reference'}
            or any(len(bank)!=len(labels) for bank in banks.values())):
        raise ValueError('Invalid ordinary final reference, candidates or balanced paired groups')
    scores=dict(scores)
    recomputed=[]
    if 'physical' not in scores:
        candidate={'physical':banks['physical']}
        ref=banks['reference']
        subsets=[slice(None),*(labels!=i for i in range(10))]
        scores['physical']=[previous.gaussian_scores(candidate,ref,idx)['physical'] for idx in subsets]
        recomputed=['physical']
    if set(scores)!=set(ROLES) or any(len(v)!=11 for v in scores.values()):
        raise ValueError('Missing full-panel or grouped FID terms')
    for v in scores.values():
        if not np.isfinite([r['fid'] for r in v]).all():
            raise ValueError('Invalid FID in published or newly measured terms')
    sequence=[{a:scores[a][i] for a in ROLES} for i in range(11)]
    contrasts={}
    for ctrl in (CENTER,BASE,MIXED):
        delta=sequence[0]['physical']['fid']-sequence[0][ctrl]['fid']
        d=np.array([v['physical']['fid']-v[ctrl]['fid'] for v in sequence[1:]])
        se=float(np.sqrt(.9*np.square(d-d.mean()).sum()))
        width=float(t.ppf(.975,9))*se
        contrasts['physical_minus_'+ctrl]=dict(candidate='physical',control=ctrl,delta=delta,delete_group_deltas=d.tolist(),
            se=se,approximate_t95=[delta-width,delta+width],primary=ctrl in (CENTER,BASE))
    return dict(scores=sequence[0],deleted_scores=sequence[1:],contrasts=contrasts,
                newly_scored_roles=recomputed,reused_score_roles=[a for a in ROLES if a not in recomputed])


def evaluate(plan,rows,decision):
    if not decision['advance']:
        return
    banks,scores,sources,clock,evidence=final_public(plan,rows,decision)
    fresh='physical' not in banks
    static={BASE:[0.,0.],CENTER:[.5,.5],'physical':decision['gains']}
    weights,aliases,hashes=parent.packed_weights(static)
    if hashes!=decision['weights_sha256'] or len(set(aliases.values()))!=3:
        raise ValueError('Winner or comparator packed differently at final evaluation')
    ex=OUT/'execution.json'
    record(ex,dict(protocol=digest(OUT/'protocol.json'),selection_sha256=digest(OUT/'selection.json'),roles=list(ROLES),
                   packed=hashes,static_gains=static,manifest=plan['final_manifest_sha256'],scorer=plan['scorer'],
                   settings=plan['settings'],sources=evidence,reused_banks=sources,new_arms=['physical'] if fresh else [],
                   ordinary_deployment=True,gpu='NVIDIA GeForce RTX 5090'),immutable=True)
    run=digest(ex)
    done=OUT/'completion.json'
    deploy=None
    if fresh and not done.exists():
        parent.runtime()
        if (grid.bind(read(grid.OUT/'protocol.json'))!=read(full.OUT/'protocol.json')['spec']['grid_implementation']
                or grid.complete_references(rows)!=plan['references']):
            raise ValueError('Native deployment, calibration or reference archive changed')
        deploy=grid.Deployment({a:weights[aliases[a]] for a in static},mixed=True)
    if fresh:
        banks['physical'],sources['physical']=fresh_candidate(rows,run,plan['scorer'],deploy)
    if clock is None:
        p=OUT/'latency.json'
        if deploy is None and not p.is_file():
            raise ValueError('Missing published candidate final timing')
        times=grid.benchmark(OUT,deploy,rows,list(ROLES),run)
        clock=dict(path=str(p.relative_to(parent.ROOT)),sha256=digest(p),run=run,
                   arms=decision['roles'],median_seconds=times,reused=False)
    path=OUT/'confirmation.json'
    context=dict(n=len(rows),run=run,selection_sha256=digest(OUT/'selection.json'),protocol_sha256=digest(OUT/'protocol.json'),
                 roles=decision['roles'],winner=decision['winner'],gains=decision['gains'],packed_sha256=hashes,
                 sources=sources,feature_sha256={a:v['archive'] for a,v in sources.items()},timing=clock,
                 median_seconds=clock['median_seconds'],new_images=len(rows) if fresh else 0,reused_control_images=3*len(rows),
                 reused_winner_images=0 if fresh else len(rows),labels=plan['labels_sha256'])
    if done.is_file():
        old=read(done)
        report=read(path)
        if (old['confirmation_sha256']!=digest(path) or old['selection_sha256']!=context['selection_sha256']
                or old['latency_sha256']!=clock['sha256'] or old['run']!=run or old['status']!='measured'
                or any(report[k]!=v for k,v in context.items())):
            raise ValueError('Published physical FID5000 completion changed')
        return
    measured=summary(banks,scores,parent.groups(rows))
    if path.is_file():
        # Result writing can precede completion by one crash. Keep the published scores and verify them.
        poll.store_result(path,dict(**context,**measured))
    else:
        record(path,dict(**context,**measured),immutable=True)
    record(done,dict(status='measured',n=len(rows),run=run,protocol_sha256=context['protocol_sha256'],
                     selection_sha256=context['selection_sha256'],confirmation_sha256=digest(path),
                     latency_sha256=clock['sha256'],new_images=context['new_images']),immutable=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('register','select','evaluate'))
    stage=p.parse_args().stage
    OUT.mkdir(exist_ok=True,parents=True)
    try:
        with (OUT/'.lock').open('a+b') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            plan,spec,panels,rows=register()
            alias_plan()
            impl=bind()
            if stage!='register':
                decision=selection(plan,spec,panels,impl,create=stage=='select')
                if stage=='evaluate':
                    evaluate(plan,rows,decision)
    except Pending as pending:
        print(pending,flush=True)
        raise SystemExit(75)


if __name__=='__main__':
    main()
