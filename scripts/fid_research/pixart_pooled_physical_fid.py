"""Pool two existing native fixed-reduction panels for measured FID140 and ordinary FID400."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path

import numpy as np

from audit_next_round_data import lexical
from compare_flux_supervisors import read_feature
import pixart_physical_line_search as line
from pixart_last_step_fit import read
from pixart_terminal_gradient import digest,record
from search_fid_features import fid_terms

parent,grid,poll,fd,data=line.parent,line.grid,line.poll,line.fd,line.data
BASE,CENTER,PRIOR,LINE=parent.BASE,line.CENTER,line.PRIOR,line.LINE
POOL='pooled'
ELIGIBLE=(CENTER,PRIOR,LINE)
ROLES=(POOL,LINE,PRIOR,CENTER,BASE)
OUT=parent.OUT.parent/'trajectory_pooled_fid_v1'
SAMPLING=OUT.parent/'trajectory_gain_sampling_v1/result.json'


def require_panels(fit,query,holdout,real):
    groups=(fit,query,holdout,real)
    if tuple(map(len,groups))!=(40,100,400,2500):
        raise ValueError('Wrong FID140, ordinary FID400 or authentic reference panel')
    rows=sum((list(group) for group in groups),[])
    if (len({r['id'] for r in rows})!=len(rows)
            or len({lexical(r['prompt']) for r in rows})!=len(rows)):
        raise ValueError('Selection, evaluation and real panels require disjoint IDs and canonical texts')


def register():
    spec,panels=line.load()
    real=read(data.REAL/'manifest.json')
    require_panels(panels['fit'],panels['search'],panels['confirm'],real)
    plan=dict(eligible=list(ELIGIBLE),confirm_roles=list(ROLES),panels=spec['panels'],scorer=spec['scorer'],settings=spec['settings'],
        real_manifest=digest(data.REAL/'manifest.json'),real_features=read(fd.OUT/'fit/completion.json')['real_features'],
        real2500=spec['real2500'],physical_protocol=digest(fd.OUT/'protocol.json'),line_protocol=digest(line.OUT/'protocol.json'),
        line_impl=digest(line.OUT/'implementation.json'),prior_poll=digest(poll.OUT/'fit.json'),
        sampling_evidence=digest(SAMPLING),fit_n=40,query_n=100,real_n=2500,confirm_n=400,
        design='Designed after the original FID40 and crossed sample-size measurements, before the new FID100 or FID400 outcomes. '
               'At each packed candidate, concatenate its 40 original fixed-order training features followed by its disjoint 100 fixed-order search features. '
               'Use actual complete images at identical native weights and the single immutable authentic-real2500. Select the first minimum measured FID140 in eligible order. '
               'Center, the original pre-rerank best measured FID40 axial endpoint and the pre-rerank best continued-line endpoint are the only eligible configurations. '
               'The 40 rows informed both proposals. FID140 is adaptive training, FID100 also participates in selection, and only ordinary FID400 evaluates generalization.',
        validation='Process the same ordinary 400 rows and canonical ordinary reference as the line, prior-poll and original SVD32 reports. '
                   'Borrow only measured banks at matching complete physical hashes and reference metadata. Render only a missing pooled winner. '
                   'Prefer verified same-session interleaved timing covering every distinct physical weight: line first, prior poll, physical FD, original parent. '
                   'Otherwise time all distinct compared weights jointly in a fresh 3-warmup/10-timed block. Report aliases, individual paired FID contrasts and actual clock.',
        budgets=dict(new_training_images=0,max_new_confirmation_images=400))
    path=OUT/'protocol.json'
    if path.exists():
        if read(path)['plan']!=plan:
            raise ValueError('Pooled physical protocol changed')
    else:
        if any((r/s/f).exists() for r in (parent.OUT,fd.OUT,poll.OUT,line.OUT,OUT)
               for s,f in (('search','execution.json'),('search','selection.json'),('confirm','execution.json'),('confirm','completion.json'))):
            raise ValueError('Register pooled training before any new FID100/400 results')
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),plan=plan),immutable=True)
    return spec,panels


class Pending(RuntimeError):
    pass


def need(p):
    if not p.is_file():
        raise Pending('Awaiting '+str(p))


def bind():
    paths=[Path(__file__),Path(line.__file__),Path(data.__file__),Path(poll.__file__),Path(fd.__file__),
           Path(parent.__file__),Path(grid.__file__),Path(poll.ev.__file__),parent.ROOT/'scripts/search_fid_features.py']
    p=OUT/'implementation.json'
    record(p,dict(protocol=digest(OUT/'protocol.json'),
                  sources={str(x.resolve().relative_to(parent.ROOT)):digest(x) for x in paths}),immutable=True)
    return digest(p)


def load_line_stage(stage,spec,rows):
    path=line.OUT/stage/('selection.json' if stage=='search' else 'completion.json')
    need(path)
    # A measured source must be complete before its readback. Neither stage can construct a new
    # deployment when its receipt exists. A missing or inconsistent row/feature then raises.
    need(poll.OUT/stage/('selection.json' if stage=='search' else 'completion.json'))
    line.evaluate(stage,spec,rows,digest(line.OUT/'implementation.json'))
    report=read(path)
    ex=read(path.parent/'execution.json')
    if (report['status']!='measured' or report['n']!=len(rows) or report['run']!=digest(path.parent/'execution.json')
            or report['manifest']!=spec['panels'][stage]['manifest'] or report['fixed_reduction']!=(stage=='search')
            or report['reference_policy']!=spec['scorer'] or ex['embeddings']!=line.embedding_receipt(rows)):
        raise ValueError('Line image banks differ from the required deployment, embeddings or panel')
    return report


def feature(path,rows,checksum,policy):
    mat,meta=read_feature(path,rows,checksum,policy)
    hashes=meta['image_hashes']
    if mat.shape!=(len(rows),2048) or mat.dtype!=np.float32 or not np.isfinite(mat).all() or len(hashes)!=len(rows):
        raise ValueError('Incomplete measured feature bank')
    return mat,dict(archive=str(path.relative_to(parent.ROOT)),archive_sha256=checksum,images_sha256=line.objhash(hashes),
                    features_sha256=data.array_sha(mat),image_run=meta.get('run'))


def sources40(spec,rows,info):
    center,probes,source=data.physical_banks(read(data.OUT/'design.json'),rows)
    prior=read(poll.OUT/'fit.json')
    original={CENTER:center,**probes}
    catalog={}
    for a in (CENTER,prior['winner'],info['winner']):
        if a not in original:
            continue
        if a==CENTER:
            path=parent.OUT/'fit_center_features.npz'
            sha=prior['center_feature_archive']
        else:
            path=fd.OUT/'fit/features'/(a+'.npz')
            sha=prior['endpoint_feature_archives'][a]
        # The shared center feature archive bears an image_hashes list but no per-probe run.
        mat,receipt=feature(path,rows,sha,spec['scorer'])
        if not np.array_equal(mat,original[a]):
            raise ValueError('Line and original physical FID40 features differ')
        catalog[prior['physical'][a]]=mat,receipt
    if info['physical'] not in catalog:
        match=next((item for item in info['observations'] if item['physical']==info['physical']),None)
        if match is None:
            raise ValueError('Selected FID40 configuration has no actual observations')
        p=parent.ROOT/match['archive']
        mat,receipt=feature(p,rows,match['archive_sha256'],spec['scorer'])
        trial=p.parent.parent
        key=p.stem
        identity=digest(trial/'execution.json')
        receipts,images=data.measured_images(trial,rows,identity,[key])
        meta=dict(spec['scorer'],run=identity,source=key,physical_sha256=info['physical'],
                  ordered_receipts_sha256=receipts,image_hashes=images[key])
        checked=data.checked_feature(p,rows,match['archive_sha256'],meta)
        if not np.array_equal(mat,checked) or receipt['features_sha256']!=match['features_sha256']:
            raise ValueError('Refined FID40 feature bank disagrees with its rendered training images')
        catalog[info['physical']]=mat,receipt
    return catalog,source


def scored_points(arms,physical,fit,query,real):
    by_hash={}
    results={}
    for a in arms:
        h=physical[a]
        if h not in by_hash:
            x,z=fit[h],query[h]
            pooled=np.concatenate([x,z],axis=0)
            by_hash[h]=dict(fid40_real2500=fid_terms(x,real)['fid'],fid100_real2500=fid_terms(z,real)['fid'],
                            fid140_real2500=fid_terms(pooled,real)['fid'],pooled_features_sha256=data.array_sha(pooled))
        results[a]=by_hash[h]
    winner=min(arms,key=lambda a:results[a]['fid140_real2500'])
    return results,winner


def select(spec,panels,impl):
    from collections import Counter
    fit_rows,query=panels['fit'],panels['search']
    report=load_line_stage('search',spec,query)
    if report['winner']!=line.search_winner(report['scores']) or report['eligible']!=list(ELIGIBLE):
        raise ValueError('Unpooled FID100 comparison differs from the authenticated line policy')
    info=line.validated_fit(digest(line.OUT/'implementation.json'))
    poll_fit=read(poll.OUT/'fit.json')
    points={CENTER:spec['center'],PRIOR:poll_fit['gains'],LINE:info['gains']}
    _,_,packed=parent.packed_weights({BASE:[0.,0.],**points})
    if any(report['points'][a]!=points[a] or report['physical'][a]!=packed[a] for a in ELIGIBLE):
        raise ValueError('Scored line-search archives do not belong to all three pre-rerank physical candidates')
    catalog40,origin=sources40(spec,fit_rows,info)
    vals40={h:p[0] for h,p in catalog40.items()}
    vals100,proof={},{}
    for a in ELIGIBLE:
        sig=packed[a]
        src=report['sources'][a]
        p=parent.ROOT/src['features']
        mat,receipt=feature(p,query,src['feature_sha256'],spec['scorer'])
        if src['physical']!=sig or (sig in vals100 and not np.array_equal(vals100[sig],mat)):
            raise ValueError('Differing FID100 observations for a shared packed checkpoint')
        vals100[sig]=mat
        proof[a]=dict(fit=catalog40[sig][1],query=receipt)
    real=data.training_reference(fit_rows+query+panels['confirm'])
    if data.array_sha(real)!=origin['real_features'] or info['real_features']!=origin['real_features']:
        raise ValueError('Changed authentic FID140 reference')
    scores,winner=scored_points(ELIGIBLE,packed,vals40,vals100,real)
    for a,previous in zip(ELIGIBLE,(info['center_fid'],info['prior_fid'],info['fid']),strict=True):
        if abs(scores[a]['fid40_real2500']-previous)>1.e-7:
            raise ValueError('Authentic reference FID40 changed')
    # Keep separate role dictionaries when identical packed checkpoints alias one another.
    scores={a:dict(scores[a],fid100_matched=report['scores'][a]['fid']) for a in ELIGIBLE}
    chosen=scores[winner]['fid140_real2500']
    q=OUT/'selection.json'
    frozen=read(q)['frozen_utc'] if q.exists() else datetime.now(timezone.utc).isoformat()
    receipt=dict(status='selected',implementation=impl,protocol=digest(OUT/'protocol.json'),ordered_candidates=list(ELIGIBLE),
        physical={a:packed[a] for a in ELIGIBLE},points=points,real_features=data.array_sha(real),n=140,n40=40,n100=100,
        real_n=len(real),manifests={k:spec['panels'][k]['manifest'] for k in ('fit','search')},
        ordered_ids_and_seeds=line.objhash([[r['id'],r['seed']] for r in fit_rows+query]),category_counts=dict(Counter(r['category'] for r in fit_rows+query)),
        fit=digest(line.OUT/'fit.json'),query=digest(line.OUT/'search/selection.json'),sources=proof,scores=scores,winner=winner,
        gains=points[winner],selected_physical=packed[winner],unpooled_winner=report['winner'],fid=chosen,new_images=0,
        reused_images=140*len(set(packed[a] for a in ELIGIBLE)),frozen_utc=frozen)
    poll.store_result(q,receipt)
    return read(q)


def covered_clock(rows,physical,timing,source_hashes):
    by_hash={h:a for a,h in source_hashes.items()}
    if not set(physical.values())<=set(by_hash):
        return None
    p=parent.ROOT/timing['path']
    if digest(p)!=timing['sha256']:
        raise ValueError('Reported timing archive changed')
    clock=read(p)
    arms=list(clock['samples'])
    grid.validate_timing(clock,arms,rows,timing['session'],grid.timing_order(rows,arms))
    mapping={key:timing['arm'][by_hash[h]] for key,h in physical.items()}
    seconds={a:clock['median_seconds'][b] for a,b in mapping.items()}
    if any(seconds[a]!=timing['seconds'][by_hash[h]] for a,h in physical.items()):
        raise ValueError('Published gain timing does not recover the verified session medians')
    return dict(path=timing['path'],sha256=timing['sha256'],session=timing['session'],arm=mapping,seconds=seconds,
                new_warmup_calls=0,new_timed_calls=0,reused=True)


def ordinary_clock(rows,physical,line_report,prior):
    for report in (line_report,prior):
        found=covered_clock(rows,physical,report['timing'],report['physical'])
        if found is not None:
            return found
    for source in (fd.OUT,parent.OUT):
        found=poll.borrowed_clock(source,rows,physical)
        if found is not None:
            return dict(found,reused=True)
    return None


def ordinary_pooled(rows,run,spec,deploy,physical):
    folder=OUT/'confirm'
    paths,receipts=[],[]
    for r in rows:
        p=folder/'images'/POOL/(r['filename']+'.png')
        row_path=folder/'rows'/(r['filename']+'.json')
        if p.exists() and not row_path.exists():
            raise ValueError('Unreceipted ordinary physical image')
        receipts.append(grid.row_images(folder,r,[POOL],run,None if row_path.exists() else deploy))
        paths.append(p)
    meta=dict(run=run,source=POOL,ordered_receipts_sha256=line.objhash(receipts),physical_sha256=physical)
    path=folder/'features'/(POOL+'.npz')
    marker=folder/'feature_receipt.json'
    if not path.exists():
        if deploy is None or marker.exists():
            raise ValueError('Missing frozen ordinary pooled image features')
        ev=grid.ImageEvaluator(device='cuda',batch_size=8)
        with grid.score_precision():
            grid.cache_features(path,ev,rows,paths,spec['scorer'],meta)
    sig=digest(path)
    mat,_=feature(path,rows,sig,dict(spec['scorer'],**meta,image_hashes=[digest(p) for p in paths]))
    record(marker,dict(**meta,archive_sha256=sig),immutable=True)
    return mat,folder,POOL,sig


def route_winner(physical,catalog):
    missing=[a for a in ROLES if physical[a] not in catalog]
    if any(a!=POOL for a in missing):
        raise ValueError('A required previously published ordinary comparison is missing')
    reps={}
    mapping={a:reps.setdefault(physical[a],a) for a in ROLES}
    return missing,list(reps.values()),mapping


def confirm(spec,panels,impl):
    need(OUT/'selection.json')
    path=OUT/'selection.json'
    chosen=select(spec,panels,impl)
    rows=panels['confirm']
    report=load_line_stage('confirm',spec,rows)
    catalog,reference,refhash,_,peers,prior=line.add_prior_banks('confirm',spec,rows,line.embedding_receipt(rows))
    for a in line.EVAL_ROLES:
        h=report['physical'][a]
        src=report['sources'][a]
        p=parent.ROOT/src['features']
        mat,_=feature(p,rows,src['feature_sha256'],spec['scorer'])
        if (src['physical']!=h or (h in catalog and not np.array_equal(catalog[h][0],mat))
                or abs(fid_terms(mat,reference)['fid']-report['scores'][a]['fid'])>1.e-7):
            raise ValueError('Line ordinary comparison bank or published FID changed')
        catalog[h]=mat,p.parent.parent,p.stem,src['feature_sha256']
    points={POOL:chosen['gains'],LINE:report['points'][LINE],PRIOR:report['points'][PRIOR],CENTER:spec['center'],BASE:[0.,0.]}
    weights,aliases,physical=parent.packed_weights(points)
    parent_report=read(parent.OUT/'confirm/completion.json')
    if (report['reference_sha256']!=refhash or parent_report['feature_sha256']['reference']!=refhash
            or any(physical[a]!=report['physical'][a] for a in (LINE,PRIOR,CENTER))
            or physical[POOL]!=chosen['selected_physical'] or parent_report['roles'][BASE]!=BASE
            or parent_report['feature_sha256'][BASE]!=catalog[physical[BASE]][3]):
        raise ValueError('Inconsistent ordinary reference, baseline, or fixed weights')
    missing,arms,routing=route_winner(physical,catalog)
    timing=ordinary_clock(rows,physical,report,prior) if not missing else None
    folder=OUT/'confirm'
    ex=folder/'execution.json'
    record(ex,dict(impl=impl,selection=digest(path),line_completion=digest(line.OUT/'confirm/completion.json'),peers=peers,
                   manifest=spec['panels']['confirm']['manifest'],embeddings=line.embedding_receipt(rows),
                   reference_sha256=refhash,reference_policy=spec['scorer'],ordinary=True,points=points,
                   physical=physical,generated=missing,paired_unique_arms=arms),immutable=True)
    run=digest(ex)
    done=folder/'completion.json'
    deploy=None
    if (missing or timing is None) and not done.exists():
        parent.runtime()
        deploy=grid.Deployment({a:weights[aliases[a]] for a in ROLES},mixed=False)
    if missing:
        catalog[physical[POOL]]=ordinary_pooled(rows,run,spec,deploy,physical[POOL])
    if timing is None:
        if done.is_file() and not (folder/'latency.json').is_file():
            raise ValueError('Missing published joint timing session')
        times=grid.benchmark(folder,deploy,rows,arms,run)
        timing=dict(path=str((folder/'latency.json').relative_to(parent.ROOT)),sha256=digest(folder/'latency.json'),
                    session=run,arm=routing,seconds={a:times[b] for a,b in routing.items()},reused=False,
                    new_warmup_calls=3*len(arms),new_timed_calls=10*len(arms))
    banks={a:catalog[physical[a]][0] for a in ROLES}
    scores={a:fid_terms(mat,reference) for a,mat in banks.items()}
    sources={}
    for a,h in physical.items():
        _,sf,role,sha=catalog[h]
        sources[a]=dict(physical=h,features=str((sf/'features'/(role+'.npz')).relative_to(parent.ROOT)),feature_sha256=sha)
    intervals={a:poll.paired_estimates(banks[POOL],banks[a],reference,parent.groups(rows)) for a in ROLES if a!=POOL}
    receipt=dict(status='measured',n=len(rows),run=run,impl=impl,selection=digest(path),line_completion=digest(line.OUT/'confirm/completion.json'),
                 peers=peers,points=points,physical=physical,roles=routing,sources=sources,scores=scores,
                 reference_sha256=refhash,new_images=len(missing)*len(rows),timing=timing,contrasts=intervals)
    poll.store_result(done,receipt)
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('register','select','confirm'))
    action=p.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    try:
        with (OUT/'.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            spec,panels=register()
            impl=bind()
            if action=='select':
                s=select(spec,panels,impl)
                print('Measured FID140 winner',s['winner'],s['gains'],s['fid'],flush=True)
            elif action=='confirm':
                s=confirm(spec,panels,impl)
                print('Ordinary FID400',s['scores'][POOL]['fid'],s['timing']['seconds'][POOL],flush=True)
    except Pending as e:
        print(e,flush=True)
        raise SystemExit(75)


if __name__=='__main__':
    main()
