"""Apply the frozen reference-choice FID400 gate, then evaluate the admitted PixArt weights."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

import pixart_line_final5000 as line
import pixart_search_reference_choice as choice
from compare_flux_supervisors import read_feature
from pixart_last_step_fit import read
from pixart_terminal_gradient import digest, record

peer, grid, parent = line.peer, choice.grid, choice.parent
LARGE, MATCHED, BASE, CENTER = choice.LARGE, choice.MATCHED, choice.BASE, choice.CENTER
CONTROLS = (MATCHED,BASE,CENTER)
ROLES = (LARGE,*CONTROLS)
OUT = choice.OUT/'final5000'
PLAN = 'bfa260b014a3c111f1f699ca06066501a145f05a51716452df82173d84d1068a'


def register():
    plan = choice.OUT/'final_plan.json'
    if digest(plan) != PLAN:
        raise ValueError('The frozen reference-choice final gate changed')
    peer.check_sources(read(plan)['sources'])
    path = OUT/'implementation.json'
    record(path,dict(plan=PLAN,sources=peer.lock_files([Path(__file__).resolve(),Path(choice.__file__),
                     Path(line.__file__),Path(peer.__file__),Path(peer.full.__file__),Path(peer.previous.__file__),
                     Path(grid.__file__)])),immutable=True)
    return digest(path)


def gate(physical, fid, seconds):
    if (any(set(v) != set(ROLES) for v in (physical,fid,seconds)) or
            not np.isfinite([*fid.values(),*seconds.values()]).all() or min(seconds.values()) <= 0):
        raise ValueError('Expected four valid FID400 scores and positive timings')
    aliases = [a for a in CONTROLS if physical[a] == physical[LARGE]]
    passed = (not aliases and fid[LARGE] < min(fid[a] for a in CONTROLS)
              and seconds[LARGE] <= 1.05*seconds[BASE])
    return bool(passed), aliases


def select(impl):
    marker = choice.OUT/'confirm/completion.json'
    peer.require_files([marker])
    spec,panels = parent.load()
    origin = choice.register(spec,panels['fit'])
    frozen = choice.select(spec,panels,origin)
    # The marker exists, so the producer reauthenticates on CPU (including same-session timing).
    conf = choice.confirm(spec,panels['confirm'],frozen)
    fid = {a:conf['scores'][a]['fid'] for a in ROLES}
    clock = conf['timing']
    if (conf['status'] != 'measured' or conf['n'] != 400 or conf['selection'] != digest(choice.OUT/'selection.json')
            or not clock['session'] or digest(parent.ROOT/clock['path']) != clock['sha256']):
        raise ValueError('Expected a completed, paired ordinary FID400 decision')
    passed,aliases = gate(conf['physical'],fid,clock['seconds'])
    result = dict(plan=PLAN,impl=impl,validation=digest(marker),search=conf['selection'],roles=conf['roles'],
                  points={a:frozen['points'][v] for a,v in conf['roles'].items()},physical=conf['physical'],
                  fid400=fid,seconds400=clock['seconds'],timing=clock,reference400=conf['reference_sha256'],
                  advance=passed,status='advanced' if passed else 'not_advanced',aliases=aliases)
    path = OUT/'selection.json'
    choice.poll.store_result(path,result)
    if not passed:
        record(OUT/'completion.json',dict(status='not_advanced',n=0,new_images=0,plan=PLAN,selection=digest(path),
                                         aliases=aliases),immutable=True)
    return read(path)


def prior_sources(plan,spec,panels,rows,d):
    """Replay both completed public final programs and find exact physical matches to our four roles."""
    peer.require_files([p/'completion.json' for p in (peer.previous.OUT,peer.full.OUT,peer.OUT)])
    full = read(peer.full.OUT/'selection.json')
    full_hash = full['weights_sha256'][full['roles']['full']]
    target = MATCHED if d['physical'][MATCHED] == full_hash else LARGE
    request = dict(packed={BASE:d['physical'][BASE],CENTER:d['physical'][CENTER],'physical':d['physical'][target]})
    banks,_,sources,clock,evidence,other = line.compare_peer(dict(plan,groups=plan['labels_sha256']),
                                                            spec,panels,rows,request)
    catalog = {d['physical'][a]:(banks[a],sources[a]) for a in (BASE,CENTER)}
    if 'physical' in banks:
        catalog[d['physical'][target]] = banks['physical'],sources['physical']
    if other is not None and other['physical'] in d['physical'].values() and other['physical'] not in catalog:
        s = other['source']
        matrix,_ = read_feature(parent.ROOT/s['path'],rows,s['archive'],plan['scorer'])
        catalog[other['physical']] = matrix,s
    if clock is not None:
        source_hash = {a:d['physical'][a] for a in (BASE,CENTER)}
        source_hash['physical'] = d['physical'][target]
        timed = {h:clock['arms'][k] for k,h in source_hash.items()}
        if set(d['physical'].values()) <= set(timed):
            arms = {a:timed[h] for a,h in d['physical'].items()}
            raw = read(parent.ROOT/clock['path'])
            clock = dict(path=clock['path'],sha256=clock['sha256'],session=clock['run'],arm=arms,
                         seconds={a:raw['median_seconds'][k] for a,k in arms.items()},reused=True)
        else:
            clock = None
    return catalog,banks['reference'],sources['reference'],evidence,clock


def new_banks(rows,names,run,scorer,deploy):
    folder = OUT/'ordinary'
    schedule = grid.orders(rows,names,'reference-choice/final5000')
    receipts = []
    for i,r in enumerate(rows,1):
        receipts.append(grid.row_images(folder,r,schedule[r['id']],run,deploy))
        if deploy is not None and i%100 == 0:
            print('Reference choice FID5000',i,'/',len(rows),'for',names,flush=True)
    ordered = choice.objhash(receipts)
    result = {}
    for name in names:
        archive = folder/'features'/(name+'.npz')
        paths = [folder/'images'/name/(r['filename']+'.png') for r in rows]
        meta = dict(run=run,source=name,ordered_receipts_sha256=ordered)
        if deploy is not None:
            with grid.score_precision():
                grid.cache_features(archive,grid.ImageEvaluator(device='cuda',batch_size=8),rows,paths,scorer,meta)
        source = dict(path=str(archive.relative_to(parent.ROOT)),archive=digest(archive),generation=run)
        matrix,_ = read_feature(archive,rows,source['archive'],dict(scorer,**meta,image_hashes=[digest(p) for p in paths]))
        result[name] = matrix,source
    return result


def evaluate(d):
    if not d['advance']:
        return
    plan,spec,panels,rows = peer.register()
    weights,aliases,physical = parent.packed_weights(d['points'])
    if physical != d['physical']:
        raise ValueError('Different native packed weights at final deployment')
    catalog,ref,refsrc,evidence,timing = prior_sources(plan,spec,panels,rows,d)
    representatives = {}
    rep = {a:representatives.setdefault(h,a) for a,h in physical.items()}
    unique = list(representatives.values())
    needed = [k for k in unique if physical[k] not in catalog]
    ex,done,clock = OUT/'execution.json',OUT/'completion.json',OUT/'latency.json'
    record(ex,dict(plan=PLAN,selection=digest(OUT/'selection.json'),physical=physical,points=d['points'],
                   ordinary_deployment=True,manifest=plan['final_manifest_sha256'],labels=plan['labels_sha256'],
                   scorer=plan['scorer'],settings=plan['settings'],parents=evidence,reference=refsrc,
                   reused={k:catalog[physical[k]][1] for k in unique if k not in needed},fresh=needed),immutable=True)
    run = digest(ex)
    deploy = None
    if not done.exists() and (needed or timing is None and not clock.exists()):
        if (grid.bind(read(grid.OUT/'protocol.json')) != read(peer.full.OUT/'protocol.json')['spec']['grid_implementation']
                or grid.complete_references(rows) != plan['references']):
            raise ValueError('Changed ordinary final deployment or reference archive')
        parent.runtime()
        deploy = grid.Deployment({a:weights[aliases[a]] for a in dict.fromkeys([BASE,*unique])},mixed=False)
    if needed:
        for a,entry in new_banks(rows,needed,run,plan['scorer'],deploy).items():
            catalog[physical[a]] = entry
    if timing is None:
        if deploy is None and not clock.exists():
            raise ValueError('Missing published final timing session')
        secs = grid.benchmark(OUT,deploy,rows,unique,run)
        timing = dict(path=str(clock.relative_to(parent.ROOT)),sha256=digest(clock),session=run,arm=rep,
                      seconds={k:secs[a] for k,a in rep.items()},reused=False)
    report = OUT/'confirmation.json'
    common = dict(plan=PLAN,run=run,selection=digest(OUT/'selection.json'),n=len(rows),roles=d['roles'],physical=physical,
                  manifest=plan['final_manifest_sha256'],labels=plan['labels_sha256'],reference=refsrc,
                  sources={k:catalog[h][1] for k,h in physical.items()},new_images=len(needed)*len(rows),
                  speed_ratio_vs_svd32=timing['seconds'][BASE]/timing['seconds'][LARGE],timing=timing)
    if done.exists():
        saved = read(done)
        if (saved['status'] != 'measured' or saved['confirmation'] != digest(report) or saved['selection'] != common['selection']
                or saved['run'] != run or saved['timing'] != timing['sha256'] or any(read(report)[k]!=v for k,v in common.items())):
            raise ValueError('Final FID report or deployment differs from its completed receipt')
        return
    matrices = {a:catalog[physical[a]][0] for a in unique}
    labels = parent.groups(rows)
    terms = [peer.previous.gaussian_scores(matrices,ref,mask) for mask in [slice(None),*(labels!=j for j in range(10))]]
    curves = {a:[s[b] for s in terms] for a,b in rep.items()}
    contrasts = {a:dict(line.contrast(curves[LARGE],curves[a]),candidate=LARGE,control=a,primary=a==MATCHED) for a in CONTROLS}
    choice.poll.store_result(report,dict(**common,scores={a:v[0] for a,v in curves.items()},
                             deleted_scores=[{a:c[i] for a,c in curves.items()} for i in range(1,11)],contrasts=contrasts))
    record(done,dict(status='measured',n=len(rows),new_images=common['new_images'],plan=PLAN,selection=common['selection'],
                     confirmation=digest(report),timing=timing['sha256'],run=run),immutable=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','select','evaluate'))
    stage = parser.parse_args().stage
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        impl = register()
        if stage != 'register':
            if stage == 'evaluate':
                peer.require_files([OUT/'selection.json'])
            decision = select(impl)
            if stage == 'evaluate':
                evaluate(decision)


if __name__ == '__main__':
    main()
