"""Test the FID140 coordinate winner against its physical search anchor and SVD32 on final5000."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path

import numpy as np
import torch

import pixart_pooled_coordinate as fit
import pixart_pooled_coordinate_confirm as panel
import pixart_reference_final5000 as previous
from pixart_terminal_gradient import digest, record

peer, grid, parent = previous.peer, panel.grid, panel.parent
read = fit.read
BASE, CENTER, ANCHOR, SECANT, CANDIDATE = panel.BASE, panel.CENTER, panel.ANCHOR, panel.SECANT, panel.CANDIDATE
CONTROLS = (ANCHOR, CENTER, BASE, SECANT)
FINAL = (CANDIDATE,ANCHOR,BASE)
OUT = fit.OUT/'final5000'


def register():
    if digest(fit.OUT/'design.json') != fit.DESIGN:
        raise ValueError('The original FID140 search and final gate changed')
    source = peer.lock_files([Path(__file__).resolve(),Path(fit.__file__),Path(panel.__file__),Path(previous.__file__),
                              Path(previous.line.__file__),Path(peer.__file__),Path(grid.__file__),Path(peer.previous.__file__),
                              fit.OUT/'implementation.json',peer.full.OUT/'protocol.json',peer.previous.OUT/'protocol.json'])
    path = OUT/'implementation.json'
    date = read(path)['registered_utc'] if path.exists() else datetime.now(timezone.utc).isoformat()
    record(path,dict(design=fit.DESIGN,registered_utc=date,sources=source),immutable=True)
    return digest(path)


def gate(physical, fid, seconds):
    roles = set((CANDIDATE,*CONTROLS))
    if (any(set(x)!=roles for x in (physical,fid,seconds)) or not np.isfinite([*fid.values(),*seconds.values()]).all()
            or min(seconds.values())<=0):
        raise ValueError('Expected valid ordinary FID and jointly timed latency for all five weights')
    return bool(all(physical[CANDIDATE]!=physical[k] and fid[CANDIDATE]<fid[k] for k in CONTROLS)
                and seconds[CANDIDATE]<=1.05*seconds[BASE])


def select(impl):
    marker = fit.OUT/'fit.json'
    peer.require_files([marker])
    trained = fit.verify_fit()
    evidence = dict(impl=impl,design=fit.DESIGN,fit=digest(marker),gains=trained['gains'],
                    chosen=trained['selected_physical'],anchor=trained['anchor_physical'],fit_fid140=trained['fid'])
    if not trained['advance']:
        if trained['selected_physical'] != trained['anchor_physical']:
            raise ValueError('Rejected FID140 candidate must retain its anchor weights')
        d = dict(**evidence,advance=False,status='not_advanced',reason='original FID140 anchor retained')
    else:
        marker = fit.OUT/'confirm/completion.json'
        peer.require_files([marker])
        spec,panels = parent.load()
        panel.confirm(spec,panels['confirm'],trained)
        conf = read(marker)
        clock = conf['timing']
        if (conf['status']!='measured' or (conf['n'],conf['real_n'])!=(400,400)
                or not clock['session'] or digest(parent.ROOT/clock['path'])!=clock['sha256']
                or conf['points'][ANCHOR]!=[.5,.375] or conf['physical'][CANDIDATE]!=trained['selected_physical']):
            raise ValueError('Expected matched ordinary FID400 and the actual FID140 winner')
        fid = {k:v['fid'] for k,v in conf['scores'].items()}
        passed = gate(conf['physical'],fid,clock['seconds'])
        d = dict(**evidence,advance=passed,status='advanced' if passed else 'not_advanced',validation=digest(marker),
                 points=conf['points'],physical=conf['physical'],fid400=fid,timing400=clock,reference400=conf['reference_sha256'])
    path = OUT/'selection.json'
    if d['advance'] and not path.exists() and any((root/'confirmation.json').exists()
            for root in (peer.previous.OUT,peer.full.OUT,peer.OUT)):
        raise ValueError('Admit the frozen coordinate candidate before common final measurements are published')
    fit.pool.poll.store_result(path,d)
    if not d['advance']:
        record(OUT/'completion.json',dict(status='not_advanced',n=0,new_images=0,selection=digest(path),design=fit.DESIGN),
               immutable=True)
    return read(path)


def prior(plan,spec,panels,rows,d):
    # Both possible non-grid banks are looked up by packed hash. Never substitute the grid center for the anchor.
    names = {previous.LARGE:CANDIDATE,previous.MATCHED:ANCHOR,BASE:BASE,CENTER:CENTER}
    roles = {k:d['physical'][a] for k,a in names.items()}
    banks,real,reference,proof,clock = previous.prior_sources(plan,spec,panels,rows,dict(physical=roles))
    if clock is not None:
        inv = {v:k for k,v in names.items()}
        clock = dict(clock,arm={a:clock['arm'][inv[a]] for a in FINAL},seconds={a:clock['seconds'][inv[a]] for a in FINAL})
    return banks,real,reference,proof,clock


def evaluate(d):
    if not d['advance']:
        return
    plan,spec,panels,rows = peer.register()
    banks,real,reference,proof,clock = prior(plan,spec,panels,rows,d)
    weights,aliases,physical = parent.packed_weights(d['points'])
    if physical != d['physical'] or physical[ANCHOR] != d['anchor'] or physical[CANDIDATE] != d['chosen']:
        raise ValueError('Final coordinate winner or its FID140 anchor packed differently')
    needed = [a for a in FINAL if physical[a] not in banks]
    ex,done = OUT/'execution.json',OUT/'completion.json'
    record(ex,dict(impl=d['impl'],selection=digest(OUT/'selection.json'),design=fit.DESIGN,new_arms=needed,
                   physical={a:physical[a] for a in FINAL},points={a:d['points'][a] for a in FINAL},ordinary=True,
                   scorer=plan['scorer'],settings=plan['settings'],manifest=plan['final_manifest_sha256'],
                   labels=plan['labels_sha256'],reference=reference,sources=proof),immutable=True)
    run = digest(ex)
    deploy = None
    clockpath = OUT/'latency.json'
    if not done.exists() and (needed or (clock is None and not clockpath.exists())):
        if (grid.bind(read(grid.OUT/'protocol.json'))!=read(peer.full.OUT/'protocol.json')['spec']['grid_implementation']
                or grid.complete_references(rows)!=plan['references']):
            raise ValueError('Changed normal final deployment or real image archive')
        parent.runtime()
        deploy = grid.Deployment({a:weights[aliases[a]] for a in FINAL},mixed=False)
    if needed:
        folder = OUT/'ordinary'
        fresh,meta = grid.measure(folder,rows,needed,run,plan['scorer'],deploy)
        for a in needed:
            banks[physical[a]] = fresh[a],dict(path=str((folder/'features'/(a+'.npz')).relative_to(parent.ROOT)),
                                               archive=meta['feature_sha256'][a],generation=run)
    if clock is None:
        if deploy is None and not clockpath.exists():
            raise ValueError('Missing published joint final5000 timing')
        seconds = grid.benchmark(OUT,deploy,rows,list(FINAL),run)
        clock = dict(path=str(clockpath.relative_to(parent.ROOT)),sha256=digest(clockpath),session=run,
                     seconds=seconds,arm={a:a for a in FINAL},reused=False)
    report = OUT/'confirmation.json'
    details = dict(n=len(rows),run=run,selection=digest(OUT/'selection.json'),manifest=plan['final_manifest_sha256'],
                   labels=plan['labels_sha256'],new_images=len(needed)*len(rows),physical={a:physical[a] for a in FINAL},
                   points={a:d['points'][a] for a in FINAL},sources={a:banks[physical[a]][1] for a in FINAL},
                   reference=reference,timing=clock,speedup_vs_svd32=clock['seconds'][BASE]/clock['seconds'][CANDIDATE])
    end = dict(status='measured',n=len(rows),new_images=details['new_images'],run=run,
               selection=details['selection'],timing=clock['sha256'])
    if done.exists():
        saved = read(report)
        if read(done)!=dict(**end,confirmation=digest(report)) or any(saved[k]!=v for k,v in details.items()):
            raise ValueError('Final paired FID report changed')
        return
    matrices = {a:banks[physical[a]][0] for a in FINAL}
    labels = parent.groups(rows)
    curve = [peer.previous.gaussian_scores(matrices,real,ix) for ix in [slice(None),*(labels!=i for i in range(10))]]
    differences = {a:dict(previous.line.contrast([v[CANDIDATE] for v in curve],[v[a] for v in curve]),
                          candidate=CANDIDATE,control=a,primary=a==ANCHOR) for a in (ANCHOR,BASE)}
    fit.pool.poll.store_result(report,dict(**details,scores=curve[0],deleted_scores=curve[1:],contrasts=differences))
    record(done,dict(**end,confirmation=digest(report)),immutable=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','select','evaluate'))
    stage = parser.parse_args().stage
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        impl = register()
        if stage!='register':
            if stage=='evaluate':
                peer.require_files([OUT/'selection.json'])
            d = select(impl)
            if stage=='evaluate':
                evaluate(d)


if __name__=='__main__':
    main()
