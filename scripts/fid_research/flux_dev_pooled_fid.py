"""Optimize native FLUX.1-dev gains using 256 actual generated prompts and an independent real bank."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import flux_dev_final5000 as original
import flux_dev_pooled_panel as panel
import flux_dev_pooled_screen as screening
import pixart_kv_fid_search as images
from benchmark_frozen_runs import exclusive
from blackwell_quant.research import flux_dev
from paired_fid_sensitivity import paired_sensitivity
from pixart_poll_winner import store_result
from promote_pixart import complete_references
from search_fid_features import digest, fid_terms
from search_flux_gains import Campaign, save, source_metadata

OUT,SOURCE,BASE=panel.OUT,panel.SOURCE,panel.BASE
read=original.read
UNIT,CHALLENGER,MATCHED,POOLED='unit','challenger','matched','pooled'


def bind():
    paths=[Path(__file__),Path(panel.__file__),Path(screening.__file__),Path(original.__file__),Path(images.__file__)]
    proto=OUT/'protocol.json'
    receipt=dict(protocol=digest(proto),sources={str(p.resolve().relative_to(panel.ROOT)):digest(p) for p in paths})
    save(OUT/'implementation.json',receipt,immutable=True)
    return digest(OUT/'implementation.json')


class NativeGains:
    def __init__(self,study,rows,points):
        exclusive()
        if torch.cuda.get_device_capability()!=(12,0) or '5090' not in torch.cuda.get_device_name():
            raise ValueError('Expected the original SM120 RTX 5090')
        flags=study['generator_tf32']
        torch.backends.cuda.matmul.allow_tf32=flags['matmul']
        torch.backends.cudnn.allow_tf32=flags['cudnn']
        if source_metadata('dev',None)!=study['source']:
            raise ValueError('Native checkpoint or encoder differs from search')
        torch.set_num_threads(4)
        complete_references(rows)
        flux_dev.encode_rows(rows)
        self.study=Campaign(SimpleNamespace(output=OUT,model='dev'),study,study['source'],'official')
        self.points=points
        self.current=None

    def activate(self,arm):
        target=tuple(self.points[arm])
        if self.current!=target:
            self.study.apply(target)
            self.current=target

    def image(self,arm,row):
        if self.current!=tuple(self.points[arm]):
            raise ValueError('Unexpected active native gains')
        return self.study.image(row)


def pooled_scores(before,after,real):
    scores={}
    for arm in (UNIT,CHALLENGER):
        first,second=before[arm],after[arm]
        if first.shape!=second.shape or first.ndim!=2 or not np.isfinite(first).all() or not np.isfinite(second).all():
            raise ValueError('Expected matched, finite half-panel Inception matrices')
        scores[arm]=dict(first=fid_terms(first,real)['fid'],second=fid_terms(second,real)['fid'],
                         pooled=fid_terms(np.concatenate((first,second)),real)['fid'])
    winner=CHALLENGER if scores[CHALLENGER]['pooled']<scores[UNIT]['pooled'] else UNIT
    return scores,winner


def fit(impl):
    frozen,banks,real=screening.screen()
    study=read(SOURCE/'design.json')
    rows=read(OUT/'new_fit128.json')
    points={UNIT:list(BASE),CHALLENGER:frozen['challenger']}
    folder=OUT/'extra128'
    ex=folder/'execution.json'
    old=read(ex) if ex.exists() else {}
    identity=dict(implementation=impl,challenger=digest(OUT/'challenger.json'),points=points,rows=digest(OUT/'new_fit128.json'),
                  ordinary=True,reference=digest(panel.PANELS/'real_fit2500/real_fit2500.json'),scorer=study['feature_policy'],
                  source_design=digest(SOURCE/'design.json'),started_utc=old.get('started_utc',datetime.now(timezone.utc).isoformat()))
    save(ex,identity,immutable=True)
    run=digest(ex)
    done=OUT/'selection.json'
    deploy=None if done.exists() else NativeGains(study,rows,points)
    measured,report=images.measure(folder,rows,list(points),run,study['feature_policy'],deploy)
    before={a:banks[tuple(p)] for a,p in points.items()}
    scores,winner=pooled_scores(before,measured,real)
    chosen=points[winner]
    finished=read(done)['finished_utc'] if done.exists() else datetime.now(timezone.utc).isoformat()
    elapsed=(datetime.fromisoformat(finished)-datetime.fromisoformat(identity['started_utc'])).total_seconds()
    store_result(done,dict(implementation=impl,run=run,challenger=digest(OUT/'challenger.json'),manifest=identity['rows'],
                           points=points,scores=scores,winner=winner,gains=chosen,n=256,real_n=len(real),new_images=2*len(rows),
                           new_bank=report,first_bank={a:next(v['features_sha256'] for v in frozen['points'] if v['gains']==p) for a,p in points.items()},
                           finished_utc=finished,elapsed_wall_seconds_including_restarts=elapsed))
    print('Pooled training FID256 / real2500',scores,'froze',chosen,flush=True)
    return read(done)


def prior_panel(study,rows,search):
    chosen=read(SOURCE/'selection.json')['chosen']
    score=read(SOURCE/'confirmation.json')
    original_timing=read(SOURCE/'latency.json')['measurements']['official']
    if score['selection_sha256']!=digest(SOURCE/'selection.json') or score['chosen']['gains']!=chosen:
        raise ValueError('Original development model changed')
    ref,refsig=original.reference(SOURCE,study,'confirm',rows)
    points={UNIT:list(BASE),MATCHED:chosen}
    banks,paths,seconds={},{},{}
    for key,point in points.items():
        role=tuple(point)
        expected=score['controls']['official'] if key==UNIT else score['chosen']
        if role not in banks:
            banks[role]=original.verified_features(SOURCE,study,'confirm',point,rows,expected,ref,refsig)
            folder=SOURCE/'official/confirm'/original.label(point)
            paths[role]=dict(path=str((folder/'features.npz').relative_to(panel.ROOT)),sha256=expected['features_sha256'])
        timing_key='baseline' if role==BASE else 'chosen'
        seconds[key]=original.timing_value(original_timing[timing_key],point,search)
    return points,banks,paths,seconds,ref,refsig


def confirm(impl):
    selected=fit(impl)  # With the frozen selection, this revalidates existing images on CPU.
    study=read(SOURCE/'design.json')
    rows=read(Path(study['confirm']['path']))[:256]
    search=read(Path(study['search']['path']))[:128]
    points,banks,paths,seconds,ref,refsig=prior_panel(study,rows,search)
    points[POOLED]=selected['gains']
    role=tuple(points[POOLED])
    need=role not in banks
    folder=OUT/'confirm'
    ex=folder/'execution.json'
    save(ex,dict(implementation=impl,selection=digest(OUT/'selection.json'),source_confirmation=digest(SOURCE/'confirmation.json'),
                 source_clock=digest(SOURCE/'latency.json'),points=points,manifest=study['confirm']['selected_rows_sha256'],
                 reference=refsig,new_quality_arms=[POOLED] if need else [],ordinary=True),immutable=True)
    run=digest(ex)
    done=OUT/'completion.json'
    if need:
        deploy=None if done.exists() else NativeGains(study,rows,points)
        fresh,receipt=images.measure(folder,rows,[POOLED],run,study['feature_policy'],deploy)
        if not np.allclose(fresh['reference'],ref,rtol=1e-4,atol=1e-3):
            raise ValueError('Independently re-extracted clean-Inception references differ')
        banks[role]=fresh[POOLED]
        paths[role]=dict(path=str((folder/'features'/(POOLED+'.npz')).relative_to(panel.ROOT)),sha256=receipt['feature_sha256'][POOLED])
        by_point={}
        roles={k:by_point.setdefault(tuple(p),k) for k,p in points.items()}
        timing=images.benchmark(folder,deploy,search,list(by_point.values()),run)
        seconds={k:timing[name] for k,name in roles.items()}
        clockpath=folder/'latency.json'
    else:
        seconds[POOLED]=seconds[UNIT if role==BASE else MATCHED]
        clockpath=SOURCE/'latency.json'
    scores={k:fid_terms(banks[tuple(p)],ref)['fid'] for k,p in points.items()}
    sources={k:paths[tuple(p)] for k,p in points.items()}
    contrasts={k:paired_sensitivity(banks[role],banks[tuple(points[k])],ref,8,20261207) for k in (UNIT,MATCHED)}
    store_result(done,dict(status='measured',run=run,n=len(rows),points=points,scores=scores,median_seconds=seconds,sources=sources,
                           contrasts=contrasts,new_images=len(rows) if need else 0,reference=refsig,selection=digest(OUT/'selection.json'),
                           clock=str(clockpath.relative_to(panel.ROOT)),clock_sha256=digest(clockpath),reused_latency=not need))
    print('Ordinary pooled-choice FID256',scores,'seconds',seconds,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','screen','fit','confirm'))
    cmd=parser.parse_args().stage
    panel.register()
    with (OUT/'.run.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        impl=bind()
        if cmd=='screen':
            print(screening.screen()[0]['challenger'])
        elif cmd=='fit':
            fit(impl)
        elif cmd=='confirm':
            if not (OUT/'selection.json').exists():
                raise ValueError('Freeze the pooled training selection before confirmation')
            confirm(impl)
