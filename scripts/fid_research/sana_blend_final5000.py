"""Evaluate the eligible image-FID-selected terminal blend on the common SANA panel."""
import argparse
from contextlib import nullcontext
import fcntl
import math
from pathlib import Path

import numpy as np

from atomic_metadata import atomic_write_text
from sana_masked_kv_final5000 import estimates
import sana_blend_image_holdout as holdout
import sana_blend_image_search as search
import sana_public_velocity_final5000 as reference

ROOT = holdout.ROOT
OUT = holdout.OUT.parent/'terminal_blend_final5000_v1'
GATE = 'a8f8c0eea671518cf6a59e460a0c03c09dff9a6a84b5f029a910b26888353d6d'
read, digest, require, freeze, objhash = holdout.read, holdout.digest, holdout.require, holdout.freeze, holdout.objhash
study = holdout.study


def prepare():
    gate = read(OUT/'gate.json')
    require(digest(OUT/'gate.json') == GATE and all(digest(ROOT/p)==h for p,h in gate['sources'].items()),
            'The prospective eligibility or sampling protocol has changed')
    manifest = ROOT/'results/fid_protocol/final5000.json'
    rows = reference.final_rows()
    public = read(reference.OUT/'protocol.json')
    root = holdout.OUT
    spec = read(root/'holdout_protocol.json')
    fit = read(root/'protocol.json')
    require(spec['alphas'] == fit['weights'] == search.WEIGHTS
            and list(search.WEIGHTS) == gate['arm_order'] and list(search.WEIGHTS.values()) == gate['alphas']
            and spec['stock_transformer'] == public['physical']['released']
            and spec['settings'] == fit['settings'] == public['settings']
            and spec['tf32'] == public['gen_tf32'] and spec['wheel'] == public['wheel']
            and spec['scorer'] == fit['scorer'] == public['scorer'], 'Different candidate, base model or image protocol')
    panel = public['panel']
    groups = study.groups(rows)
    require(len(rows) == 5000 and digest(manifest) == panel['manifest_sha256'] and objhash(rows)==panel['ordered_rows_sha256']
            and objhash(groups.tolist()) == public['group_assignments_sha256'], 'Changed final population or paired groups')
    end_keys = holdout.head.panels.identities(rows, [])
    for p, info in [(search.SEARCH,spec['search']), (holdout.cfg.OUT/'confirm400.json',spec['confirm'])]:
        require(digest(p) == info['manifest_sha256'],'Changed previous panel manifest')
        holdout.head.panels.no_overlap(holdout.head.panels.identities(read(p), []),end_keys,str(p))
    plan = {k:public[k] for k in ('panel','stock_protocol_sha256','stock_decision_sha256','physical','wheel','settings',
                                  'gen_tf32','reference_sha256','common_protocol_sha256','group_assignments_sha256','gpu','scorer')}
    plan.update(gate_sha256=GATE, search_protocol=digest(root/'protocol.json'),
                holdout_protocol=digest(root/'holdout_protocol.json'), alphas=spec['alphas'],
                scheduler_sha256=gate['sources']['src/blackwell_quant/research/sana_terminal_blend.py'],
                source_sha256={str(p.relative_to(ROOT)):digest(p) for p in (
                    Path(__file__),Path(holdout.__file__),Path(holdout.deploy.__file__),Path(search.__file__),
                    Path(estimates.__code__.co_filename),Path(reference.archived.__file__))})
    freeze(OUT/'protocol.json',plan)
    return rows, spec, plan


def eligibility(selection, conf):
    deltas = selection['fids']
    result = search.decisions({p:deltas[p] for p in search.PASSES})
    require(all(selection[k] == v for k,v in result.items()) and
            all(result[k] == conf[k] for k in ('winner','winner_alpha','nonstock','nonstock_alpha'))
            and conf['roles'] == {k:list(v) for k,v in holdout.roles_for(result['nonstock_alpha']).items()},
            'Holdout did not test the frozen policy')
    quality = conf['fids']
    clock = conf['median_seconds']
    require(set(clock) == set(quality) == set(conf['roles']) and all(math.isfinite(f) for f in quality.values())
            and all(math.isfinite(t) and t>0 for t in clock.values()), 'Invalid quality or timing observations')
    d = quality['native_selected']-quality['native_stock']
    ratio = clock['native_selected']/clock['native_stock']
    is_stock = result['winner_alpha'] == 0
    delta = 0. if is_stock else d
    require(abs(conf['contrasts']['native_selected_minus_stock']['value']-d) < 1e-7
            and abs(conf['native_winner_minus_stock']['value']-delta) < 1e-7 and ratio==conf['timing_ratio']['native'],
            'Independent native image FID or latency contrast disagrees')
    return dict(selected=result['winner'], alpha=result['winner_alpha'], promote=not is_stock and d<0 and ratio<=1.05,
                native_winner_minus_stock400=delta, native_winner_over_stock400=1. if is_stock else ratio)


def gate_decision(spec):
    root = holdout.OUT
    proof = reference.archived.verified(root,'verified.sha256')
    choice, processes = holdout.chosen(spec)
    conf, done = read(root/'confirmation.json'), read(root/'completion.json')
    require(done['status']=='measured' and done['n']==conf['n']==400 and done['new_confirmation_images']==1600
            and done['confirmation']==digest(root/'confirmation.json')
            and conf['selection']==done['selection']==digest(root/'selection.json')
            and conf['protocol']==digest(root/'holdout_protocol.json')
            and done['latency']==conf['latency_sha256']==digest(root/'confirm/latency.json'),
            'Different verified terminal blend holdout')
    decision = eligibility(choice,conf)
    decision.update(protocol_sha256=digest(OUT/'protocol.json'), verified_completion=proof,
                    selection=conf['selection'], confirmation=done['confirmation'], latency=done['latency'])
    freeze(OUT/'decision.json',decision)
    return decision,processes


def measure(stage, rows, spec, plan, decision, processes):
    # Rebind the deployed pipeline, model and solver to the verified holdout before inference.
    require(holdout.register()[1]==spec,'Changed ordinary SANA deployment')
    stock,real,donor = reference.archived.released(rows,plan)
    embeddings = holdout.head.panels.embeddings(rows,encode=False)
    require(embeddings==donor['embeddings_sha256'],'Different stock prompts or embeddings')
    key = decision['selected']
    roles = {'stock':('native',0.),key:('native',decision['alpha'])}
    traces = {k:holdout.deploy.expected_trace(spec,role) for k,role in roles.items()}
    ex = OUT/'execution.json'
    replay = stage=='verify' or (OUT/'confirmation.json').is_file()
    require(not replay or ex.is_file() and (OUT/'latency.json').is_file(), 'Missing final execution or timing')
    freeze(ex,dict(protocol=digest(OUT/'protocol.json'), decision=digest(OUT/'decision.json'),
                   donor=donor['stock_completion_sha256'], embeddings=embeddings, timed_roles=roles_to_lists(roles),
                   generated=[key], traces={k:objhash(v) for k,v in traces.items()}))
    run = digest(ex)
    live = None
    if not replay:
        holdout.midpoint.prepare_device()
        live = holdout.deploy.Deployment(roles,spec)
    folder = OUT/'ordinary'
    try:
        traced = None if replay else holdout.ObservedImages(live,folder,run)
        banks,ordinary = study.measure(folder,rows,[key],run,spec['scorer'],traced)
        earlier = list(processes) + read(holdout.OUT/'confirmation.json')['calls']['processes']
        calls = holdout.observations(folder,rows,{key:traces[key]},run,earlier)
        require(np.array_equal(real,banks['reference']) and calls['n']==5000,'Different references or native image count')
        with nullcontext() if replay else live.timing():
            seconds = study.benchmark(OUT,live,rows,list(roles),run)
    finally:
        if live is not None:
            live.restore()
    clock = OUT/'latency.json'
    reference.validate_timing(read(clock),list(roles),rows,run,reference.timing_order(rows,list(roles)))
    stats = estimates({'stock':stock,key:banks[key]},real,study.groups(rows),dict(selected=key,baseline='stock'))
    holdout.head.verify_numbers(stats['scores']['stock'],donor['score'])
    require(abs(stats['scores'][key]['fid']-ordinary['scores'][key]['fid'])<1e-5,'Independent candidate FID disagrees')
    path = OUT/'confirmation.json'
    holdout.head.store_result(path,dict(n=5000,selected=key,alpha=decision['alpha'],decision=digest(OUT/'decision.json'),
        run=run,calls=calls,ordinary=ordinary,stock_donor=donor,statistics=stats,median_seconds=seconds,
        timing_ratio=seconds[key]/seconds['stock'],latency_sha256=digest(clock)))
    freeze(OUT/'completion.json',dict(status='measured',n=5000,new_final_images=5000,reused_stock_images=5000,
          new_timed_calls=20,decision=digest(OUT/'decision.json'),confirmation=digest(path),latency=digest(clock)))


def roles_to_lists(roles):
    return {k:list(v) for k,v in roles.items()}


def run(stage):
    rows,spec,plan = prepare()
    if stage=='prepare':
        return
    decision,processes = gate_decision(spec)
    if not decision['promote']:
        freeze(OUT/'completion.json',dict(status='closed',n=0,new_final_images=0,reused_stock_images=0,new_timed_calls=0,
                                          decision=digest(OUT/'decision.json')))
    elif stage!='gate':
        require(stage!='verify' or (OUT/'completion.json').is_file(),'Missing final completion to verify')
        measure(stage,rows,spec,plan,decision,processes)
    if stage=='verify':
        end = OUT/'completion.json'
        atomic_write_text(OUT/'verified.sha256',f'{digest(end)}  {end.relative_to(ROOT)}\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','gate','run','verify'))
    args = cli.parse_args()
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.stage)
