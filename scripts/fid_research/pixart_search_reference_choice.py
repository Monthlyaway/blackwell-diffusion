"""Choose among six measured PixArt deployments with two real-reference FID objectives."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

import pixart_gain_finite_difference as fd
import pixart_kv_fid_search as grid
import pixart_poll_winner as poll
import pixart_trajectory_gain as parent
from confirm_pixart_terminal import policy
from pixart_gain_fid_context import array_sha
from pixart_last_step_paired2000 import groups, objhash, paired_estimates
from pixart_physical_line_search import embedding_receipt
from pixart_last_step_fit import read
from pixart_terminal_gradient import digest, record
from pixart_trajectory_metric import training_reference
from search_fid_features import fid_terms

OUT = parent.OUT.parent / 'search_reference_choice_v1'
DESIGN = '94cad52294ac39803c4503f6026b169088b2b4fb6793008a8d21002ae8652de6'
TRANSFER = parent.OUT.parent / 'trajectory_gain_search_transfer_v1/result.json'
ELIGIBLE = ('svd32', 'grid_center', 'full_0', 'full_1', 'terminal_0', 'terminal_1')
LARGE, MATCHED = 'training2500', 'matched100'
BASE, CENTER = parent.BASE, parent.CENTER


def register(spec, fit_rows):
    path = OUT/'design.json'
    design = read(path)
    if (digest(path) != DESIGN or tuple(design['eligible']) != ELIGIBLE or spec['panels'] != design['panels']
            or spec['scorer'] != policy()
            or any(digest(parent.ROOT/name) != h for name,h in design['sources'].items())):
        raise ValueError('Changed reference choice design, scorer or source')
    impl = parent.implementation()
    fit = parent.OUT/'fit'
    prior = read(fit/'completion.json')
    execution = read(fit/'execution.json')
    gradients = {family:prior[family+'_gradient'] for family in parent.FAMILIES}
    if (execution['impl'] != impl or execution['rows'] != [r['id'] for r in fit_rows]
            or execution['embeddings'] != embedding_receipt(fit_rows) or execution['mode'] != 'fit'
            or prior['run'] != digest(fit/'execution.json') or prior['n'] != len(fit_rows)
            or prior['points'] != parent.proposals(spec['center'], gradients)
            or prior['per_row_receipts'] != objhash([digest(fit/'gradients'/(r['filename']+'.json')) for r in fit_rows])):
        raise ValueError('Changed parent training run or six physical gain points')
    files = [Path(__file__), Path(fd.__file__), Path(poll.__file__), parent.ROOT/'scripts/search_fid_features.py']
    path = OUT/'implementation.json'
    record(path,dict(design=DESIGN, parent=impl, fit=digest(fit/'completion.json'), scorer=spec['scorer'],
                     sources={str(p.resolve().relative_to(parent.ROOT)):digest(p) for p in files}),immutable=True)
    return digest(path)


def best(scores):
    if set(scores) != set(ELIGIBLE) or not np.isfinite([scores[a]['fid'] for a in ELIGIBLE]).all():
        raise ValueError('Six finite physical FIDs are required for each selection')
    return min(ELIGIBLE, key=lambda arm:scores[arm]['fid'])


def select(spec, panels, impl):
    rows = panels['search']
    embeddings = embedding_receipt(rows)
    banks, measured, _, peer = fd.verified_peer('search',spec,rows,embeddings)
    source = read(peer)
    if (set(source['points']) != set(ELIGIBLE) or len(set(source['physical'].values())) != len(ELIGIBLE)
            or set(banks) != set(ELIGIBLE) | {'reference'} or measured['n'] != 100):
        raise ValueError('Expected all six distinctly rendered physical configurations on 100 search prompts')
    reference = {MATCHED:banks['reference'], LARGE:training_reference(sum(panels.values(),[]))}
    scores = {name:{a:fid_terms(banks[a],real) for a in ELIGIBLE} for name, real in reference.items()}
    hashes = {k:array_sha(mat) for k,mat in reference.items()}
    previous = read(TRANSFER)
    if (previous['reference_features_sha256'] != hashes or previous['selection_sha256'] != digest(peer)
            or previous['generated_archives'] != measured['feature_sha256']
            or any(abs(scores[k][a]['fid']-v) > 1.e-7 for k,d in previous['scores'].items() for a,v in d.items())
            or any(abs(scores[MATCHED][a]['fid']-measured['scores'][a]['fid']) > 1.e-7 for a in ELIGIBLE)):
        raise ValueError('Previously published FIDs or feature banks do not reproduce')
    winners = {k:best(s) for k,s in scores.items()}
    receipt = dict(impl=impl,design=DESIGN,stage='search',manifest=spec['panels']['search']['manifest'],
                   embeddings=embeddings,parent=digest(peer),eligible=list(ELIGIBLE),real_n={k:len(v) for k,v in reference.items()},
                   n=len(rows),new_images=0,scores=scores,winners=winners,points=source['points'],physical=source['physical'],
                   selected_physical={k:source['physical'][a] for k,a in winners.items()},
                   feature_sha256=measured['feature_sha256'],reference_features_sha256=hashes)
    poll.store_result(OUT/'selection.json', receipt)
    print('Six-arm FID100 selection', [(k,a,scores[k][a]['fid']) for k,a in winners.items()], flush=True)
    return read(OUT/'selection.json')


def confirm(spec, rows, selected):
    folder = OUT/'confirm'
    done = folder/'completion.json'
    embeddings = embedding_receipt(rows)
    banks, measured, available, peer = fd.verified_peer('confirm',spec,rows,embeddings)
    roles = {LARGE:selected['winners'][LARGE], MATCHED:selected['winners'][MATCHED], BASE:BASE, CENTER:CENTER}
    packed, aliases, hashes = parent.packed_weights(selected['points'])
    if hashes != selected['physical'] or measured['n'] != 400 or len(rows) != 400:
        raise ValueError('Expected the frozen deployed weights and common ordinary FID400 panel')
    physical = {role:hashes[a] for role,a in roles.items()}
    if selected['selected_physical'] != {k:physical[k] for k in (LARGE,MATCHED)}:
        raise ValueError('Search winner and packed weight hashes disagree')
    mapping, needed = fd.routing(roles,physical,available)
    if needed and needed != [LARGE]:
        raise ValueError('Only the missing large-reference winner can be newly rendered')
    execution = folder/'execution.json'
    record(execution,dict(design=DESIGN,impl=selected['impl'],selection=digest(OUT/'selection.json'),
                          manifest=spec['panels']['confirm']['manifest'],embeddings=embeddings,
                          reduction='ordinary',parent=digest(peer),parent_execution=digest(peer.parent/'execution.json'),
                          roles=roles,physical=physical,mapping={k:list(v) for k,v in mapping.items()},
                          reference_sha256=measured['feature_sha256']['reference'],scorer=spec['scorer'],
                          new_arms=needed),immutable=True)
    run = digest(execution)
    timing = poll.borrowed_clock(parent.OUT,rows,physical)
    deployment = None
    if (needed or timing is None) and not done.exists():
        parent.runtime()
        deployment = grid.Deployment({k:packed[aliases[a]] for k,a in roles.items()}, mixed=False)
    fresh, summary = {}, {}
    ref = banks['reference']
    repeat = None
    if needed:
        fresh, summary = grid.measure(folder,rows,needed,run,spec['scorer'],deployment)
        # Both evaluations replay the same ordered real JPEGs. Score every arm against the parent's stored array.
        repeat = dict(archive=summary['feature_sha256']['reference'],
                      max_abs_vs_canonical=float(np.max(np.abs(fresh['reference'] - ref))))
    scores, sources, all_banks = {}, {}, {}
    for role,(origin,label) in mapping.items():
        original = origin == 'parent'
        location = peer.parent if original else folder
        matrix = (banks if original else fresh)[label]
        all_banks[role] = matrix
        scores[role] = fid_terms(matrix,ref)
        sources[role] = dict(physical=physical[role],arm=label,
                             path=str((location/'features'/(label+'.npz')).relative_to(parent.ROOT)),
                             sha256=(measured if original else summary)['feature_sha256'][label])
    if timing is None:
        clock = folder/'latency.json'
        if done.exists() and not clock.is_file():
            raise ValueError('Completed ordinary confirmation is missing its measured timing session')
        reps = {}
        timed = {k:reps.setdefault(h,k) for k,h in physical.items()}
        seconds = grid.benchmark(folder,deployment,rows,list(reps.values()),run)
        timing = dict(scope='new ordinary reference-choice session',session=run,
                      path=str(clock.relative_to(parent.ROOT)),sha256=digest(clock),arm=timed,
                      seconds={k:seconds[v] for k,v in timed.items()},new_warmup_calls=3*len(reps),new_timed_calls=10*len(reps))
    labels = groups(rows)
    contrasts = {k:paired_estimates(all_banks[LARGE],all_banks[k],ref,labels) for k in (MATCHED,BASE,CENTER)}
    receipt = dict(status='measured',stage='confirm',run=run,impl=selected['impl'],design=DESIGN,
                   selection=digest(OUT/'selection.json'),parent=digest(peer),manifest=spec['panels']['confirm']['manifest'],
                   n=len(rows),real_n=len(ref),roles=roles,physical=physical,new_images=len(needed)*len(rows),
                   generated_labels=needed,scores=scores,sources=sources,reference_sha256=measured['feature_sha256']['reference'],
                   reference_repeat=repeat,timing=timing,primary=LARGE+'_minus_'+MATCHED,contrasts=contrasts)
    poll.store_result(done,receipt)
    print('Ordinary FID400', {k:v['fid'] for k,v in scores.items()}, flush=True)
    return read(done)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','select','confirm'))
    stage = parser.parse_args().stage
    torch.set_num_threads(2)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec,panels = parent.load()
        impl = register(spec,panels['fit'])
        if stage == 'register':
            return
        if stage == 'confirm' and not (OUT/'selection.json').exists():
            raise ValueError('Freeze both six-arm search winners before running ordinary confirmation')
        selected = select(spec,panels,impl)
        if stage == 'confirm':
            confirm(spec,panels['confirm'],selected)


if __name__ == '__main__':
    main()
