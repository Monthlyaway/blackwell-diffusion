"""Run or verify the independently registered ordinary FID400 for a selected two-phase K schedule."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path

import numpy as np
import torch

import pixart_time_contrast_fid as fit
import pixart_time_contrast_panel as panel
from pixart_last_step_paired2000 import groups, objhash, paired_estimates
from pixart_physical_line_search import embedding_receipt
from pixart_poll_winner import store_result
from pixart_terminal_gradient import digest, record

OUT = panel.OUT
ROOT = panel.ROOT
ARMS = ('candidate', 'static', 'svd32')
read, require = panel.read, panel.require
grid = fit.grid


def register():
    plan, rows = panel.register()
    modules = [Path(__file__).resolve(), Path(panel.__file__), Path(fit.__file__), Path(grid.__file__),
               Path(fit.parent.__file__), ROOT/'scripts/search_fid_features.py',
               ROOT/'src/blackwell_quant/evaluation.py', ROOT/'src/blackwell_quant/runtime.py']
    modules += [Path(__file__).with_name(name+'.py') for name in ('pixart_scope_baselines400','confirm_pixart_terminal',
                'pixart_last_step_paired2000','pixart_poll_winner','pixart_physical_line_search','pixart_fid_kid_panel400')]
    impl = OUT/'confirm_implementation.json'
    expected = dict(design=plan['design_sha256'], protocol=digest(panel.PROTOCOL), manifest=plan['manifest_sha256'],
                    sources={str(p.relative_to(ROOT)):digest(p) for p in modules},
                    generation_order=objhash(grid.orders(rows,list(ARMS),'masked-kv/confirm')),
                    timing_order=objhash(grid.timing_order(rows,list(ARMS))))
    if impl.exists():
        require(read(impl)==expected, 'Confirmation code, source schedule or preregistration changed')
    else:
        require(not (OUT/'fit/selection.json').exists() and not (OUT/'confirm').exists(),
                'Confirmation implementation must be frozen before seeing the selected fit')
        record(impl,expected,immutable=True)
    return plan, rows, digest(impl)


def authenticate_selection(result, canonical, plan):
    require(result['confirmation_manifest']==dict(path=str(panel.MANIFEST.relative_to(ROOT)),sha256=plan['manifest_sha256'])
            and result['design']==plan['design_sha256'] and result['status']=='selected' and result['n']==100,
            'Training selected against a different design or confirmation cohort')
    p, schedules = result['physical'], result['schedule_sha256']
    require(set(p)==set(schedules)==set(result['points'])==set(ARMS) and
            all(set(p[a])==set(fit.PERIODS) and schedules[a]==objhash([p[a]['first4']]*4+[p[a]['last16']]*16) for a in ARMS),
            'Incorrect physical schedule')
    require(p['static']==dict.fromkeys(fit.PERIODS,canonical['weights_sha256']['full_0']) and
            p['svd32']==dict.fromkeys(fit.PERIODS,canonical['weights_sha256']['svd32']) and p['static']!=p['svd32'] and
            canonical['gain']==fit.phase_points(0.)['first4'] and result['points']['static']==fit.phase_points(0.) and
            result['points']['svd32']==dict.fromkeys(fit.PERIODS,[0.,0.]) and result['points']['candidate']==fit.phase_points(result['u']),
            'Static parent, SVD32 or selected gain differs from its frozen source')
    best = result['scores'][result['winner']]['fid']
    center = result['scores']['static']['fid']
    require(type(result['advance']) is bool and np.isfinite([best,center]).all() and
            result['advance']==(result['u']!=0.)==(result['winner']!='static')==(best<center),
            'Fit decision disagrees with the actual training FID')
    if result['advance']:
        phase_hashes = [p['static']['first4'],p['svd32']['first4'],p['candidate']['first4'],p['candidate']['last16']]
        require(len(set(phase_hashes))==4, 'Nonzero candidate aliases a physical control or itself')
    else:
        require(p['candidate']==p['static'], 'Retained static weights differ from the zero schedule')
    return result['advance']


def gate(scores, seconds):
    require(set(scores)==set(seconds)==set(ARMS) and
            np.isfinite([scores[a]['fid'] for a in ARMS]+[seconds[a] for a in ARMS]).all() and min(seconds.values())>0,
            'Invalid FID or median time')
    checks = {a:dict(lower_fid=scores['candidate']['fid']<scores[a]['fid'],
                     within_latency_margin=seconds['candidate']<=1.05*seconds[a]) for a in ARMS[1:]}
    return dict(advance=all(all(c.values()) for c in checks.values()), by_control=checks)


def write_checked(path, value, replay, allow_roundoff=False):
    if replay and not path.is_file():
        raise FileNotFoundError(path)
    if allow_roundoff:
        store_result(path,value)
    elif path.is_file():
        require(read(path)==value, f'Changed artifact at {path}')
    else:
        record(path,value,immutable=True)


def execute(*, replay):
    directory = OUT/'confirm'
    marker = directory/'completion.json'
    if replay and not marker.is_file():
        raise FileNotFoundError(marker)
    replay = replay or marker.is_file()
    require((OUT/'confirm_implementation.json').is_file(),'Register the confirmation before execution')
    plan, rows, implementation = register()
    selection = fit.verify_fit()
    design = read(OUT/'design.json')
    parent_file = 'results/pixart/trajectory_gain_final5000_v1/selection.json'
    require(digest(ROOT/parent_file)==design['sources'][parent_file] and
            digest(OUT/'implementation.json')==selection['implementation'], 'Static parent or training registration changed')
    advance = authenticate_selection(selection,read(ROOT/parent_file),plan)
    ident = dict(implementation=implementation,fit_selection=digest(OUT/'fit/selection.json'),
                 design=plan['design_sha256'],manifest=plan['manifest_sha256'],scorer=plan['scorer'],
                 points=selection['points'],physical=selection['physical'],schedule_sha256=selection['schedule_sha256'],
                 ordered_reference_sha256=plan['ordered_reference_sha256'],u=selection['u'])
    if not advance:
        require(not directory.exists() or not {p.name for p in directory.iterdir()}-{'completion.json'},
                'Unexpected image, timing or feature artifacts for retained static weights')
        receipt = dict(**ident,status='not_advanced',reason='Training FID100 retained the static parent.',
                       advance=False,n=0,unique_arms=0,new_confirmation_images=0,new_timed_calls=0)
        write_checked(marker,receipt,replay)
        return read(marker)

    if replay:
        embeddings = embedding_receipt(rows)
        deployment = None
    else:
        fit.parent.runtime()
        embeddings = fit.parent.embeddings(rows)
        deployment = fit.deployment(selection)
    ex = directory/'execution.json'
    require(ex.exists() or not directory.exists() or not any(directory.iterdir()),
            'Missing identity for previously started confirmation')
    write_checked(ex,dict(**ident,embeddings_sha256=embeddings,arms=list(ARMS),resolution=1024,steps=20,
                          guidance=4.5,batch=1,matmul_tf32=False,cudnn_tf32=True),replay)
    run = digest(ex)
    if replay:
        require((directory/'latency.json').is_file(), 'Missing joint timing receipt')
    banks, summary = grid.measure(directory,rows,list(ARMS),run,plan['scorer'],deployment)
    times = grid.benchmark(directory,deployment,rows,list(ARMS),run)
    label = groups(rows)
    require(len(rows)==400 and all(sorted(Counter(r['category'] for i,r in enumerate(rows) if label[i]==j).values())==[4]*10
                                   for j in range(10)), 'Unbalanced paired delete groups')
    contrasts = {f'candidate_minus_{b}':paired_estimates(banks['candidate'],banks[b],banks['reference'],label) for b in ARMS[1:]}
    decision = gate(summary['scores'],times)
    report = directory/'fid400.json'
    write_checked(report,dict(**summary,contrasts=contrasts,group_label_sha256=objhash(label.tolist()),median_seconds=times,
                              latency_sha256=digest(directory/'latency.json'),decision=decision),replay,allow_roundoff=True)
    receipt = dict(**ident,status='measured',run=run,advance=decision['advance'],n=len(rows),unique_arms=len(ARMS),
                   new_confirmation_images=len(ARMS)*len(rows),new_timed_calls=10*len(ARMS),new_warmup_calls=3*len(ARMS),
                   fid400_sha256=digest(report),latency_sha256=digest(directory/'latency.json'))
    write_checked(marker,receipt,replay)
    return read(marker)


def verify_confirm():
    return execute(replay=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','confirm','verify'))
    stage = parser.parse_args().stage
    torch.set_num_threads(2)
    with (OUT/'.confirm.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if stage=='register':
            _,rows,signature=register()
            print('Registered',len(rows),signature,flush=True)
        else:
            receipt=execute(replay=stage=='verify')
            print(receipt['status'],receipt['advance'],receipt['new_confirmation_images'],flush=True)


if __name__=='__main__':
    main()
