"""Publish ordinary FID400 after fixed-reduction full/terminal trajectory-gradient fitting and selection."""
from collections import Counter
from pathlib import Path

import numpy as np

import pixart_trajectory_gain as study
from pixart_last_step_paired2000 import groups
from plot_pixart_gated400 import contrast


PANEL = 'pixart_trajectory400'
TITLE = 'PixArt-Σ · full-trajectory and terminal FID gradients at ordinary deployment'
BASE, CENTER, MIXED = study.BASE, study.CENTER, study.grid.MIXED
CONTROLS = (CENTER,'terminal',BASE,MIXED)
NAMES = {BASE:'SVD32',CENTER:'K/V gains (0.5, 0.5)','full':'FID gradient (20 steps)',
         'terminal':'FID gradient (last step)',MIXED:'BF16 text K/V'}
SHORT = {**NAMES,CENTER:'Center','full':'Full','terminal':'Terminal'}
STYLES = {BASE:'svd',CENTER:'gain','full':'stable','terminal':'local',MIXED:'radius'}


def check_fit(plot, spec, rows, impl):
    """Rebuild both physical update lines from the recorded per-prompt/step adjoints."""
    root, read, check, sha = study.OUT, plot.read, plot.require, plot.digest
    pilot = read(root/'pilot/completion.json')
    pilot_ex = read(root/'pilot/execution.json')
    execution = read(root/'fit/execution.json')
    fit = read(root/'fit/completion.json')
    run = sha(root/'fit/execution.json')
    check(pilot['n']==1 and pilot['fid'] is None and pilot['repeated_pixels_exact'] and pilot['repeated_final_latent_exact']
          and pilot_ex['rows']==[rows[0]['id']] and pilot_ex['impl']==impl and pilot_ex['gains']==spec['center']
          and pilot['run']==sha(root/'pilot/execution.json') and fit['run']==run and fit['n']==len(rows)==40
          and execution['mode']=='fit' and execution['impl']==impl and execution['rows']==[r['id'] for r in rows]
          and execution['gains']==spec['center'] and '5090' in execution['device']
          and fit['deterministic_down']['layers']==280 and fit['physical_vjp']['layer_count']==280
          and fit['physical_vjp']['kv_count']==56 and fit['physical_vjp']['kv_calibration_sha256']==spec['calibration']
          and np.isfinite(fit['fid']), 'Changed full-trajectory pilot or fit identity')
    sums = {k:[] for k in study.FAMILIES}
    signatures = []
    for r in rows:
        f = r['filename']
        path = root/'fit/gradients'/(f+'.json')
        g, rec = read(path),read(root/'fit/rows'/(f+'.json'))
        steps = np.asarray(g['trajectory_audit']['per_step_gains'], dtype=float)
        check(g['run']==rec['run']==run and g['id']==rec['id']==r['id'] and r['seed']==rec['seed']
              and g['trace']==rec['trace']==sha(root/'fit/captures'/(f+'.pt'))
              and g['png']==rec['png']==sha(root/'fit/images'/(f+'.png')) and g['image_audit']['exact_rgb']
              and steps.shape==(20,2) and np.isfinite(steps).all()
              and np.array_equal(steps[-1],g['terminal']) and np.allclose(steps.sum(0),g['full'],rtol=1e-5,atol=1e-8),
              'Changed physical trajectory, image or gain gradient')
        for k in sums:
            sums[k].append(g[k])
        signatures.append(sha(path))
    gradients = {k:np.sum(v,axis=0).tolist() for k,v in sums.items()}
    points = study.proposals(spec['center'], gradients)
    check(fit['per_row_receipts']==study.objhash(signatures) and all(fit[k+'_gradient']==v for k,v in gradients.items())
          and fit['points']==points, 'Fitted gain proposals differ from measured trajectory gradients')
    _, aliases, hashes = study.packed_weights(points)
    return points,aliases,hashes


def verify_panel(plot, stage, spec, rows, roles, hashes, impl, fit, selection, report):
    root = study.OUT / stage
    rec = plot.read(root/'execution.json')
    run = plot.digest(root/'execution.json')
    arms = list(dict.fromkeys(roles.values()))
    plot.require(rec['deterministic_reduction'] is (stage=='search') and '5090' in rec['device']
                 and rec['impl']==impl and rec['fit']==fit and rec['selection']==selection and rec['roles']==roles
                 and rec['manifest']==spec['panels'][stage]['manifest'] and rec['physical']==hashes,
                 'Training reduction, deployed weights or matched cohort changed')
    # This read-only path verifies each physical PNG, its row/slot/seed receipt,
    # and the ID, SHA and scorer policy of every generated and reference feature.
    banks, measured = study.grid.measure(root, rows, arms, run, spec['scorer'])
    plot.require(all(report[k]==v for k,v in measured.items() if k!='scores')
                 and set(report['scores'])==set(arms), 'Changed trajectory image or feature identity')
    for a,q in measured['scores'].items():
        saved = report['scores'][a]
        plot.require(set(saved)==set(q) and all(abs(saved[k]-v)<1.e-7 for k,v in q.items()),
                     'Trajectory score does not match actual features')
    return {a:(measured['feature_sha256'][a],x) for a,x in banks.items()}, measured['scores'], run


def collect(plot, metrics, points, intervals, pending):
    root = study.OUT
    protocol, done = root/'protocol.json', root/'confirm/completion.json'
    if not done.is_file():
        missing = [plot.rel(done)]
        if protocol.exists():
            spec = plot.read(protocol)['spec']
            sizes = {k:v['n'] for k,v in spec['panels'].items()}
            plot.require(sizes=={'fit':40,'search':100,'confirm':400}, 'Changed trajectory panel sizes')
            pending.append(dict(model='pixart',study=root.name,missing=missing,protocol_sha256=plot.digest(protocol),
                                fit_count=40,search_count=100,confirm_count=400))
        else:
            pending.append(dict(model='pixart',study=root.name,missing=[plot.rel(protocol),*missing]))
        return
    read, check, sha = plot.read, plot.require, plot.digest
    spec, panels = study.load()
    for role,rows in panels.items():
        check(sorted(Counter(r['category'] for r in rows).values())==[len(rows)//10]*10,
              'Trajectory groups changed their category balance')
    imp = read(root/'implementation.json')
    parent = study.grid.OUT
    parent_plan = read(parent/'protocol.json')
    check(spec['grid_selection']==sha(parent/'selection.json') and spec['center']==read(parent/'selection.json')['gains']
          and spec['calibration']==sha(parent.parent/'text_kv_fid_v1/calibration/completion.json')
          and spec['real2500']==sha(study.ROOT/'results/fid_protocol/real_fit2500/real_fit2500.json')
          and spec['settings']==parent_plan['settings'] and spec['scorer']==parent_plan['scorer']
          and imp['protocol']==sha(protocol) and imp['native_config']==spec['config']
          and imp['state']==read(study.CONFIG)['state_fingerprint']
          and all(sha(study.ROOT/k)==v for k,v in imp['sources'].items()), 'Changed trajectory protocol or implementation')
    implementation = sha(root/'implementation.json')
    params,aliases,hashes = check_fit(plot,spec,panels['fit'],implementation)
    fit = sha(root/'fit/completion.json')
    selection = root/'search/selection.json'
    selected = read(selection)
    _,scores,_ = verify_panel(plot,'search',spec,panels['search'],aliases,hashes,implementation,fit,None,selected)
    winners = study.choose(params,aliases,scores)
    check(selected['winners']==winners and selected['aliases']==aliases and selected['points']==params
          and selected['physical']==hashes and selected['fit']==fit, 'Changed fixed-reduction FID100 winner')
    roles = {BASE:BASE,CENTER:aliases[CENTER],**{k:aliases[v] for k,v in winners.items()},MIXED:MIXED}
    arms = list(dict.fromkeys(roles.values()))
    rows = panels['confirm']
    end = read(done)
    banks,ordinary,run = verify_panel(plot,'confirm',spec,rows,roles,hashes,implementation,fit,sha(selection),end)
    labels = groups(rows)
    timed = root/'confirm/latency.json'
    times = read(timed)
    study.grid.validate_timing(times,arms,rows,run,study.grid.timing_order(rows,arms))
    check(end['status']=='measured' and end['selection']==sha(selection) and end['latency']==sha(timed)
          and end['roles']==roles and end['points']==params and end['seconds']==times['median_seconds']
          and set(end['contrasts'])=={'full_minus_'+k for k in CONTROLS}
          and all(sorted(Counter(r['category'] for r,l in zip(rows,labels) if l==g).values())==[4]*10 for g in range(10)),
          'Changed ordinary trajectory deployment or paired contrasts')
    ids = [r['id'] for r in rows]
    for a in arms:
        same = [k for k,v in roles.items() if v==a]
        native = 224 if a==MIXED else 280
        timing = dict(samples=times['samples'][a],median_seconds=end['seconds'][a])
        extra = dict(trajectory='ordinary',fit_fixed_reduction=True,search_fixed_reduction=True,
                     gains=params.get(a),packed_sha256=hashes.get(a),native_projections=native,total_projections=280)
        name = NAMES[same[0]] if len(same)==1 else ' = '.join(SHORT[k] for k in same)
        item = plot.Arm(root/'confirm/features'/(a+'.npz'),banks[a][0],ordinary[a]['fid'],timing,extra,same,a,
                        name,STYLES[same[0]])
        point = plot.development_row('pixart',PANEL,item,len(rows),ids,spec['panels']['confirm']['manifest'],20,done,timed,selection)
        points.append(dict(point,native_projection_count=native,total_projection_count=280))
    for k in CONTROLS:
        a,b = roles['full'],roles[k]
        key = 'full_minus_'+k
        info = contrast(plot,metrics,PANEL,key,a,b,banks[a],banks[b],banks['reference'],labels,end['contrasts'][key],done,k==CENTER)
        intervals.append(dict(info,speedup_vs_control=end['seconds'][b]/end['seconds'][a]))
