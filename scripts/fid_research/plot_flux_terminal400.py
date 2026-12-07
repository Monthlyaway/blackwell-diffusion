"""Publish the four ordinary FLUX.1-schnell deployments selected by clean image FID."""
from contextlib import ExitStack
from functools import lru_cache
import math
from unittest.mock import patch

import flux_terminal_confirm as confirm
import flux_terminal_fit as fit
import flux_terminal_panel as panel

PANEL = 'flux_terminal400'
TITLE = 'FLUX.1-schnell · last-call and all-step gains selected by image FID'
DISPLAY = {'unit': ('Custom SVD32', 'svd'), 'terminal': ('Last-call FID pick', 'terminal'),
           'static': ('All-step FID pick', 'gain'), 'official': ('Official NVFP4', 'official')}
CONTROLS = ('static', 'unit', 'official')


def verify_sources():
    """Replay the FID128 fit and ordinary FID400 from frozen receipts without writing."""
    def frozen(path, data, *, immutable=False):
        panel.require(immutable and path.is_file() and confirm.read(path) == data,
                      'Missing or changed frozen FLUX receipt at ' + str(path))

    with ExitStack() as stack:
        # Both entry points verify the same large native checkpoint and cohort in register().
        registration = lru_cache(maxsize=1)(panel.register)
        for module in (fit, panel, confirm):
            stack.enter_context(patch.object(module, 'save', frozen))
        for module in (panel, confirm):
            stack.enter_context(patch.object(module, 'register', registration))
        fit.execute('verify')
        confirm.run('verify')


def collect(plot, points, intervals, pending, rejected):
    root = panel.OUT
    done_file = root / 'completion.json'
    if not done_file.is_file():
        pending.append(dict(model='flux', study=root.name, missing=[plot.rel(done_file)]))
        return

    verify_sources()
    done = plot.read(done_file)
    spec = plot.read(root / 'protocol.json')
    fit_file = root / 'fit/selection.json'
    select_file = root / 'confirm_selection.json'
    training, selection = plot.read(fit_file), plot.read(select_file)
    fit_hash, select_hash = plot.digest(fit_file), plot.digest(select_file)
    arms = list(panel.ROLES)
    winner = confirm.label(training['selected'])
    panel.require(selection['fit_selection_sha256'] == fit_hash and done['confirm_selection_sha256'] == select_hash
                  and selection['implementation_sha256'] == plot.digest(root / 'confirm_implementation.json')
                  and training['n'] == spec['counts']['search'] == 128 and selection['selected'] == training['selected']
                  and selection['search_fid'] == training['fid'][winner] and selection['physical'] == training['physical'][winner]
                  and spec['model'] == 'FLUX.1-schnell' and spec['physical_roles'] == arms
                  and spec['steps'] == 4 and spec['resolution'] == 1024 and spec['batch_size'] == 1
                  and selection['static'] == spec['static_winner'] and selection['advance'] == (tuple(selection['selected']) != panel.BASE),
                  'Wrong FLUX terminal fit, selection or protocol')
    cost = training['cost']
    panel.require(cost['committed_repeat_images'] == training['n'] and
                  cost['committed_objective_images'] == training['n'] * len(training['fid']),
                  'Incorrect committed FLUX search cost')
    evidence = dict(fit_selection_source=plot.rel(fit_file), fit_selection_sha256=fit_hash,
                    fit_cost=cost, search_count=training['n'], search_fid=selection['search_fid'],
                    search_gains=selection['selected'], status=done['status'], source=plot.rel(done_file),
                    sha256=plot.digest(done_file))
    folder = root / 'ordinary'
    if not selection['advance']:
        panel.require(done['status'] == 'closed_unit' and done['n'] == 0 and done['advance'] is False
                      and not folder.exists(), 'Invalid closed FLUX terminal search')
        rejected.append(dict(model='flux', study=root.name, n=0, **evidence))
        return evidence

    score, time = root / 'confirmation.json', folder / 'latency.json'
    ex, report, clock = (plot.read(p) for p in (folder / 'execution.json', score, time))
    rows = plot.read(panel.CONFIRM)
    ids = [r['id'] for r in rows]
    manifest_hash = plot.digest(panel.CONFIRM)
    run = plot.digest(folder / 'execution.json')
    calls = dict(unit=[1]*4, terminal=['unit']*3+['winner'], static=['static']*4, official=['official']*4)
    packed = ex['physical']
    panel.require(done['status'] == 'measured' and done['fit_selection_sha256'] == fit_hash
                  and done['confirmation_sha256'] == plot.digest(score)
                  and done['latency_sha256'] == report['latency_sha256'] == plot.digest(time)
                  and done['n'] == report['n'] == spec['counts']['confirm'] == len(set(ids)) == len(rows) == 400
                  and done['advance'] == report['advance'] == confirm.qualifies(report['scores'], clock['median_seconds'])
                  and report['new_full_images'] == len(rows)*len(arms) and report['stage'] == 'ordinary'
                  and report['roles'] == selection and report['run'] == run and ex['selection_sha256'] == select_hash
                  and ex['protocol_sha256'] == plot.digest(root / 'protocol.json')
                  and ex['manifest_sha256'] == manifest_hash == spec['manifest_sha256']['confirm']
                  and ex['arms'] == arms and ex['calls'] == calls and ex['scorer']['mode'] == 'clean'
                  and ex['scorer']['tf32'] is False and report['median_seconds'] == clock['median_seconds'],
                  'Wrong ordinary four-step FLUX scope, selection, score or timing')
    panel.require(packed == report['physical'] and set(packed) == set(arms)
                  and len(set(packed.values())) == 4 and packed['terminal'] == selection['physical']
                  and packed['unit'] == training['physical'][confirm.label(panel.BASE)]
                  and all(len(h) == 64 and all(c in '0123456789abcdef' for c in h) for h in packed.values()),
                  'Wrong physical identity for a FLUX control or winner')
    confirm.validate_timing(clock, arms, rows, run, confirm.timing_order(rows, arms))
    group_hash = confirm.objhash(confirm.groups(rows).tolist())
    sources = {a: folder/'features'/(a+'.npz') for a in ['reference', *arms]}
    panel.require(report['feature_sha256'] == {a:plot.digest(p) for a,p in sources.items()}
                  and report['groups_sha256'] == group_hash == spec['confirm_groups_sha256']
                  and set(report['contrasts']) == {'terminal_minus_'+a for a in CONTROLS},
                  'Wrong FLUX feature source or paired groups')

    gains = dict(unit=list(panel.BASE), terminal=selection['selected'], static=selection['static'], official=list(panel.BASE))
    new_points, new_intervals = [], []
    for a in arms:
        label, style = DISPLAY[a]
        parameters = dict(gains=gains[a], calls=calls[a], physical=packed[a], rank=32, trajectory='ordinary',
                          control='official' if a == 'official' else 'custom', native_fused_groups=304,
                          checkpoint_sha256=ex['checkpoint_sha256'],
                          custom_state_fingerprint=None if a == 'official' else ex['svd_fingerprint'])
        arm = plot.Arm(sources[a], report['feature_sha256'][a], report['scores'][a]['fid'],
                       dict(samples=clock['samples'][a], median_seconds=clock['median_seconds'][a]),
                       parameters, [a], a, label, style)
        row = plot.development_row('flux', PANEL, arm, len(rows), ids, manifest_hash, 4, score, time, select_file)
        new_points.append(dict(row, feature_path=plot.rel(sources[a]), feature_sha256=arm.feature_hash))

    for a in CONTROLS:
        key = 'terminal_minus_' + a
        contrast = report['contrasts'][key]
        delta = contrast['full']['delta']['fid']
        lo, hi = contrast['intervals']['fid']['approximate_t95']
        panel.require(math.isclose(delta, report['scores']['terminal']['fid'] - report['scores'][a]['fid'],
                                   abs_tol=1e-7, rel_tol=0.) and math.isfinite(lo) and math.isfinite(hi) and lo <= delta <= hi,
                      'Inconsistent ordinary FLUX paired FID contrast')
        new_intervals.append(dict(model='flux', protocol=PANEL, contrast=key, candidate='terminal', baseline=a,
                                  primary=a == 'static', difference=delta, approximate_t95=[lo,hi], groups=10,
                                  group_hash=group_hash, source=plot.rel(score), source_sha256=done['confirmation_sha256']))
    points.extend(new_points)
    intervals.extend(new_intervals)
    return dict(evidence, confirm_count=len(rows), new_full_images=report['new_full_images'], ordinary_run=run,
                reference_feature_sha256=report['feature_sha256']['reference'], final_gate=report['advance'])
