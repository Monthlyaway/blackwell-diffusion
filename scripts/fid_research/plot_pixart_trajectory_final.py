"""Audit trajectory FID5000 promotion, same-panel control reuse and the final joint timing block."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

import pixart_trajectory_final5000 as final
from plot_pixart_trajectory import NAMES, PANEL as DEVELOPMENT, STYLES


PANEL = 'pixart_trajectory5000'
TITLE = 'PixArt-Σ · full-trajectory FID optimization · final MJHQ5000'
BASE, CENTER, MIXED = final.BASE, final.CENTER, final.MIXED


def promotion(plot, spec, end, decision, points):
    root, parent = final.OUT, final.study.OUT
    read, check, sha = plot.read, plot.require, plot.digest
    protocol, choice = root/'protocol.json', root/'selection.json'
    frozen = read(parent/'search/selection.json')
    confirm = read(parent/'confirm/completion.json')
    roles = {k:confirm['roles'][k] for k in final.ROLE_ORDER}
    before = {p['method']:p for p in points if p['model']=='pixart' and p['protocol']==DEVELOPMENT}
    training = read(parent/'protocol.json')['spec']
    old = read(final.previous.OUT/'protocol.json')
    check(spec['settings']==training['settings']==old['settings'] and spec['scorer']==training['scorer']==old['scorer']
          and spec['grid_selection']==training['grid_selection'] and spec['calibration']==training['calibration']
          and spec['manifest']==old['final_manifest_sha256'] and spec['archive_sha256']==old['archive_sha256']
          and spec['grid_implementation']==old['parent_implementation_sha256']==sha(final.grid.OUT/'implementation.json')
          and bool(spec['sources']) and all(sha(final.study.ROOT/k)==h for k,h in spec['sources'].items()),
          'Final deployment or scorer differs from the registered trajectory and grid protocols')
    check(set(before)==set(confirm['roles'].values()) and set(roles.values())<=set(before),
          'Trajectory final requires the verified ordinary FID400 controls')
    quality = {a:p['fid'] for a,p in before.items()}
    seconds = {a:p['seconds'] for a,p in before.items()}
    hashes = {a:json.loads(before[a]['parameters_json'])['packed_sha256'] for a in roles.values() if a!=MIXED}
    winner = frozen['winners']['full']
    check(spec['n']==5000 and spec['roles']==final.ROLE_ORDER and spec['pairs']==[list(k) for k in final.PAIRS]
          and end['protocol_sha256']==decision['final_protocol']==sha(protocol)
          and end['selection_sha256']==sha(choice) and decision['roles']==roles and decision['winner']==winner
          and decision['gain']==frozen['points'][winner] and roles['full']==frozen['aliases'][winner]
          and decision['weights_sha256']==hashes and all(frozen['physical'][a]==h for a,h in hashes.items())
          and decision['search']==sha(parent/'search/selection.json') and decision['fit']==sha(parent/'fit/completion.json')
          and decision['confirm']==sha(parent/'confirm/completion.json') and decision['timing']==sha(parent/'confirm/latency.json')
          and decision['trajectory_implementation']==sha(parent/'implementation.json')
          and spec['objective_protocol']==sha(parent/'protocol.json')
          and spec['prior_final_protocol']==sha(final.previous.OUT/'protocol.json')
          and all(abs(decision['fid400'][k]-quality[a])<1e-7 for k,a in roles.items())
          and decision['seconds400']=={k:seconds[a] for k,a in roles.items()}
          and all(p['score_sha256']==decision['confirm'] and p['timing_sha256']==decision['timing'] for p in before.values()),
          'Trajectory final gate differs from verified FID400 weights, measurements or receipts')
    advance = final.gate(roles,hashes,quality,seconds)
    check(advance is decision['advance'], 'Trajectory final promotion disagrees with the frozen eligibility rule')
    return roles,advance


def feature_inputs(plot, spec, rows, decision, rec, report):
    """Return final banks, their actual disk locations and generation sessions; never run an evaluator."""
    root = final.OUT
    read, check, sha = plot.read,plot.require,plot.digest
    run = sha(root/'execution.json')
    bindings = read(root/'reuse.json')
    check(bindings==report['reuse'] and rec['reuse']==sha(root/'reuse.json')
          and rec['references']==final.study.objhash([sha(Path(r['reference_image'])) for r in rows]),
          'Final control-reuse or reference-image receipt changed')
    banks, files, sources = {},{},{}
    arms = list(dict.fromkeys(decision['roles'].values()))
    if bindings['mode']=='verified_grid5000':
        borrowed, evidence = final.previous_controls(spec,rows,decision,rec['embeddings'],rec['references'])
        check(evidence==bindings and set(borrowed)=={'reference',*(decision['roles'][k] for k in final.OLD_ROLES)},
              'Borrowed final controls differ from the verified grid FID5000 source')
        for a,old in {'reference':'reference',**bindings['mapping']}.items():
            banks[a] = borrowed[a]
            files[a] = final.previous.OUT/'ordinary/features'/(old+'.npz')
            sources[a] = bindings['source_run']
            check(report['feature_sha256'][a]==bindings['proof']['feature_sha256'][old],
                  'Borrowed final feature hash differs from its registered source')
    else:
        check(bindings['mode']=='fresh', 'Unknown FID5000 generation session')
    fresh = [a for a in arms if a not in banks]
    proof = report['fresh']
    check(rec['new_arms']==proof['fresh_arms']==fresh, 'Changed fresh/borrowed FID5000 arm mapping')
    folder = root/'ordinary'
    schedule = final.grid.orders(rows,fresh,'trajectory-gain/final5000')
    images = {a:[] for a in fresh}
    receipts = []
    for row in rows:
        receipts.append(final.grid.row_images(folder,row,schedule[row['id']],run))
        paths = read(folder/'rows'/(row['filename']+'.json'))['images']
        for a in fresh:
            images[a].append(paths[a])
    ordered = final.study.objhash(receipts)
    if 'reference' not in banks:
        images['reference'] = [sha(Path(r['reference_image'])) for r in rows]
    check(ordered==proof['ordered_receipts_sha256'] and final.study.objhash(schedule)==proof['order_sha256']
          and set(images)==set(proof['feature_sha256']) and set(report['feature_sha256'])=={'reference',*arms},
          'Fresh final images differ from bound feature sources')
    for a,hashes in images.items():
        files[a]=folder/'features'/(a+'.npz')
        expected=proof['feature_sha256'][a]
        check(expected==report['feature_sha256'][a], 'Changed final feature checksum')
        banks[a],_ = final.previous.read_feature(files[a],rows,expected,dict(spec['scorer'],source=a,run=run,
                    ordered_receipts_sha256=ordered,image_hashes=hashes))
        sources[a]=run
    return banks,files,sources


def collect(plot, metrics, points, intervals, pending, rejected):
    root = final.OUT
    protocol, picked, report_path, latency, done = [root/(k+'.json') for k in ('protocol','selection','confirmation','latency','completion')]
    sha, check, read = plot.digest, plot.require, plot.read
    if not done.exists():
        pending.append(dict(model='pixart',study=root.name,missing=[plot.rel(done)],
                            **({'protocol_sha256':sha(protocol)} if protocol.is_file() else {})))
        return
    spec = read(protocol)['spec']
    decision,end = read(picked),read(done)
    roles,advance = promotion(plot,spec,end,decision,points)
    if not advance:
        check(end['status']=='not_advanced' and end['n']==0 and not report_path.exists() and not latency.exists(),
              'Unexpected final results for unpromoted trajectory update')
        q, sec = decision['fid400'],decision['seconds400']
        rejected.append(dict(model='pixart',study=root.name,status='not_advanced',source=plot.rel(done),sha256=sha(done),
            delta_vs_svd32=q['full']-q[BASE],delta_vs_center=q['full']-q[CENTER],latency_ratio=sec['full']/sec[BASE],
            distinct_weights=all(roles['full']!=roles[k] for k in (BASE,CENTER))))
        return
    rows = final.final_rows()
    labels = final.study.groups(rows)
    arms = list(dict.fromkeys(roles.values()))
    report, clock, rec = read(report_path),read(latency),read(root/'execution.json')
    run = sha(root/'execution.json')
    check(end['status']=='measured' and end['n']==report['n']==len(rows)==5000
          and len(arms)==4 and end['run']==report['run']==run and spec['manifest']==sha(final.MANIFEST)
          and spec['ids']==final.study.objhash([r['id'] for r in rows]) and spec['labels']==final.study.objhash(labels.tolist())
          and all(sorted(Counter(r['category'] for r,l in zip(rows,labels) if l==g).values())==[50]*10 for g in range(10))
          and end['confirmation_sha256']==sha(report_path) and end['latency_sha256']==report['latency_sha256']==sha(latency)
          and report['selection_sha256']==rec['selection_sha256']==sha(picked) and rec['final_protocol']==sha(protocol)
          and rec['physical']==decision['weights_sha256'] and rec['roles']==report['roles']==roles and rec['arms']==arms
          and rec['ordinary_deployment'] is True and '5090' in rec['gpu'] and report['median_seconds']==clock['median_seconds'],
          'Changed trajectory final inference, score or common timing identity')
    final.grid.validate_timing(clock,arms,rows,run,final.grid.timing_order(rows,arms))
    banks,files,sources = feature_inputs(plot,spec,rows,decision,rec,report)
    key = '/'.join(['trajectory-final5000',sha(protocol),final.study.objhash(roles),sha(root/'reuse.json'),
                    *[report['feature_sha256'][a] for a in ['reference',*arms]]])
    if key not in metrics.values:
        ref = banks.pop('reference')
        metrics.values[key] = final.estimates(banks,ref,labels,roles)
    expected = metrics.values[key]
    check(len(report['deleted_scores'])==10 and set(report['contrasts'])==set(expected['contrasts']),
          'Incomplete paired trajectory FID5000 comparisons')
    for actual,want in zip([report['scores'],*report['deleted_scores']],[expected['scores'],*expected['deleted_scores']],strict=True):
        check(set(actual)==set(want)==set(arms) and all(set(actual[a])==set(row)
              and all(abs(actual[a][k]-v)<1e-7 for k,v in row.items()) for a,row in want.items()),
              'Final FID or a deletion differs from measured trajectory features')
    fitted_points = read(final.study.OUT/'search/selection.json')['points']
    for role,a in roles.items():
        native = 224 if role==MIXED else 280
        gains = fitted_points.get(a)
        data = plot.Arm(files[a],report['feature_sha256'][a],expected['scores'][a]['fid'],
               dict(samples=clock['samples'][a],median_seconds=clock['median_seconds'][a]),
               dict(trajectory='ordinary',gains=gains,packed_sha256=decision['weights_sha256'].get(a),
                    generation_session=sources[a],feature_path=plot.rel(files[a]),borrowed_control=sources[a]!=run,
                    timing_session=run,native_projections=native,total_projections=280),
               [role],a,NAMES[role],STYLES[role])
        p = plot.development_row('pixart',PANEL,data,5000,[r['id'] for r in rows],spec['manifest'],20,report_path,latency,picked)
        points.append(dict(p,native_projection_count=native,total_projection_count=280))
    for name,v in expected['contrasts'].items():
        observed = report['contrasts'][name]
        check(all(observed[k]==v[k] for k in ('candidate','control')) and
              all(np.allclose(observed[k],v[k],rtol=0,atol=1e-7) for k in ('delta','delete_group_deltas','se','approximate_t95')),
              'Changed paired trajectory FID5000 interval')
        intervals.append(dict(model='pixart',protocol=PANEL,contrast=name,candidate=v['candidate'],baseline=v['control'],
                  primary=False,difference=v['delta'],approximate_t95=v['approximate_t95'],groups=10,group_hash=spec['labels'],
                  source=plot.rel(report_path),source_sha256=sha(report_path),
                  speedup_vs_control=clock['median_seconds'][v['control']]/clock['median_seconds'][v['candidate']]))
