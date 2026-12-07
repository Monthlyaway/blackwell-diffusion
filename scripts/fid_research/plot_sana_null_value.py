"""Publish SANA V-arm FID128 selection and its independent, ordinarily timed FID400 comparison."""
from pathlib import Path

import numpy as np

import sana_null_value_fid as study

PANEL = 'sana_null_value400'
TITLE = 'SANA · independent FID400 after text V selection'
LABEL = {'parent':'K-only parent', 'null':'Empty-prompt V', 'positive':'Positive-token V', 'both':'Both V updates'}


def search_evidence(plot, root, selection):
    spec = plot.read(root/'fid_protocol.json')
    prior = study.panels.OUT
    impl = plot.read(prior/'fid_implementation.json')
    parent_choice = plot.read(prior/'selection.json')
    manifest = prior/'search128.json'
    rows = plot.read(manifest)
    source = spec['parent_search_source']
    role = parent_choice['winner']
    physical = spec['physical_sha256']
    plot.require(spec['roles'] == list(study.ROLES) and role == 'k4_v0' and parent_choice['gains'] == [1.,0.]
                 and source['physical'] == physical['parent'] == parent_choice['physical_sha256'] == impl['physical_sha256'][role]
                 and spec['parent_selection_sha256'] == plot.digest(prior/'selection.json')
                 and spec['parent_implementation_sha256'] == plot.digest(prior/'fid_implementation.json')
                 and spec['fit_sha256'] == plot.digest(root/'fit_receipt.json') and spec['scorer'] == impl['scorer'] == study.parent.policy()
                 and all(plot.digest(Path(study.__file__).parent/name) == sha for name,sha in spec['implementation'].items())
                 and spec['manifest_sha256']['search'] == plot.digest(manifest) and spec['rows_sha256']['search'] == study.objhash(rows)
                 and selection['n'] == len(rows) == 128 and selection['physical'] == physical and len(set(physical.values())) == 4
                 and selection['protocol_sha256'] == plot.digest(root/'fid_protocol.json')
                 and (selection['new_quality_images'],selection['reused_quality_images']) == (384,128),
                 'Changed V-arm source weights, search cohort or protocol')
    packed = study.weights(study.fit.parent.load_proposals(),study.fit.load_directions())
    plot.require(physical == {a:study.packed._hash_bank(state) for a,state in packed.items()},
                 'SANA V-arm labels differ from the fitted packed weights')
    # The registered donor is a single physical arm. Replay only its probe panel, omitting unrelated adaptive queries.
    folder = prior/'probes128'
    ex, original, report = study.inherited.execution(folder, 'search', rows, impl, spec['parent_implementation_sha256'],
                                                    impl['physical_sha256'])
    study.inherited.matches(report,parent_choice['reports']['probes'])
    feature = dict(feature=plot.rel(folder/'features'/(role+'.npz')),sha256=report['feature_sha256'][role],run=report['run'])
    plot.require(source['feature'] == selection['parent_source'] == feature
                 and source['binding'] == {k:ex[k] for k in ('gpu','references_sha256','embeddings_sha256')},
                 'Search parent differs from the recorded native probe')
    banks, measured = study.evaluate('search', rows, list(study.ROLES[1:]), None, None, None, spec, replay=True)
    study.inherited.matches(measured,selection['report'])
    plot.require(set(selection['report']) == set(measured) and np.array_equal(original['reference'], banks['reference']),
                 'Mismatched FID128 reference features')
    scores = dict(parent=report['scores'][role], **measured['scores'])
    study.verify_numbers(scores['parent'],source['score'])
    study.verify_numbers(scores['parent'],parent_choice['scores'][role])
    study.verify_numbers(scores,selection['scores'])
    winner = study.choose(scores)
    plot.require(selection['selected'] == winner and abs(selection['delta_vs_parent']-(scores[winner]['fid']-scores['parent']['fid'])) < 1e-7,
                 'Selected weight differs from measured FID128')
    return spec, dict(n=len(rows), selected=winner, fid={a:scores[a]['fid'] for a in study.ROLES},
                      new_quality_images=384, reused_quality_images=128, selection_sha256=plot.digest(root/'selection.json'),
                      source=plot.rel(root/'selection.json'))


def collect(plot, points, intervals, pending):
    root = study.OUT
    select, end = root/'selection.json', root/'completion.json'
    if not select.exists():
        plot.require(not end.exists(), 'Found FID400 without a frozen FID128 winner')
        pending.append(dict(model='sana',study=root.name,missing=[plot.rel(select)]))
        return
    spec, search = search_evidence(plot,root,plot.read(select))
    if not end.exists():
        pending.append(dict(model='sana',study=root.name,missing=[plot.rel(end)]))
        return search
    manifest = study.depth.OUT/'confirm400.json'
    rows = plot.read(manifest)
    done = plot.read(end)
    winner = search['selected']
    arms = list(dict.fromkeys(['parent',winner]))
    score, folder = root/'confirmation.json', root/'confirm400'
    clock_path = folder/'latency.json'
    plot.require(len(rows) == 400 and spec['manifest_sha256']['confirm'] == plot.digest(manifest)
                 and spec['rows_sha256']['confirm'] == study.objhash(rows)
                 and spec['groups_sha256'] == study.objhash(study.parent.groups(rows).tolist()),
                 'Changed independent SANA FID400 population or groups')
    measured = study.evaluate('confirm', rows, arms, None, None, None, spec, replay=True, winner=winner)
    report = study.publish(score, measured, replay=True, numeric=('scores','selected_minus_parent'))
    clock = plot.read(clock_path)
    plot.require(done == dict(status='measured',n=400,selected=winner,advance=report['advance'],
                 selection_sha256=search['selection_sha256'],confirmation_sha256=plot.digest(score),run=report['run'],
                 latency_sha256=plot.digest(clock_path),new_quality_images=len(arms)*400,new_timing_calls=len(arms)*13),
                 'Invalid terminal SANA V completion or attached timing')
    for a in arms:
        path = folder/'features'/(a+'.npz')
        sha = report['feature_sha256'][a]
        arm = plot.Arm(path, sha, report['scores'][a]['fid'],
                       dict(samples=clock['samples'][a],median_seconds=report['median_seconds'][a]),
                       dict(physical=spec['physical_sha256'][a],rank=32,native_projections=200,v_update=a),
                       (['parent','selected'] if winner=='parent' else ['parent' if a=='parent' else 'selected']),
                       a,LABEL[a], 'svd' if a=='parent' else 'gain')
        point = plot.development_row('sana',PANEL,arm,400,[r['id'] for r in rows],plot.digest(manifest),20,score,clock_path,select)
        points.append(dict(point,feature_path=plot.rel(path),feature_sha256=sha,native_projection_count=200,total_projection_count=200))
    if winner != 'parent':
        paired = report['selected_minus_parent']
        intervals.append(dict(model='sana',protocol=PANEL,candidate=winner,baseline='parent',primary=True,
                         contrast='selected_minus_parent',difference=paired['full']['delta']['fid'],
                         approximate_t95=paired['intervals']['fid']['approximate_t95'],groups=10,group_hash=spec['groups_sha256'],
                         source=plot.rel(score),source_sha256=done['confirmation_sha256']))
    return search


def markdown(search):
    if search is None:
        return []
    header = ['## SANA text V selection on 128 search prompts', '',
              'All four ordinary 20-step native deployments use the same prompts, seeds and MJHQ reference features. '
              'The parent contributes 128 previously measured images. The three V updates contribute 384 new images.', '',
              '| Native weights | Search FID128 |', '| --- | ---: |']
    rows = [f"| {LABEL[a]} | {search['fid'][a]:.4f} |" for a in study.ROLES]
    return [*header,*rows,'',f"Selected **{LABEL[search['selected']]}** for independent FID400. "
            '[Search scores and feature receipts](../../sana/null_value_fid_v1/selection.json)', '']
