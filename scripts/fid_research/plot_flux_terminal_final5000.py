"""Read a completed common FID5000 trial of the four ordinary FLUX.1-schnell deployments."""
from contextlib import ExitStack
from functools import lru_cache
import json
import math
from unittest.mock import patch

import flux_terminal_final5000 as final
from plot_flux_terminal400 import CONTROLS, DISPLAY

PANEL = 'flux_terminal5000'
TITLE = 'FLUX.1-schnell · frozen last-call and all-step gains on the common final 5,000'


def verify_archive(plot, metrics):
    """Replay the native producer on CPU with immutable receipts. Cache only FID calculations."""
    with ExitStack() as stack:
        registration = lru_cache(maxsize=1)(final.register)
        parent_registration = lru_cache(maxsize=1)(final.panel.register)
        stack.enter_context(patch.object(final, 'register', registration))
        for module in (final.panel, final.confirm):
            stack.enter_context(patch.object(module, 'register', parent_registration))
        for module in (final, final.panel, final.fit, final.confirm):
            stack.enter_context(patch.object(module, 'save', final.unified.frozen))
        estimate = final.estimates
        def cached(banks, real, labels):
            key = '/'.join(('flux-terminal-final5000', plot.digest(final.OUT/'implementation.json'),
                            final.objhash(labels.tolist()), final.unified.array_hash(real),
                            *(final.unified.array_hash(banks[a]) for a in final.ARMS)))
            if key not in metrics.values:
                metrics.values[key] = estimate(banks, real, labels)
            return metrics.values[key]
        stack.enter_context(patch.object(final, 'estimates', cached))
        final.execute('verify')
        return registration()


def collect(plot, metrics, points, intervals, pending, rejected):
    root = final.OUT
    marker = root/'completion.json'
    if not marker.is_file():
        pending.append(dict(model='flux', study=root.name, missing=[plot.rel(marker)]))
        return

    rows, timed, spec = verify_archive(plot, metrics)
    done, selection = plot.read(marker), plot.read(root/'selection.json')
    choose = root/'selection.json'
    plot.require(done['selection_sha256'] == plot.digest(choose) and done['advance'] == selection['advance']
                 and done['implementation_sha256'] == selection['implementation_sha256'] == plot.digest(root/'implementation.json')
                 and done['protocol_sha256'] == plot.digest(root/'protocol.json') and spec == plot.read(root/'protocol.json'),
                 'Different FLUX final decision or implementation')
    audit = dict(status=done['status'], n=done['n'], selection_source=plot.rel(choose),
                 selection_sha256=done['selection_sha256'], source=plot.rel(marker), sha256=plot.digest(marker),
                 gate_status=selection['gate_status'], validation_n=selection['validation_n'],
                 new_quality_images=done['new_quality_images'], reused_quality_images=done['reused_quality_images'],
                 new_timing_calls=done['new_timing_calls'])
    if not selection['advance']:
        plot.require(done['status'] == 'not_advanced' and done['n'] == 0
                     and all(done[k] == 0 for k in ('new_quality_images','reused_quality_images','new_timing_calls'))
                     and (selection['gate_status'],selection['validation_n']) in (('closed_unit',0),('measured',400))
                     and not any((root/f).exists() for f in ('ordinary','attempts','source_route.json','execution.json','latency.json','confirmation.json')),
                     'Unexpected FLUX final work after a closed gate')
        rejected.append(dict(model='flux', study=root.name, **audit))
        return audit

    require = plot.require
    score_path, time_path = root/'confirmation.json', root/'latency.json'
    score, clock = plot.read(score_path), plot.read(time_path)
    execution, route = plot.read(root/'execution.json'), plot.read(root/'source_route.json')
    arms = final.ARMS
    ids = [r['id'] for r in rows]
    manifest = plot.digest(final.common.MANIFEST)
    group_hash = final.objhash(final.groups(rows).tolist())
    run = plot.digest(root/'execution.json')
    require(done['status'] == 'measured' and selection['gate_status'] == 'measured' and selection['validation_n'] == 400
            and done['n'] == score['n'] == spec['n'] == len(ids) == len(set(ids)) == 5000
            and (spec['model'],spec['steps'],spec['resolution'],spec['batch_size']) == ('FLUX.1-schnell',4,1024,1)
            and manifest == spec['final_manifest_sha256'] == score['final_manifest_sha256']
            and group_hash == spec['groups_sha256'] == score['groups_sha256']
            and done['confirmation_sha256'] == plot.digest(score_path)
            and done['latency_sha256'] == score['latency_sha256'] == plot.digest(time_path)
            and done['run'] == score['run'] == run and execution['ordered_rows_sha256'] == final.objhash(rows)
            and done['selection_sha256'] == score['selection_sha256'] == route['selection_sha256'] == execution['selection_sha256']
            and score['source_route_sha256'] == execution['source_route_sha256'] == plot.digest(root/'source_route.json')
            and spec['role_order'] == score['roles'] == arms and score['median_seconds'] == clock['median_seconds']
            and len(timed) == 13 and execution['timing_rows_sha256'] == spec['timing']['timed_rows_sha256'] == final.objhash(timed),
            'Unmatched FLUX final cohort, checkpoint, clock or report')
    final.ordinary.validate_timing(clock, arms, timed, run, final.ordinary.timing_order(timed, arms))
    packed = selection['physical']
    require(packed == execution['physical'] == score['physical'] and set(packed) == set(arms) and len(set(packed.values())) == len(arms)
            and score['selected'] == selection['selected'] and score['static'] == selection['static'] == spec['static']
            and set(score['scores']) == set(arms) and set(score['feature_sha256']) == set(arms) | {'reference'}
            and set(score['contrasts']) == {'terminal_minus_'+a for a in CONTROLS},
            'Different final FLUX gains, physical roles or contrast set')
    fresh, reused = route['fresh'], route['reused']
    fresh_proof = score['fresh_proofs']['features']
    require(fresh == score['fresh'] and reused == score['reused'] and set(route['arms']) == set(reused)
            and set(fresh_proof) == set(fresh) and set(fresh).isdisjoint(reused) and set(fresh) | set(reused) == set(arms)
            and 'terminal' in fresh and reused.get('unit') == 'custom_unit' and reused.get('official') == 'official'
            and ('static' not in reused or reused['static'] == 'selected') and len(set(fresh)) == len(fresh),
            'Different inherited and fresh FLUX quality sources')
    require(route['reference']['sha256'] == score['feature_sha256']['reference'] == plot.digest(plot.ROOT/route['reference']['path'])
            and done['new_quality_images'] == score['work']['new_quality_images'] == len(fresh)*len(rows)
            and done['reused_quality_images'] == score['work']['reused_quality_images'] == len(reused)*len(rows)
            and done['new_timing_calls'] == score['work']['new_timing_calls'] == len(arms)*len(timed),
            'Different FLUX final reference or image and timing counts')
    gains = dict(unit=list(final.panel.BASE), terminal=score['selected'], static=score['static'], official=list(final.panel.BASE))
    point_rows, paired_rows = [], []
    for a in arms:
        if a in reused:
            proof = route['arms'][a]
            require(proof['donor_role'] == reused[a] and proof['gains'] == gains[a],
                    'Wrong donor arm for final FLUX quality')
        else:
            proof = fresh_proof[a]
            require(proof['feature']['path'] == plot.rel(root/'ordinary/features'/(a+'.npz')),
                    'Wrong fresh final FLUX feature path')
        source = plot.ROOT/proof['feature']['path']
        sha = score['feature_sha256'][a]
        require(sha == proof['feature']['sha256'] == plot.digest(source), 'Changed final FLUX feature archive')
        label, style = DISPLAY[a]
        params = dict(gains=gains[a], calls=spec['calls'][a], physical=packed[a], rank=32,
                      control='official' if a=='official' else 'custom', trajectory='ordinary', native_fused_groups=304,
                      checkpoint_sha256=spec['checkpoint'], custom_state_fingerprint=None if a=='official' else spec['custom_state'],
                      reference_array_sha256=route['reference']['array_sha256'],
                      quality_source='inherited' if a in reused else 'fresh', donor_role=reused.get(a))
        arm = plot.Arm(source,sha,score['scores'][a]['fid'],dict(samples=clock['samples'][a],median_seconds=clock['median_seconds'][a]),
                       params,[a],a,label,style)
        point_rows.append(plot.development_row('flux',PANEL,arm,len(rows),ids,manifest,4,score_path,time_path,choose))

    for a in CONTROLS:
        key = 'terminal_minus_'+a
        contrast = score['contrasts'][key]
        delta, bounds = contrast['delta'], contrast['approximate_t95']
        drops = [s['terminal']['fid'] - s[a]['fid'] for s in score['deleted_scores']]
        require(len(drops) == 10 and len(contrast['delete_group_deltas']) == 10
                and all(math.isclose(x,y,abs_tol=1e-7,rel_tol=0.) for x,y in zip(drops,contrast['delete_group_deltas'])),
                'Wrong delete-group FIDs in final FLUX contrast')
        mean = math.fsum(drops)/10
        se = math.sqrt(.9*math.fsum((v-mean)**2 for v in drops))
        half_width = float(final.t.ppf(.975,9))*se
        require(contrast['candidate'] == 'terminal' and contrast['control'] == a
                and math.isclose(delta, score['scores']['terminal']['fid'] - score['scores'][a]['fid'], rel_tol=0., abs_tol=1e-7)
                and math.isclose(contrast['se'],se,abs_tol=1e-7,rel_tol=0.)
                and len(bounds)==2 and all(math.isclose(x,y,abs_tol=1e-7,rel_tol=0.)
                                           for x,y in zip(bounds,(delta-half_width,delta+half_width))),
                'Different paired final FLUX FID contrast')
        paired_rows.append(dict(model='flux',protocol=PANEL,contrast=key,candidate='terminal',baseline=a,primary=a=='static',
                                difference=delta,approximate_t95=bounds,groups=10,group_hash=group_hash,
                                source=plot.rel(score_path),source_sha256=done['confirmation_sha256']))
    points.extend(point_rows)
    intervals.extend(paired_rows)
    return dict(audit, physical=packed, source_route_sha256=score['source_route_sha256'],
                quality_sources={r['method']:r['feature_path'] for r in point_rows}, fresh=fresh, reused=reused,
                work=score['work'], reference=route['reference'], ordinary_run=run)


def common_contrasts(plot, metrics, rows, paired, cohort, reference, canonical_array, read_bank):
    """Express the three comparisons in the common chart's reference feature space."""
    arms = {r['method']:r for r in rows}
    original = {d['baseline']:d for d in paired if (d['model'],d['protocol'])==('flux',PANEL)}
    plot.require(len(rows)==4 and set(arms)==set(final.ARMS) and set(original)==set(CONTROLS)
                 and all(d['candidate']=='terminal' and d['source_sha256']==arms['terminal']['score_sha256']
                         for d in original.values()), 'Missing matched final FLUX controls or paired FIDs')
    source_arrays = {json.loads(r['parameters_json'])['reference_array_sha256'] for r in rows}
    plot.require(len(source_arrays)==1, 'Multiple reference feature arrays in final FLUX comparison')
    if source_arrays=={canonical_array}:
        result = [dict(original[a],reference='same_array') for a in CONTROLS]
    else:
        labels = final.groups(cohort)
        group_hash = final.objhash(labels.tolist())
        key = '/'.join(('common-flux-terminal-final5000',plot.digest(final.OUT/'implementation.json'),
                        canonical_array,group_hash,*(arms[a]['feature_sha256'] for a in final.ARMS)))
        if key not in metrics.values:
            ids = [r['id'] for r in cohort]
            banks = {a:read_bank(plot,r['feature_path'],r['feature_sha256'],ids)[1] for a,r in arms.items()}
            metrics.values[key] = final.estimates(banks,reference,labels)['contrasts']
        contrasts = metrics.values[key]
        result = [dict(original[a],difference=contrasts['terminal_minus_'+a]['delta'],
                       approximate_t95=contrasts['terminal_minus_'+a]['approximate_t95'],
                       group_hash=group_hash,reference='common_array_recomputed') for a in CONTROLS]
    plot.require(all(math.isclose(d['difference'], arms['terminal']['fid']-arms[d['baseline']]['fid'],
                                  rel_tol=0.,abs_tol=1e-6) for d in result),
                 'Common-reference FLUX contrasts differ from the plotted FID5000 values')
    return result
