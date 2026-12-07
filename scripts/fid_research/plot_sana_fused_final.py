"""Common FID5000 measurements from the released and rebuilt fused SANA backends."""
import json

import numpy as np
from scipy.stats import t

from compare_flux_supervisors import read_feature
from pixart_fid_kid_panel400 import orders
from pixart_kv_final5000 import gaussian_scores
from pixart_last_step_paired2000 import groups, objhash
from pixart_scope_baselines400 import timing_order, validate_timing
from plot_common_native_final import matrix_sha

PUBLIC = 'sana_public5000'
REBUILT = 'sana_exact_bias5000'
FOLDERS = {PUBLIC: 'public_bias_final5000_v1', REBUILT: 'exact_bias_final5000_v1'}
TITLES = {PUBLIC: 'SANA · released SVDQ on the common final 5,000',
          REBUILT: 'SANA · rebuilt zero and FID-selected half bias on the common final 5,000'}
PAIRS = (('half','zero'), ('half','released'), ('zero','released'))


def verified(plot, root, marker='verified.sha256'):
    end = root/'completion.json'
    sha = plot.digest(end)
    plot.require((root/marker).read_text().split() == [sha, plot.rel(end)], 'Changed verified SANA completion')
    return sha


def interval(delta, deletes):
    if len(deletes) != 10 or not np.isfinite([delta, *deletes]).all():
        raise ValueError('Incomplete paired SANA final delete groups')
    se = float(3 * np.std(deletes))
    width = t.ppf(.975, 9) * se
    return se, [delta-width, delta+width]


def checked_pair(plot, protocol, score_file, a, b, scores, omitted, saved, group_hash, primary):
    difference = scores[a]['fid'] - scores[b]['fid']
    drops = [s[a]['fid']-s[b]['fid'] for s in omitted]
    se, bounds = interval(difference, drops)
    def check(x,y):
        return np.allclose(x,y,rtol=0,atol=1e-7)
    plot.require(check(saved['delta'], difference) and check(saved['approximate_t95'], bounds)
                 and check(saved.get('se', saved.get('delete_group_se')), se)
                 and (protocol != REBUILT or check(saved['deleted'], drops)), 'Changed paired final SANA interval')
    return dict(model='sana', protocol=protocol, contrast=a+'_minus_'+b, primary=primary, candidate=a, baseline=b,
                difference=difference, approximate_t95=bounds, groups=10, group_hash=group_hash,
                source=plot.rel(score_file), source_sha256=plot.digest(score_file))


def measurements(plot, metrics, root, protocol, rows, hashes, receipts, order, medians, selection, plan, ex, score, end):
    run = plot.digest(root/'execution.json')
    arms = ex['arms']
    clock = plot.read(root/'latency.json')
    plot.require(len(rows) == plan['n'] == score['n'] == end['n'] == 5000 and score['run'] == end['run'] == run
                 and end['status'] == 'measured' and end['confirmation_sha256'] == plot.digest(root/'confirmation.json')
                 and end['latency_sha256'] == plot.digest(root/'latency.json') and medians == clock['median_seconds']
                 and ex['protocol_sha256'] == plot.digest(root/'protocol.json')
                 and ex['references_sha256'] == plan['reference_sha256'] and ex['gpu'] == plan['gpu'] == 'NVIDIA GeForce RTX 5090'
                 and plan['model'] == 'SANA-1.6B' and plan['ordered_rows_sha256'] == objhash(rows)
                 and set(hashes) == {'reference', *arms} and order == objhash(orders(rows, arms, 'masked-kv/ordinary'))
                 and set(ex['physical']) == set(arms) and len(set(ex['physical'].values())) == len(arms),
                 'Unmatched fused SANA completion, weights, cohort or clock')
    validate_timing(clock, arms, rows, run, timing_order(rows, arms))
    built = []
    ids = [r['id'] for r in rows]
    scores = score['statistics']['scores']
    for key in ['reference', *arms]:
        path = root/'ordinary/features'/(key+'.npz')
        policy = dict(plan['scorer'], run=run, source=key, ordered_receipts_sha256=receipts)
        bank, metadata = read_feature(path, rows, hashes[key], policy)
        plot.require(bank.dtype == np.float32 and len(metadata['image_hashes']) == len(rows), 'Different SANA extraction')
        if key == 'reference':
            plot.require(objhash(metadata['image_hashes']) == plan['reference_sha256'], 'Different SANA reference images')
            reference = (hashes[key], bank)
            reference_array = matrix_sha(bank)
            continue
        fid = metrics.fid((hashes[key], bank), reference)
        plot.require(np.isclose(fid, scores[key]['fid'], atol=1e-5, rtol=0), 'Wrong final SANA FID')
        params = dict(physical=ex['physical'][key], protocol_sha256=ex['protocol_sha256'], run=run,
                      completion_sha256=plot.digest(root/'completion.json'),
                      backend='original wheel' if protocol == PUBLIC else 'rebuilt', reference_array_sha256=reference_array,
                      native_projections=160, total_projections=200)
        if protocol == REBUILT:
            params.update(extension_sha256=plan['extension_sha256'], bias_strength=.5 if key=='half' else 0.,
                          donor_completion_sha256=ex['donor_completion_sha256'], selected_biases_sha256=plan['selected_biases_sha256'])
            label, style = ('Rebuilt, zero bias','svd') if key=='zero' else ('Rebuilt, FID-selected half bias','gain')
        else:
            params['decision_sha256'] = ex['decision_sha256']
            label, style = ('Released SVDQ','official') if key=='stock' else (f'FID-selected {key} overlay','gain')
        arm = plot.Arm(path, hashes[key], scores[key]['fid'], dict(samples=clock['samples'][key], median_seconds=medians[key]),
                       params, [key], key, label, style)
        row = plot.development_row('sana', protocol, arm, len(ids), ids, plan['manifest_sha256'], 20,
                                   root/'confirmation.json', root/'latency.json', selection)
        built.append(dict(row, native_projection_count=160, total_projection_count=200))
    return built, reference_array


def collect(plot, metrics, points, paired, pending):
    roots = {k:plot.RESULTS/'sana'/v for k,v in FOLDERS.items()}
    ready = {k:(v/'verified.sha256').is_file() for k,v in roots.items()}
    for key, root in roots.items():
        if not ready[key]:
            pending.append(dict(model='sana', study=root.name, missing=[plot.rel(root/'verified.sha256')]))
    if not ready[PUBLIC]:
        plot.require(not ready[REBUILT], 'Verified rebuilt SANA result without its released donor')
        return

    release = roots[PUBLIC]
    release_sha = verified(plot, release)
    manifest = plot.RESULTS/'fid_protocol/final5000.json'
    rows = plot.read(manifest)
    manifest_sha = plot.digest(manifest)
    group_hash = objhash(groups(rows).tolist())
    plan, decision, ex, score, end = [plot.read(release/f) for f in (
        'protocol.json','decision.json','execution.json','confirmation.json','completion.json')]
    dev = release.parent/'public_bias_fid_v1'
    decision_path = release/'decision.json'
    choice = plot.read(dev/'selection.json')
    development = plot.read(dev/'confirmation.json')
    dev_end = plot.read(dev/'completion.json')
    fit = plot.read(dev/'protocol.json')
    physical = fit['physical']
    winner = decision['winner']
    delta = development['selected_minus_stock']['full']
    ratio = development['median_seconds'][winner] / development['median_seconds']['stock']
    plot.require(dev_end['status']=='measured' and dev_end['n']==development['n']==400 and
                 dev_end['confirmation_sha256']==decision['confirmation_sha256'] and
                 dev_end['selection_sha256']==decision['selection_sha256'] and development['selected']==winner and
                 np.isclose(delta['candidate']['fid']-delta['original']['fid'],decision['delta400'],atol=1e-7,rtol=0)
                 and ratio==decision['ratio400'] and plan['scorer']==fit['scorer'], 'Wrong released SANA gate')
    allowed = (physical[winner] != physical['stock'] and decision['delta400'] < 0 and 0 < decision['ratio400'] <= 1.05)
    arms = ['stock',winner] if allowed else ['stock']
    scores = score['statistics']['scores']
    plot.require(plan['manifest_sha256'] == manifest_sha and plan['group_assignments_sha256'] == group_hash
                 and (plan['resolution'],plan['steps'],plan['guidance'],plan['batch']) == (1024,20,4.5,1)
                 and plan['common_protocol_sha256'] == plot.digest(plot.RESULTS/'fid_protocol/unified_native_final5000/protocol.json')
                 and verified(plot,dev) == decision['completion_sha256'] and decision['winner'] == choice['selected']
                 and decision['selection_sha256'] == plot.digest(dev/'selection.json')
                 and decision['confirmation_sha256'] == plot.digest(dev/'confirmation.json')
                 and plan['fit_protocol_sha256'] == plot.digest(dev/'protocol.json')
                 and decision['protocol_sha256'] == ex['protocol_sha256'] and decision['advance'] == allowed
                 and decision['physical'] == ex['physical'] == score['physical'] == {a:physical[a] for a in arms}
                 and decision['arms'] == ex['arms'] == score['arms'] == arms and end['unique_arms'] == len(arms)
                 and set(scores) == set(arms) and score['decision_sha256'] == ex['decision_sha256'] == plot.digest(decision_path)
                 and score['latency_sha256'] == end['latency_sha256'], 'Different released SANA decision or ordinary controls')
    built, real_sha = measurements(plot, metrics, release, PUBLIC, rows, score['feature_sha256'], score['rows_sha256'],
                                   score['order_sha256'], score['median_seconds'], decision_path, plan, ex, score, end)
    contrasts = []
    if allowed:
        contrasts.append(checked_pair(plot, PUBLIC, release/'confirmation.json', winner, 'stock', scores,
                         score['statistics']['deleted'], score['statistics']['contrast'], group_hash, True))

    if ready[REBUILT]:
        root = roots[REBUILT]
        verified(plot, root)
        spec, execution, report, done = [plot.read(root/f) for f in (
            'protocol.json','execution.json','confirmation.json','completion.json')]
        source = root.parent/'exact_bias_fid_v1'
        selection = source/'selection.json'
        binding = plot.read(source/'binding.json')
        donor = dict(stock_completion_sha256=release_sha, run=end['run'], embeddings_sha256=ex['embeddings_sha256'],
                     feature_sha256=score['feature_sha256'], score=scores['stock'], seconds=score['median_seconds']['stock'],
                     clock=plot.rel(release/'latency.json'), latency_sha256=end['latency_sha256'])
        ordinary, timing, stats = report['ordinary'], report['rebuilt_timing'], report['statistics']
        plot.require(arms == ['stock'] and all(spec[k] == plan[k] for k in ('common_protocol_sha256','manifest_sha256',
                     'ordered_rows_sha256','reference_sha256','group_assignments_sha256','scorer','gpu'))
                     and spec['settings'] == dict(resolution=1024,steps=20,guidance=4.5,batch_size=1)
                     and report['manifest_sha256'] == manifest_sha and report['groups_sha256'] == group_hash
                     and spec['stock_protocol_sha256'] == ex['protocol_sha256'] and spec['stock_decision_sha256'] == ex['decision_sha256']
                     and spec['binding_sha256'] == plot.digest(source/'binding.json') and spec['selection_sha256'] == plot.digest(selection)
                     and spec['development_completed_sha256'] == verified(plot, source, 'completion.verified.sha256')
                     and spec['selected_biases_sha256'] == plot.read(selection)['checkpoint_sha256']
                     and spec['build_sha256'] == binding['build_sha256'] and spec['extension_sha256'] == binding['extension_sha256']
                     and spec['wrapper_sha256'] == binding['transformer_sha256'] and spec['external'] == 'released'
                     and spec['arms'] == execution['arms'] == ['zero','half'] and spec['physical'] == report['physical']
                     == dict(released=physical['stock'], **{a:binding['physical'][a] for a in spec['arms']})
                     and execution['physical'] == {a:spec['physical'][a] for a in spec['arms']} and len(set(spec['physical'].values())) == 3
                     and report['external'] == donor and execution['embeddings_sha256'] == donor['embeddings_sha256']
                     and done['stock_completion_sha256'] == execution['donor_completion_sha256'] == release_sha
                     and timing['sha256'] == done['latency_sha256'] != end['latency_sha256'] and timing['clock'] == plot.rel(root/'latency.json')
                     and ordinary['run'] == report['run'] and ordinary['n'] == 5000 and report['new_images'] == spec['new_images'] == 10000
                     and all(np.isclose(v,stats['scores']['released'][k],atol=1e-5,rtol=0) for k,v in scores['stock'].items())
                     and set(stats['scores']) == set(spec['physical'])
                     and set(stats['contrasts']) == {a+'_minus_'+b for a,b in PAIRS}, 'Different rebuilt SANA control, donor or clock')
        added, reference = measurements(plot, metrics, root, REBUILT, rows, ordinary['feature_sha256'], ordinary['ordered_receipts_sha256'],
                                        ordinary['order_sha256'], timing['seconds'], selection, spec, execution, report, done)
        plot.require(reference == real_sha, 'Rebuilt and released SANA reference matrices differ')
        for a,b in PAIRS:
            contrasts.append(checked_pair(plot, REBUILT, root/'confirmation.json', a,b,stats['scores'],stats['deleted_scores'],
                                          stats['contrasts'][a+'_minus_'+b],group_hash,(a,b)==PAIRS[0]))
        built.extend(added)
    paired.extend(contrasts)
    points.extend(built)
    return dict(measurements=[dict(backend=r['protocol'],method=r['method'],fid=r['fid'],seconds=r['seconds']) for r in built],
                contrasts=contrasts)


def published_rows(plot, rows):
    """Bind common-chart rows to the completed original-wheel and rebuilt publications before opening features."""
    found = {}
    for key,folder in FOLDERS.items():
        root = plot.RESULTS/'sana'/folder
        subset = [r for r in rows if (r['model'],r['protocol'])==('sana',key)]
        if not (root/'verified.sha256').is_file():
            plot.require(not subset, 'Unverified SANA points in the common final chart')
            continue
        verified(plot,root)
        end = plot.read(root/'completion.json')
        ex = plot.read(root/'execution.json')
        report = plot.read(root/'confirmation.json')
        ordinary = report if key==PUBLIC else report['ordinary']
        plot.require(len(subset)==len(ex['arms']) and {r['method'] for r in subset}==set(ex['arms'])
                     and end['status']=='measured' and end['n']==5000 and end['run']==plot.digest(root/'execution.json')
                     and end['confirmation_sha256']==plot.digest(root/'confirmation.json')
                     and end['latency_sha256']==plot.digest(root/'latency.json'), 'Missing verified SANA final deployment')
        for r in subset:
            a = r['method']
            plot.require(r['score_sha256']==end['confirmation_sha256'] and r['score_source']==plot.rel(root/'confirmation.json')
                         and r['timing_sha256']==end['latency_sha256'] and r['timing_source']==plot.rel(root/'latency.json')
                         and r['feature_sha256']==ordinary['feature_sha256'][a]
                         and r['feature_path']==plot.rel(root/'ordinary/features'/(a+'.npz'))
                         and json.loads(r['parameters_json'])['physical']==ex['physical'][a], 'Unmatched common fused SANA point')
        found[key]=ex['arms']
    plot.require(REBUILT not in found or found.get(PUBLIC)==['stock'], 'Missing released SANA donor in the common chart')


def common_contrasts(plot, metrics, rows, paired, cohort, reference, canonical_sha, bank):
    fused = [r for r in rows if r['protocol'] in TITLES]
    if not fused:
        return []
    selected = {r['method']:r for r in fused}
    pairs = [d for d in paired if d['protocol'] in TITLES and d['model']=='sana']
    rebuilt = any(r['protocol']==REBUILT for r in fused)
    expected = set(PAIRS) if rebuilt else {(r['method'],'stock') for r in fused if r['method']!='stock'}
    plot.require(len(selected)==len(fused) and 'stock' in selected and len(pairs)==len(expected)
                 and {(d['candidate'],d['baseline']) for d in pairs} == expected
                 and all(d['source_sha256']==selected[d['candidate']]['score_sha256'] for d in pairs), 'Missing paired SANA final result')
    if not pairs:
        return []
    arrays = {json.loads(r['parameters_json'])['reference_array_sha256'] for r in fused}
    plot.require(len(arrays)==1, 'Different SANA final reference matrices')
    selected['released'] = selected['stock']
    canonical = arrays != {canonical_sha}
    if canonical:
        labels = groups(cohort)
        group_hash = objhash(labels.tolist())
        plot.require(all(d['group_hash']==group_hash for d in pairs), 'Different common SANA delete groups')
        needed = sorted({role for pair in expected for role in pair})
        key = '/'.join(['sana-fused-final-deletes-v1', canonical_sha,group_hash,*(selected[a]['feature_sha256'] for a in needed)])
        if key not in metrics.values:
            ids = [r['id'] for r in cohort]
            banks = {a:bank(plot,selected[a]['feature_path'],selected[a]['feature_sha256'],ids)[1] for a in needed}
            metrics.values[key] = [gaussian_scores(banks, reference, labels!=i) for i in range(10)]
        deletes = metrics.values[key]
    result = []
    for d in pairs:
        a,b = d['candidate'], d['baseline']
        delta = selected[a]['fid']-selected[b]['fid']
        if canonical:
            _, bounds = interval(delta, [s[a]['fid']-s[b]['fid'] for s in deletes])
        else:
            plot.require(np.isclose(delta,d['difference'],atol=1e-5,rtol=0), 'Wrong common SANA paired delta')
            bounds = d['approximate_t95']
        result.append(dict(d,difference=delta,approximate_t95=bounds,reference='common_array_recomputed' if canonical else 'same_array'))
    return result


def markdown(audit):
    if not audit:
        return []
    stock = audit['measurements'][0]
    lines = [f"The original-wheel SANA SVDQ release measured FID5000 {stock['fid']:.4f} at {stock['seconds']:.4f} s/image."]
    for d in audit['contrasts']:
        lo, hi = d['approximate_t95']
        lines.append(f"{d['candidate'].capitalize()} minus {d['baseline']} changed FID5000 by {d['difference']:+.4f} "
                     f"(paired t(9) 95% interval [{lo:+.4f}, {hi:+.4f}]).")
    if any(d['protocol']==REBUILT for d in audit['contrasts']):
        lines.append('Zero and half share the rebuilt timing session. The original wheel was timed separately.')
    return [' '.join(lines), '']
