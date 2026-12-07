"""Publish the gated SANA midpoint comparison on the common 5,000-image cohort."""
import numpy as np

from pixart_scope_baselines400 import timing_order, validate_timing
from plot_common_native_final import matrix_sha
from plot_sana_fused_final import interval
from plot_sana_head_common import MIDPOINT as PANEL
from plot_sana_head_final import common_cohort, read_bank, stock_source
from plot_sana_midpoint import NAMES
from plot_sana_public import verified
import sana_midpoint_final5000 as source


TITLE = 'SANA · FID-selected midpoint history on the common final 5,000'
PROTOCOL_SHA = 'cf00edafc718b4a9dea4dcadee808c199dfa75875c755134646137c4b8732b12'
require = source.require
objhash = source.objhash
verify = source.midpoint.head.verify_numbers


def allocation(plot, root, parent):
    plan, spec = (plot.read(path/'protocol.json') for path in (root, parent))
    require(plot.digest(root/'protocol.json') == PROTOCOL_SHA and plot.digest(parent/'protocol.json') == source.PARENT
            and plan['parent_protocol_sha256'] == source.PARENT
            and plan['schedules'] == spec['schedules'] and plan['physical']['released'] == spec['stock_transformer'],
            'Wrong midpoint final registration or release')
    completion, choice, report = (plot.read(parent/file) for file in ('completion.json','selection.json','confirmation.json'))
    sessions = {p:plot.digest(parent/p/'completion.json') for p in source.midpoint.PASSES}
    require(completion['status'] == 'measured' and completion['n'] == report['n'] == choice['prompts'] == 400
            and completion['new_search_images'] == choice['fresh_images'] == 2400 and completion['new_confirmation_images'] == 1600
            and choice['protocol'] == report['protocol'] == source.PARENT and choice['sessions'] == sessions
            and completion['confirmation'] == plot.digest(parent/'confirmation.json')
            and completion['selection'] == report['selection'] == plot.digest(parent/'selection.json')
            and completion['holdout'] == report['holdout'] == plot.digest(parent/'confirm/completion.json')
            and completion['latency'] == report['timing']['latency_sha256'] == plot.digest(parent/'confirm/latency.json'),
            'Midpoint decision refers to different development images or timing')
    result = source.decision_values(spec, choice, report)
    result.update(protocol_sha256=PROTOCOL_SHA, parent=dict(verified_completion=plot.digest(parent/'completion.json'),
                  selection=completion['selection'],confirmation=completion['confirmation'],latency=completion['latency'],sessions=sessions))
    require(result == plot.read(root/'decision.json'), 'Midpoint gate differs from the registered FID and latency allocation')
    return spec, plan, result


def measured(plot, metrics, root, donor_root, spec, plan, choice):
    cohort, labels = common_cohort(plot, plan, source.final.archived.public.COMMON)
    ids = [r['id'] for r in cohort]
    arm = choice['selected']
    roles = ['stock',arm]
    traces = {a:source.midpoint.solver.expected_trace(spec, ('native',a)) for a in roles}
    physical = {a:objhash(trace) for a,trace in traces.items()}
    selection, score, clock = (root/name for name in ('decision.json','confirmation.json','latency.json'))
    decision_hash, score_hash, clock_hash = map(plot.digest, (selection,score,clock))
    ex = plot.read(root/'execution.json')
    run = plot.digest(root/'execution.json')
    donor, stock_receipts = stock_source(plot, donor_root, cohort, plan)
    require(ex == dict(protocol_sha256=PROTOCOL_SHA,decision_sha256=decision_hash,embeddings_sha256=donor['embeddings_sha256'],
                       physical=physical,score_source=donor['stock_completion_sha256'],stock_run=donor['run'],
                       timed_arms=roles,generated_arms=[arm])
            and choice['physical'] == physical[arm] and run != donor['run'], 'Midpoint final deployment or stock donor differs')
    end, report = plot.read(root/'completion.json'), plot.read(score)
    require(end == dict(status='measured', n=5000, selected=arm, run=run, new_final_images=5000, reused_stock_images=5000,
                        confirmation_sha256=score_hash, clock_sha256=clock_hash, decision_sha256=decision_hash,
                        stock_completion_sha256=donor['stock_completion_sha256'])
            and report['n'] == report['new_quality_images'] == report['reused_stock_images'] == len(ids)
            and report['stage'] == 'final5000' and report['run'] == run and report['selected'] == arm
            and report['physical'] == physical and report['schedule'] == choice['schedule']
            and report['stock_donor'] == donor and report['decision_sha256'] == decision_hash
            and report['groups_sha256'] == plan['group_assignments_sha256'], 'Midpoint final scores or sources changed')
    ordinary = report['ordinary']
    calls = report['calls']
    require(ordinary['n'] == calls['n'] == len(ids) and ordinary['run'] == run and calls['sessions'] and calls['processes']
            and calls['trace'] == {arm:traces[arm]} and set(ordinary['feature_sha256']) == {arm,'reference'}
            and set(ordinary['scores']) == {arm}
            and ordinary['order_sha256'] == objhash(source.midpoint.head.orders(cohort,[arm],'masked-kv/ordinary')),
            'Different midpoint trajectories, order or feature bank')
    raw = plot.read(clock)
    validate_timing(raw, roles, cohort, run, timing_order(cohort,roles))
    seconds = raw['median_seconds']
    require(report['clock_sha256'] == clock_hash != donor['latency_sha256'] and report['median_seconds'] == seconds
            and report['timing_ratio'] == seconds[arm]/seconds['stock'], 'Midpoint comparison needs its own two-arm clock')

    banks, hashes, paths = {}, {}, {}
    real = None
    for key, folder, receipts, bank_hashes, generation in [
        ('stock', donor_root, stock_receipts, donor['feature_sha256'], donor['run']),
        (arm, root, ordinary['ordered_receipts_sha256'], ordinary['feature_sha256'], run),
    ]:
        ref, meta, _ = read_bank(plot, folder, cohort, bank_hashes, 'reference', plan['scorer'], generation, receipts)
        require(objhash(meta['image_hashes']) == plan['reference_sha256'] and (real is None or np.array_equal(real, ref)),
                'Different midpoint and released stock reference features')
        real = ref
        banks[key], _, paths[key] = read_bank(plot, folder, cohort, bank_hashes, key, plan['scorer'], generation, receipts)
        hashes[key] = bank_hashes[key]
    ref_sha = matrix_sha(real)
    cache_key = '/'.join((PANEL,PROTOCOL_SHA,arm,hashes['stock'],hashes[arm],ref_sha,report['groups_sha256']))
    if cache_key not in metrics.values:
        metrics.values[cache_key] = source.estimates(banks, real, labels, dict(selected=arm,baseline='stock'))
    stats = metrics.values[cache_key]
    verify(stats, report['statistics'])
    verify(stats['scores']['stock'], donor['score'])
    require(abs(stats['scores'][arm]['fid'] - ordinary['scores'][arm]['fid']) < 1e-5, 'Different ordinary midpoint FID')
    points, absolute = [], {}
    for role in roles:
        stock = role == 'stock'
        value = stats['scores'][role]['fid']
        se, bounds = interval(value, [v[role]['fid'] for v in stats['deleted_scores']])
        origin = donor_root/'confirmation.json' if stock else score
        params = dict(physical=plan['physical']['released'] if stock else physical[role], schedule_physical=physical[role],
                      transformer=plan['physical']['released'], generation_run=donor['run'] if stock else run, timing_run=run,
                      history_schedule=role, history_coefficients=spec['schedules'][role],
                      reference_array_sha256=ref_sha, native_projections=160, total_projections=200,
                      donor_completion_sha256=donor['stock_completion_sha256'], donor_execution_sha256=donor['run'],
                      donor_feature_sha256=hashes['stock'], generation_score_source=plot.rel(origin), generation_score_sha256=plot.digest(origin))
        config = plot.Arm(paths[role], hashes[role], value, dict(median_seconds=seconds[role],samples=raw['samples'][role]),
                          params, [role], role, 'Stock midpoint' if stock else NAMES[role], 'official' if stock else 'gain')
        row = plot.development_row('sana',PANEL,config,len(ids),ids,plan['panel']['manifest_sha256'],20,score,clock,selection)
        points.append(dict(row,fid_t95_lo=bounds[0],fid_t95_hi=bounds[1],fid_delete_se=se,
                           native_projection_count=160,total_projection_count=200))
        absolute[role] = dict(fid=value,se=se,approximate_t95=bounds,seconds=seconds[role])
    delta = stats['contrasts']['selected_minus_baseline']
    pair = dict(model='sana',protocol=PANEL,contrast=arm+'_minus_stock',candidate=arm,baseline='stock',primary=True,
                difference=delta['delta'],approximate_t95=delta['approximate_t95'],se=delta['se'],groups=10,
                group_hash=report['groups_sha256'],source=plot.rel(score),source_sha256=score_hash)
    evidence = dict(panel=PANEL,status='measured',selected=arm,n=len(ids),new_final_images=len(ids),reused_stock_images=len(ids),
                    new_timed_calls=choice['new_timed_calls'],absolute=absolute,paired=pair,reference_array_sha256=ref_sha,
                    clock=plot.rel(clock),clock_sha256=clock_hash,donor_clock=donor['clock'],timing_ratio=report['timing_ratio'],
                    decision=plot.rel(selection),score=plot.rel(score),score_sha256=score_hash)
    return evidence, points, pair


def closed_evidence(plot, root, choice):
    decision = root/'decision.json'
    end = plot.read(root/'completion.json')
    require(end == dict(status='closed',selected=choice['selected'],new_final_images=0,reused_stock_images=0,new_timed_calls=0,
                        decision_sha256=plot.digest(decision)), 'Closed midpoint gate has a nonzero or unsealed allocation')
    reasons = []
    if choice['selected'] == 'stock':
        reasons.append('stock won the repeated image-FID search')
    else:
        if choice['native_winner_minus_stock400'] >= 0:
            reasons.append('the held-out native FID400 did not decrease')
        if choice['native_winner_over_stock400'] > 1.05:
            reasons.append('the held-out native latency ratio exceeded 1.05')
    return dict(panel=PANEL,model='sana',study=root.name,status='closed',n=0,selected=choice['selected'],
                new_final_images=0,reused_stock_images=0,new_timed_calls=0,reason=' and '.join(reasons),
                native_winner_minus_stock400=choice['native_winner_minus_stock400'],
                native_winner_over_stock400=choice['native_winner_over_stock400'],
                decision=plot.rel(decision),decision_sha256=plot.digest(decision),completion_sha256=plot.digest(root/'completion.json'))


def collect(plot, metrics, rows, paired, pending, rejected):
    root, parent = source.OUT, source.midpoint.OUT
    if not (root/'protocol.json').is_file():
        return None
    required = [root/'verified.sha256', parent/'verified.sha256']
    missing = [plot.rel(path) for path in required if not path.is_file()]
    if missing:
        pending.append(dict(model='sana',study=root.name,missing=missing))
        return None
    verified(plot,root)
    verified(plot,parent)
    spec, plan, choice = allocation(plot,root,parent)
    if not choice['promote']:
        evidence = closed_evidence(plot,root,choice)
        rejected.append(dict(evidence,status='not_advanced',source=evidence['decision'],sha256=evidence['decision_sha256']))
        return evidence
    donor = source.final.archived.public.OUT
    if not verified(plot,donor):
        pending.append(dict(model='sana',study=root.name,missing=[plot.rel(donor/'verified.sha256')]))
        return None
    evidence, points, pair = measured(plot,metrics,root,donor,spec,plan,choice)
    rows.extend(points)
    paired.append(pair)
    return evidence


def markdown(evidence):
    if evidence is None:
        return []
    e = evidence
    decision = e['decision'].removeprefix('results/')
    lines = ['### SANA midpoint history on the common MJHQ5000 cohort', '']
    if e['status'] == 'closed':
        return lines + [f"The final gate closed because {e['reason']}. The native search winner minus stock gave "
                        f"ΔFID400 {e['native_winner_minus_stock400']:+.4f} and a median latency ratio of "
                        f"{e['native_winner_over_stock400']:.4f} on the development holdout. The final allocation used zero images "
                        f"and zero timed calls. [Decision](../../{decision})", '']
    lines += ['| Native midpoint schedule | FID5000 | 95% prompt-deletion interval | Median s/image |', '|---|---:|---:|---:|']
    for role, stat in e['absolute'].items():
        lo, hi = stat['approximate_t95']
        lines.append(f"| {NAMES[role]} | {stat['fid']:.4f} | [{lo:.4f}, {hi:.4f}] | {stat['seconds']:.4f} |")
    pair = e['paired']
    lo, hi = pair['approximate_t95']
    lines += ['', f"The promoted schedule minus stock gave ΔFID5000 {pair['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}]. "
              f"The median latency ratio was {e['timing_ratio']:.4f}. The candidate generated 5,000 fresh images and reused "
              '5,000 released-stock images from a separate session. Both arms share prompts, seeds, cached embeddings, '
              'reference features, and ten category-balanced deletion groups. A fresh interleaved clock measured both schedules. '
              f"[Decision](../../{decision}) · [Quality](../../{e['score'].removeprefix('results/')}) · "
              f"[Timing](../../{e['clock'].removeprefix('results/')})",'']
    return lines
