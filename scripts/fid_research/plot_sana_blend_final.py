"""Report the prospective common MJHQ5000 test of a terminal velocity blend selected by image FID."""
from pixart_scope_baselines400 import timing_order, validate_timing
from plot_sana_head_common import BLEND as PANEL, linked_arms
from plot_sana_head_final import common_cohort, read_bank, stock_source
from plot_sana_public import verified
from plot_sana_retimed_final import comparison
import plot_sana_terminal_blend as development
import sana_blend_final5000 as source


TITLE = 'SANA · FID-selected terminal velocity blend on the common final 5,000'
PROTOCOL_SHA = '02b075b432793b24aa8ae0799790517e79e4d116e3e75d1eea8ab90d0578ef5c'
require, objhash = source.require, source.objhash


def allocation(plot, root, parent):
    plan = plot.read(root/'protocol.json')
    spec = plot.read(parent/'holdout_protocol.json')
    require(plot.digest(root/'protocol.json') == PROTOCOL_SHA and plan['gate_sha256'] == plot.digest(root/'gate.json') == source.GATE
            and plan['holdout_protocol'] == plot.digest(parent/'holdout_protocol.json') == development.PLAN
            and plan['search_protocol'] == plot.digest(parent/'protocol.json') and plan['alphas'] == spec['alphas'] == source.search.WEIGHTS
            and plan['physical']['released'] == spec['stock_transformer'] and plan['scorer'] == spec['scorer']
            and (spec['native_projections'],spec['total_projections']) == (160,200), 'Different registered terminal blend deployment')
    selection, processes = source.holdout.chosen(spec)
    conf, end = (plot.read(parent/name) for name in ('confirmation.json','completion.json'))
    require(end['status']=='measured' and end['n']==conf['n']==400 and end['new_confirmation_images']==1600
            and end['confirmation']==plot.digest(parent/'confirmation.json')
            and conf['selection']==end['selection']==plot.digest(parent/'selection.json') and conf['protocol']==development.PLAN
            and end['latency']==conf['latency_sha256']==plot.digest(parent/'confirm/latency.json'),
            'Different verified terminal blend search, confirmation or clock')
    choice = source.eligibility(selection,conf)
    choice.update(protocol_sha256=PROTOCOL_SHA,verified_completion=plot.digest(parent/'completion.json'),
                  selection=end['selection'],confirmation=end['confirmation'],latency=end['latency'])
    require(choice==plot.read(root/'decision.json'), 'Different terminal blend promotion decision')
    return plan, spec, choice, [*processes,*conf['calls']['processes']]


def closed(plot, root, choice):
    decision = root/'decision.json'
    digest = plot.digest(decision)
    end = plot.read(root/'completion.json')
    require(end == dict(status='closed',n=0,new_final_images=0,reused_stock_images=0,new_timed_calls=0,decision=digest),
            'Closed terminal blend gate has a nonzero or unsealed allocation')
    reasons = []
    if choice['alpha'] == 0:
        reasons.append('stock won the repeated image-FID search')
    if choice['alpha'] != 0 and choice['native_winner_minus_stock400'] >= 0:
        reasons.append('the native holdout FID400 did not decrease')
    if choice['native_winner_over_stock400'] > 1.05:
        reasons.append('the native holdout median latency ratio exceeded 1.05')
    return dict(end,panel=PANEL,model='sana',study=root.name,selected=choice['selected'],alpha=choice['alpha'],
                reason=' and '.join(reasons),decision=plot.rel(decision),decision_sha256=digest,
                native_winner_minus_stock400=choice['native_winner_minus_stock400'],
                native_winner_over_stock400=choice['native_winner_over_stock400'],completion_sha256=plot.digest(root/'completion.json'))


def measured(plot, metrics, root, donor_root, plan, spec, choice, previous):
    cohort, labels = common_cohort(plot,plan,source.reference.archived.public.COMMON)
    donor, stock_receipts = stock_source(plot,donor_root,cohort,plan)
    arm = choice['selected']
    roles = {'stock':['native',0.],arm:['native',choice['alpha']]}
    traces = {a:source.holdout.deploy.expected_trace(spec,r) for a,r in roles.items()}
    physical = {a:objhash(t) for a,t in traces.items()}
    run = plot.digest(root/'execution.json')
    decision_hash = plot.digest(root/'decision.json')
    clock_hash = plot.digest(root/'latency.json')
    require(plot.read(root/'execution.json') == dict(protocol=PROTOCOL_SHA,decision=decision_hash,donor=donor['stock_completion_sha256'],
            embeddings=donor['embeddings_sha256'],timed_roles=roles,generated=[arm],traces=physical)
            and run!=donor['run'], 'Different released stock or selected terminal blend execution')
    end, report, clock = (plot.read(root/name) for name in ('completion.json','confirmation.json','latency.json'))
    require(end == dict(status='measured',n=5000,new_final_images=5000,reused_stock_images=5000,new_timed_calls=20,
                        decision=decision_hash,confirmation=plot.digest(root/'confirmation.json'),latency=clock_hash)
            and report['decision']==decision_hash and report['run']==run and report['stock_donor']==donor
            and report['n']==len(cohort) and (report['selected'],report['alpha'])==(arm,choice['alpha']),
            'Different final terminal blend population or measured deployment')
    calls, ordinary = report['calls'], report['ordinary']
    require(ordinary['n']==calls['n']==len(cohort) and ordinary['run']==run
            and set(ordinary['feature_sha256'])=={arm,'reference'} and set(ordinary['scores'])=={arm}
            and ordinary['order_sha256']==objhash(source.holdout.head.orders(cohort,[arm],'masked-kv/ordinary'))
            and calls['traces']=={arm:traces[arm]} and calls['processes']
            and set(map(tuple,calls['processes'])).isdisjoint(map(tuple,previous)),
            'Different final terminal solver trace, generation process or feature bank')
    validate_timing(clock,list(roles),cohort,run,timing_order(cohort,list(roles)))
    times = clock['median_seconds']
    require(report['latency_sha256']==clock_hash!=donor['latency_sha256'] and report['median_seconds']==times
            and report['timing_ratio']==times[arm]/times['stock'], 'Different terminal blend two-arm clock')
    settings = {a:dict(alpha=alpha,schedule_physical=physical[a],physical=plan['physical']['released'] if a=='stock' else physical[a])
                for a,(_,alpha) in roles.items()}
    names = {'stock':'Stock terminal step',arm:f"Terminal blend α={choice['alpha']:g}"}
    result, points, pair = comparison(plot,metrics,root,donor_root,PANEL,arm,plan,cohort,labels,donor,stock_receipts,
                                      report,clock,settings,names,read_bank)
    return dict(result,alpha=choice['alpha']), points, pair


def collect(plot, metrics, rows, paired, pending, rejected):
    root = plot.RESULTS/'sana'/source.OUT.name
    parent = root.parent/source.holdout.OUT.name
    if not (root/'protocol.json').is_file():
        return None
    missing = [plot.rel(p/'verified.sha256') for p in (parent,root) if not verified(plot,p)]
    if missing:
        pending.append(dict(model='sana',study=root.name,missing=missing))
        return None
    plan, spec, choice, previous = allocation(plot,root,parent)
    if not choice['promote']:
        result = closed(plot,root,choice)
        rejected.append(dict(result,status='not_advanced',source=result['decision'],sha256=result['decision_sha256']))
        return result
    donor = root.parent/source.reference.archived.public.OUT.name
    if not verified(plot,donor):
        pending.append(dict(model='sana',study=root.name,missing=[plot.rel(donor/'verified.sha256')]))
        return None
    result, points, pair = measured(plot,metrics,root,donor,plan,spec,choice,previous)
    rows.extend(points)
    paired.append(pair)
    return result


def published_rows(plot, metrics, rows, paired):
    expected, contrasts = [], []
    result = collect(plot,metrics,expected,contrasts,[],[])
    actual = linked_arms(rows,PANEL)
    require(set(actual)=={r['method'] for r in expected} and all(
        all(actual[r['method']].get(k)==v for k,v in r.items()) for r in expected),
        'Common chart differs from verified terminal blend deployment or clock')
    require([r for r in paired if (r['model'],r['protocol'])==('sana',PANEL)]==contrasts,
            'Common chart differs from verified terminal blend paired interval')
    return result if result and result['status']=='closed' else None


def markdown(result):
    if result is None:
        return []
    link = result['decision'].removeprefix('results/')
    lines = ['### Terminal velocity blend on the common MJHQ5000 cohort','']
    if result['status']=='closed':
        return lines+[f"The final gate closed because {result['reason']}. The search winner had α={result['alpha']:g}, "
                      f"held-out native ΔFID400 {result['native_winner_minus_stock400']:+.4f} and median latency ratio "
                      f"{result['native_winner_over_stock400']:.4f}. The final allocation used zero images and zero timed calls. "
                      f"[Decision](../../{link})",'']
    lines += ['| Native terminal velocity | FID5000 | 95% prompt-deletion interval | Median seconds/image |','|---|---:|---:|---:|']
    for a, stat in result['absolute'].items():
        lo,hi = stat['approximate_t95']
        name = 'Stock' if a=='stock' else f"α={result['alpha']:g}"
        lines.append(f"| {name} | {stat['fid']:.4f} | [{lo:.4f}, {hi:.4f}] | {stat['seconds']:.4f} |")
    pair = result['paired']
    lo,hi = pair['approximate_t95']
    lines += ['',f"The terminal blend minus stock gave ΔFID5000 {pair['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}] "
              f"across ten category-balanced deletion groups. The median latency ratio was {result['timing_ratio']:.4f}. "
              "The candidate generated 5,000 fresh images on the released stock prompts, seeds, embeddings and reference features. "
              "Both methods used ten timed calls in one new interleaved session. "
              f"[Decision](../../{link}) · [Quality](../../{result['score'].removeprefix('results/')}) · "
              f"[Timing](../../{result['clock'].removeprefix('results/')})",'']
    return lines
