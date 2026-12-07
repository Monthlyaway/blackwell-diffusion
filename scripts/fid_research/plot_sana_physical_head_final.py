"""Read matched MJHQ5000 stock and trained terminal-head endpoints with their paired remeasurement."""
import csv

from pixart_scope_baselines400 import timing_order, validate_timing
from plot_sana_head_final import common_cohort,read_bank,stock_source
from plot_sana_public import verified
from plot_sana_retimed_final import comparison
import sana_physical_head_final5000 as source

PANEL = source.PANEL
TITLE = 'SANA · FID-trained terminal output matrix on the common final 5,000'
PROTOCOL_SHA = '893732f704ff57bb5ceecb7b63899ef9df62760af16efb3187bd94f05739aa55'
LABELS = {'stock':'Released output head','candidate':'FID-trained terminal head'}


def check_table(plot,root,donor,plan,report,clock):
    with (root/'deployment_sources.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    with (donor/'deployment_sources.csv').open(newline='') as f:
        archived = list(csv.DictReader(f))
    plot.require(len(archived) == 1 and len(rows) == 3 and rows[:1] == archived, 'Different original release clock')
    for arm,row in zip(source.ARMS,rows[1:],strict=True):
        origin = donor if arm == 'stock' else root
        hashes = report['donor' if arm == 'stock' else 'ordinary']['feature_sha256']
        samples = [s['seconds'] for s in clock['samples'][arm]]
        plot.require((row['model'],row['protocol'],row['method']) == ('sana',PANEL,arm)
                     and (int(row['count']),int(row['steps']),int(row['resolution']),int(row['calls'])) == (5000,20,1024,10)
                     and (row['manifest'],row['manifest_sha256']) == (plan['panel']['manifest'],plan['panel']['manifest_sha256'])
                     and (row['generated'],row['generated_sha256']) == (plot.rel(origin/'ordinary/features'/(arm+'.npz')),hashes[arm])
                     and (row['reference'],row['reference_sha256']) == (plot.rel(origin/'ordinary/features/reference.npz'),hashes['reference'])
                     and (row['score_source'],row['score_sha256'],row['fid_key']) == (plot.rel(root/'quality.json'),plot.digest(root/'quality.json'),f'statistics/scores/{arm}/fid')
                     and (row['timing_source'],row['timing_sha256'],row['samples_key']) == (plot.rel(root/'latency.json'),plot.digest(root/'latency.json'),'samples/'+arm)
                     and abs(float(row['fid'])-report['statistics']['scores'][arm]['fid']) < 1e-7
                     and (float(row['seconds']),float(row['min_seconds']),float(row['max_seconds'])) ==
                         (clock['median_seconds'][arm],min(samples),max(samples)), 'Different final physical-head data source')


def collect(plot,metrics,rows,paired,pending,rejected):
    root = plot.RESULTS/'sana'/source.OUT.name
    parent = root.parent/source.PARENT.name
    if not (root/'protocol.json').is_file():
        return None
    if not verified(plot,root):
        pending.append(dict(model='sana',study=root.name,missing=[plot.rel(root/'verified.sha256')]))
        return None
    plan, choice, end = [plot.read(root/p) for p in ('protocol.json','decision.json','completion.json')]
    gatefile = root/'gate.json'
    original = plot.read(gatefile)
    plot.require(plot.digest(gatefile) == plan['gate'] == source.GATE and plot.digest(root/'protocol.json') == PROTOCOL_SHA
                 and all(plot.digest(plot.ROOT/p) == h for p,h in original['sources'].items()), 'Different frozen final allocation')
    sel, hold = [plot.read(parent/p) for p in ('selection.json','confirmation.json')]
    plot.require(choice == dict(**source.disposition(sel,hold),protocol=PROTOCOL_SHA,
                        candidate=plot.digest(parent/'candidate_head.safetensors'),selection=plot.digest(parent/'selection.json'),
                        confirmation=plot.digest(parent/'confirmation.json')) and hold['selection'] == choice['selection']
                 and hold['protocol'] == plan['parent_protocol'] and plan['parent_selection'] == choice['selection'],
                 'Final physical-head allocation differs from independent ordinary deployment')
    pub = plot.read(root/'publication.json')
    plot.require(pub == dict(completion=plot.digest(root/'completion.json'),report=plot.digest(root/'report.md'),
                         sources=plot.digest(root/'deployment_sources.csv') if choice['promote'] else None),
                 'Physical-head publication digest differs')
    decision = plot.digest(root/'decision.json')
    if not choice['promote']:
        plot.require(end == dict(status='closed',reason=choice['reason'],new_images=0,reused_images=0,warmups=0,timed=0,decision=decision)
                     and not any((root/p).exists() for p in ('ordinary','quality.json','timing_session.json','latency.json','deployment_sources.csv')),
                     'Closed physical-head gate has final measurements')
        info = dict(end,panel=PANEL,model='sana',study=root.name,selected='candidate',decision=plot.rel(root/'decision.json'),
                    decision_sha256=decision)
        rejected.append(dict(info,status='not_advanced',source=info['decision'],sha256=decision))
        return info
    donor_root = root.parent/source.DONOR.name
    plot.require(verified(plot,donor_root),'Missing verified common release baseline')
    cohort,labels = common_cohort(plot,plan,source.donor_study.archived.public.COMMON)
    donor,receipts = stock_source(plot,donor_root,cohort,plan)
    q, raw, session = [plot.read(root/p) for p in ('quality.json','latency.json','timing_session.json')]
    ex = plot.read(root/'execution.json')
    quality_sha = plot.digest(root/'quality.json')
    expected = source.trace(plan)
    obs = q['observations']
    ratio = raw['median_seconds']['candidate']/raw['median_seconds']['stock']
    plot.require(end == dict(status='measured',new_images=5000,reused_images=5000,warmups=6,timed=20,decision=decision,
                         quality=quality_sha,clock=plot.digest(root/'latency.json'),timing_session=plot.digest(root/'timing_session.json'),ratio=ratio)
                 and ex == dict(protocol=PROTOCOL_SHA,decision=decision,donor=donor['stock_completion_sha256'],stock_run=donor['run'],
                                embeddings=donor['embeddings_sha256'],expected=expected)
                 and q['run'] == plot.digest(root/'execution.json') and q['run'] != donor['run'] and q['donor'] == donor
                 and q['n'] == q['ordinary']['n'] == obs['n'] == 5000 and q['decision'] == decision
                 and obs['traces'] == {'candidate':expected} and obs['processes']
                 and session == dict(quality=quality_sha,decision=decision,arms=list(source.ARMS),order=plan['timing_order'],process=session['process'])
                 and len(session['process']) == 3 and session['process'] not in obs['processes'],
                 'Final physical-head quality or paired timing differs')
    validate_timing(raw,list(source.ARMS),cohort,plot.digest(root/'timing_session.json'),timing_order(cohort,source.ARMS))
    check_table(plot,root,donor_root,plan,q,raw)
    physical = source.study.objhash(dict(release=plan['physical']['released'],schedule=expected))
    settings = {a:dict(physical=plan['physical']['released'] if a == 'stock' else physical,
                       schedule_physical=plan['physical']['released'] if a == 'stock' else physical,
                       terminal_head=plan['stock'] if a == 'stock' else plan['head'],deployment_sources=plot.rel(root/'deployment_sources.csv'),
                       deployment_sources_sha256=pub['sources']) for a in source.ARMS}
    info, points, contrast = comparison(plot,metrics,root,donor_root,PANEL,'candidate',plan,cohort,labels,donor,receipts,
                dict(q,timing_ratio=ratio),raw,settings,LABELS,read_bank,score_file='quality.json')
    rows.extend(points)
    paired.append(contrast)
    return info


def published_rows(plot,metrics,rows,paired):
    from plot_sana_head_common import linked_arms
    expected, intervals = [],[]
    info = collect(plot,metrics,expected,intervals,[],[])
    actual = linked_arms(rows,PANEL)
    plot.require(set(actual) == {r['method'] for r in expected} and all(
                 all(actual[r['method']].get(k) == v for k,v in r.items()) for r in expected)
                 and [v for v in paired if (v['model'],v['protocol']) == ('sana',PANEL)] == intervals,
                 'Different physical-head points or confidence interval on the common figure')
    return info if info and info['status'] == 'closed' else None
