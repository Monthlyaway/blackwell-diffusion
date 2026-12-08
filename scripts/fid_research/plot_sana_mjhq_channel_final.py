"""Read the verified SANA channel final, keeping the original and paired release clocks separate."""
import csv

from pixart_scope_baselines400 import timing_order, validate_timing
from plot_sana_head_common import CHANNEL as PANEL, linked_arms
from plot_sana_head_final import common_cohort, read_bank, stock_source
from plot_sana_public import verified
from plot_sana_retimed_final import comparison
import sana_mjhq_channel_final5000 as source
from sana_mjhq_observed_steps import physical_trace

TITLE = 'SANA · image-FID120-selected terminal channels on the common final 5,000'
PROTOCOL_SHA = 'c002bfe06b6dcafadc33b51f0ba03abfe3f684d248803401472c020a5a1d44e2'
require, objhash = source.require, source.study.objhash


def allocation(plot,root,parent):
    plan=plot.read(root/'protocol.json')
    spec=plot.read(parent/'holdout_protocol.json')
    require(plot.digest(root/'protocol.json')==PROTOCOL_SHA and plan['gate']==plot.digest(root/'gate.json')==source.GATE
            and plan['holdout_protocol']==plot.digest(parent/'holdout_protocol.json') and
            plan['holdout_implementation']==plot.digest(parent/'holdout_implementation.json')==source.IMPL
            and plan['physical']['released']==spec['stock_transformer'] and spec['latency_bound']==1.05
            and spec['scorer']==plan['scorer'], 'Different terminal channel policy or final cohort')
    completion=parent/'holdout_completion.json'
    require((parent/'holdout.verified.sha256').read_text().split()==[plot.digest(completion),plot.rel(completion)],
            'Unverified terminal channel holdout')
    result,done=(plot.read(parent/p) for p in ('holdout_result.json','holdout_completion.json'))
    choice=source.holdout.chosen(spec,verify=False)
    selection=plot.digest(parent/'selection.json')
    origin=dict(protocol_sha256=plan['holdout_protocol'],implementation_sha256=source.IMPL,
                optimizer_sha256=spec['optimizer_sha256'],selection_sha256=selection)
    require(all(result[k]==done[k]==v for k,v in origin.items()) and done['result_sha256']==plot.digest(parent/'holdout_result.json')
            and done['report_sha256']==plot.digest(parent/'holdout_report.md')
            and all(result[k]==done[k] for k in ('status','promoted','new_quality_images')), 'Changed verified holdout receipts')
    route=source.eligibility(choice,result)
    if result['status']=='measured':
        require(result['latency_sha256']==plot.digest(parent/'confirm/latency.json') and
                result['median_seconds']==plot.read(parent/'confirm/latency.json')['median_seconds'], 'Changed holdout clock')
    route.update(selected=choice['selected'],gains=choice['gains'],fit_fid=result['fit_fid'],holdout_result=done['result_sha256'],
                 holdout_completion=plot.digest(completion),protocol=PROTOCOL_SHA)
    require(route==plot.read(root/'decision.json'),'Final chart allocation differs from verified holdout')
    return plan,spec,route,result


def csv_proofs(plot,root,donor_root,plan,quality,clock):
    """Bind all three exported rows to their actual files, ordered counts and measured samples."""
    with (root/'deployment_sources.csv').open(newline='') as stream:
        exported=list(csv.DictReader(stream))
    with (donor_root/'deployment_sources.csv').open(newline='') as stream:
        original=list(csv.DictReader(stream))
    require(len(original)==1 and len(exported)==3 and original[0]==exported[0] and exported[0]['method']=='stock'
            and exported[0]['protocol']=='sana_public5000','Wrong three-source deployment export')
    donor=quality['donor']
    for row,arm,origin,timer,score_path,feat,score,raw in [
            (exported[0],'stock',donor_root,donor_root,donor_root/'confirmation.json',donor['feature_sha256'],
             donor['score']['fid'],plot.read(donor_root/'latency.json')),
            (exported[1],'stock',donor_root,root,root/'quality.json',donor['feature_sha256'],
             quality['statistics']['scores']['stock']['fid'],clock),
            (exported[2],'selected',root,root,root/'quality.json',quality['ordinary']['feature_sha256'],
             quality['statistics']['scores']['selected']['fid'],clock)]:
        samples=[s['seconds'] for s in raw['samples'][arm]]
        require(row['model']=='sana' and row['method']==arm and row['protocol']==('sana_public5000' if timer==donor_root else PANEL)
                and (int(row['count']),int(row['steps']),int(row['resolution']),int(row['calls']))==(5000,20,1024,10)
                and row['manifest']==plan['panel']['manifest'] and row['manifest_sha256']==plan['panel']['manifest_sha256']
                and row['generated']==plot.rel(origin/'ordinary/features'/(arm+'.npz')) and row['generated_sha256']==feat[arm]
                and row['reference']==plot.rel(origin/'ordinary/features/reference.npz') and row['reference_sha256']==feat['reference']
                and row['score_source']==plot.rel(score_path) and row['score_sha256']==plot.digest(score_path)
                and row['fid_key']=='statistics/scores/'+arm+'/fid' and abs(float(row['fid'])-score)<1e-7
                and row['timing_source']==plot.rel(timer/'latency.json') and row['timing_sha256']==plot.digest(timer/'latency.json')
                and row['samples_key']=='samples/'+arm and float(row['seconds'])==raw['median_seconds'][arm]
                and float(row['min_seconds'])==min(samples) and float(row['max_seconds'])==max(samples),
                'Channel publication source differs from actual features, score, timing or cohort')


def measured(plot,metrics,root,donor_root,plan,spec,choice,hold):
    cohort,labels=common_cohort(plot,plan,source.reference.archived.public.COMMON)
    donor,receipts=stock_source(plot,donor_root,cohort,plan)
    quality,conf,clock,end=(plot.read(root/p) for p in ('quality.json','confirmation.json','latency.json','completion.json'))
    decision,quality_sha,clock_sha,run=(plot.digest(root/p) for p in ('decision.json','quality.json','latency.json','execution.json'))
    require(end==dict(status='measured',n=5000,new_final_images=5000,reused_stock_images=5000,warmups=6,new_timed_calls=20,
                 decision=decision,confirmation_sha256=plot.digest(root/'confirmation.json'),quality_sha256=quality_sha,latency_sha256=clock_sha)
            and conf==dict(quality=quality_sha,clock=clock_sha,decision=decision,n=5000,median_seconds=clock['median_seconds'],
                           timing_ratio=clock['median_seconds']['selected']/clock['median_seconds']['stock'])
            and quality['donor']==donor and quality['n']==5000 and quality['decision']==decision and quality['run']==run
            and quality['gains']==choice['gains'] and clock_sha!=donor['latency_sha256'], 'Different final channel measurements')
    roles=source.native_roles(choice)
    traces={k:physical_trace(spec,v) for k,v in roles.items()}
    require(all(objhash(traces[k])==objhash(hold['observed_calls']['traces']['native_'+k]) for k in roles),
            'Final native schedule differs from verified physical holdout traces')
    calls,ordinary=quality['observations'],quality['ordinary']
    require(plot.read(root/'execution.json')==dict(protocol=PROTOCOL_SHA,decision=decision,embeddings=donor['embeddings_sha256'],
            stock_completion=donor['stock_completion_sha256'],selected=choice['selected'],gains=choice['gains'],
            trace=objhash({'selected':traces['selected']})) and run!=donor['run']
            and calls['traces']=={'selected':traces['selected']} and calls['processes'] and
            set(map(tuple,calls['processes'])).isdisjoint(map(tuple,hold['observed_calls']['processes']))
            and calls['n']==ordinary['n']==5000 and ordinary['run']==run and set(ordinary['feature_sha256'])=={'reference','selected'}
            and set(ordinary['scores'])=={'selected'} and ordinary['order_sha256']==objhash(source.head.orders(cohort,['selected'],'masked-kv/ordinary')),
            'Different measured gains, native solver trace or generated bank')
    order=timing_order(cohort,list(roles))
    session=plot.read(root/'timing_session.json')
    require(plan['timing_order']==objhash(order) and plot.read(root/'timing_execution.json')==
            dict(quality=quality_sha,decision=decision,protocol=PROTOCOL_SHA,arms=list(roles),order=objhash(order)) and
            session['execution']==plot.digest(root/'timing_execution.json') and len(session['process'])==3 and
            session['process'] not in calls['processes']+hold['observed_calls']['processes'], 'Different paired timing session')
    validate_timing(clock,list(roles),cohort,plot.digest(root/'timing_session.json'),order)
    csv_proofs(plot,root,donor_root,plan,quality,clock)
    settings={a:dict(gains=list(v[1]),fit_winner=choice['selected'],schedule_physical=objhash(traces[a]),
                     physical=plan['physical']['released'] if a=='stock' else objhash(traces[a]),
                     deployment_sources=plot.rel(root/'deployment_sources.csv'),
                     deployment_sources_sha256=plot.digest(root/'deployment_sources.csv'),
                     timing_session=plot.rel(root/'timing_session.json')) for a,v in roles.items()}
    names={'stock':'Stock terminal step','selected':'FID120 channel update'}
    report=dict(quality,timing_ratio=conf['timing_ratio'])
    evidence,points,pair=comparison(plot,metrics,root,donor_root,PANEL,'selected',plan,cohort,labels,donor,receipts,
                                    report,clock,settings,names,read_bank,score_file='quality.json')
    return dict(evidence,fit_winner=choice['selected'],gains=choice['gains'],
                publication_sha256=plot.digest(root/'publication.json')),points,pair


def collect(plot,metrics,rows,paired,pending,rejected):
    root=plot.RESULTS/'sana'/source.OUT.name
    if not (root/'protocol.json').is_file():
        return None
    parent=root.parent/source.TRAIN.name
    missing=[p for p in [root/'verified.sha256',parent/'holdout.verified.sha256'] if not p.is_file()]
    if missing:
        pending.append(dict(model='sana',study=root.name,missing=[plot.rel(p) for p in missing]))
        return None
    verified(plot,root)
    plan,spec,choice,hold=allocation(plot,root,parent)
    publication=plot.read(root/'publication.json')
    source_sha=plot.digest(root/'deployment_sources.csv') if choice['promote'] else None
    require(publication==dict(completion=plot.digest(root/'completion.json'),report=plot.digest(root/'README.md'),
                 deployment_sources=source_sha), 'Changed final publication stamp')
    if not choice['promote']:
        end=plot.read(root/'completion.json')
        require(end==dict(status='closed',n=0,new_final_images=0,reused_stock_images=0,warmups=0,new_timed_calls=0,
                    reason=choice['reason'],decision=plot.digest(root/'decision.json')) and
                not any((root/k).exists() for k in ('quality.json','latency.json','deployment_sources.csv','ordinary')),
                'Closed channel gate has final measurements')
        result=dict(end,panel=PANEL,model='sana',study=root.name,selected=choice['selected'],
                    decision=plot.rel(root/'decision.json'),decision_sha256=end['decision'])
        rejected.append(dict(result,status='not_advanced',source=result['decision'],sha256=result['decision_sha256']))
        return result
    donor=root.parent/source.DONOR.name
    if not verified(plot,donor):
        pending.append(dict(model='sana',study=root.name,missing=[plot.rel(donor/'verified.sha256')]))
        return None
    result,points,pair=measured(plot,metrics,root,donor,plan,spec,choice,hold)
    rows.extend(points)
    paired.append(pair)
    return result


def published_rows(plot,metrics,rows,paired):
    expected,pairs=[],[]
    evidence=collect(plot,metrics,expected,pairs,[],[])
    actual=linked_arms(rows,PANEL)
    require(set(actual)=={r['method'] for r in expected} and all(
        all(actual[r['method']].get(k)==v for k,v in r.items()) for r in expected), 'Different channel rows on the common chart')
    require([r for r in paired if (r['model'],r['protocol'])==('sana',PANEL)]==pairs, 'Different channel contrast on the common chart')
    return evidence if evidence and evidence['status']=='closed' else None
