"""Read promoted PixArt K/V final deployments with the shared FID5000 reference and paired deletions."""
import numpy as np

import pixart_kv_final5000 as final
from pixart_kv_fid_search import BASE,MIXED
from plot_pixart_masked_kv import PANEL as PARENT

PANEL='pixart_masked_kv5000'
TITLE='PixArt-Σ · mask-aware text K/V · final MJHQ5000'


def collect(plot,metrics,points,intervals,pending,rejected):
    root=final.OUT
    protocol,selection,report,timed,endfile=[root/(k+'.json') for k in ('protocol','selection','confirmation','latency','completion')]
    if not endfile.exists():
        wait=dict(model='pixart',study=root.name,missing=[plot.rel(endfile)])
        if protocol.exists():
            wait['protocol_sha256']=plot.digest(protocol)
        pending.append(wait)
        return
    spec,decision,end=[plot.read(p) for p in (protocol,selection,endfile)]
    ck,sha=plot.require,plot.digest
    parent=final.study.OUT
    previous={r['method']:r for r in points if r['model']=='pixart' and r['protocol']==PARENT}
    sel=plot.read(parent/'selection.json')
    roles={BASE:BASE,'fid':sel['winner'],MIXED:MIXED}
    arms=list(dict.fromkeys(roles.values()))
    parent_report=plot.read(parent/'confirmation.json')
    ck(set(previous)==set(arms) and parent_report['roles']==roles,'Missing verified native FID800 controls')
    q={r:parent_report['scores'][a]['fid'] for r,a in roles.items()}
    s={r:previous[a]['seconds'] for r,a in roles.items()}
    ck(all(abs(previous[a]['fid']-q[r])<1e-7 for r,a in roles.items()),'Final gate disagrees with verified FID800')
    advance=final.gate(sel['physical_sha256'][sel['winner']]!=sel['physical_sha256'][BASE],q['fid'],q[BASE],s['fid'],s[BASE])
    ck(spec['n']==5000 and end['protocol_sha256']==decision['protocol_sha256']==sha(protocol)
       and end['selection_sha256']==sha(selection) and spec['parent_protocol_sha256']==sha(parent/'protocol.json')
       and spec['parent_implementation_sha256']==sha(parent/'implementation.json')
       and set(previous)==set(arms) and decision['roles']==roles and decision['winner']==sel['selected'] and decision['gains']==sel['gains']
       and decision['advance']==advance and all(abs(decision['fid800'][r]-v)<1e-7 for r,v in q.items())
       and decision['seconds800']==s and abs(decision['delta']-(q['fid']-q[BASE]))<1e-7
       and decision['latency_ratio']==s['fid']/s[BASE] and decision['weights_sha256']=={a:sel['physical_sha256'][a] for a in arms if a!=MIXED}
       and decision['fit_checkpoint_sha256']==sha(final.fit.OUT/'weights.safetensors')
       and set(decision['parent_files_sha256'])=={'selection','confirmation','latency','completion'}
       and all(sha(parent/(k+'.json'))==v for k,v in decision['parent_files_sha256'].items()),
       'Changed FID200 choice or FID800 final-promotion evidence')
    if not advance:
        ck(end['status']=='not_advanced' and end['n']==0,'Generated final K/V data despite failed promotion')
        rejected.append(dict(model='pixart',study=root.name,status='not_advanced',source=plot.rel(endfile),sha256=sha(endfile),
                             delta=decision['delta'],latency_ratio=decision['latency_ratio']))
        return
    rows=final.final_rows()
    labels=final.study.groups(rows)
    rec=plot.read(root/'execution.json')
    run=sha(root/'execution.json')
    score,clock=plot.read(report),plot.read(timed)
    ck(end['status']=='measured' and end['n']==score['n']==len(rows)==5000 and end['run']==score['run']==run
       and end['confirmation_sha256']==sha(report) and end['latency_sha256']==score['latency_sha256']==sha(timed)
       and rec['protocol_sha256']==sha(protocol) and rec['selection_sha256']==score['selection_sha256']==sha(selection)
       and rec['roles']==score['roles']==roles and rec['arms']==arms and '5090' in rec['gpu']
       and rec['weights_sha256']==decision['weights_sha256'] and spec['final_manifest_sha256']==sha(final.MANIFEST)
       and spec['ordered_ids_sha256']==final.study.objhash([r['id'] for r in rows]) and spec['labels_sha256']==final.study.objhash(labels.tolist())
       and score['median_seconds']==clock['median_seconds'],'Unmatched final K/V evaluation, manifest or latency')
    final.study.validate_timing(clock,arms,rows,run,final.study.timing_order(rows,arms))
    banks,proof=final.banks_for(rows,arms,run,spec['scorer'])
    ck(all(score[k]==v for k,v in proof.items()),'Changed final K/V rows or feature banks')
    key='/'.join(('kv-final5000',sha(protocol),proof['ordered_receipts_sha256'],*[proof['feature_sha256'][a] for a in ['reference',*arms]]))
    if key not in metrics.values:
        ref=banks.pop('reference')
        metrics.values[key]=final.estimates(banks,ref,labels,roles)
    expected=metrics.values[key]
    ck(set(score['scores'])==set(arms) and len(score['deleted_scores'])==10 and set(score['contrasts'])==set(expected['contrasts']),
       'Incomplete final K/V scores or sensitivities')
    for m,observed in [(expected['scores'],score['scores']),*zip(expected['deleted_scores'],score['deleted_scores'])]:
        ck(set(m)==set(observed) and all(set(row)==set(observed[a]) and all(abs(observed[a][k]-v)<1e-7 for k,v in row.items())
                                        for a,row in m.items()),'Final K/V FID differs from measured features')
    for a in arms:
        before=previous[a]
        native=224 if a==MIXED else 280
        arm=plot.Arm(root/'ordinary/features'/(a+'.npz'),proof['feature_sha256'][a],expected['scores'][a]['fid'],
            dict(samples=clock['samples'][a],median_seconds=clock['median_seconds'][a]),
            dict(trajectory='ordinary',gains=list(final.study.POINTS[a]) if a!=MIXED else None,packed_sha256=decision['weights_sha256'].get(a),
                 native_projections=native,total_projections=280),[r for r,name in roles.items() if a==name],a,before['label'],before['style'])
        row=plot.development_row('pixart',PANEL,arm,len(rows),[r['id'] for r in rows],spec['final_manifest_sha256'],20,report,timed,selection)
        points.append(dict(row,native_projection_count=native,total_projection_count=280))
    for key,v in expected['contrasts'].items():
        observed=score['contrasts'][key]
        ck(all(observed[k]==v[k] for k in ('candidate','control')) and all(np.allclose(v[k],observed[k],rtol=0,atol=1e-7)
           for k in ('delta','delete_group_deltas','se','approximate_t95')),'Changed final K/V paired interval')
        intervals.append(dict(model='pixart',protocol=PANEL,candidate=v['candidate'],baseline=v['control'],contrast=key,
            primary=key=='fid_minus_'+BASE,difference=v['delta'],approximate_t95=v['approximate_t95'],groups=10,
            group_hash=spec['labels_sha256'],source=plot.rel(report),source_sha256=sha(report),
            candidate_feature_sha256=proof['feature_sha256'][v['candidate']],control_feature_sha256=proof['feature_sha256'][v['control']],
            timing_sha256=sha(timed),
            speedup_vs_control=clock['median_seconds'][v['control']]/clock['median_seconds'][v['candidate']]))
