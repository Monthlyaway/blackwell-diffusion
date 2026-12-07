"""Publish ordinary native SANA depth FID400 and common FID5000 with the original timing and feature sources."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import sana_depth_confirm as confirm
import sana_depth_final5000 as final
import sana_depth_search as search
from plot_sana_masked_kv import frozen

HOLDOUT='sana_depth400'
FINAL='sana_depth5000'
TITLES={HOLDOUT:'SANA · four-band K updates selected by measured image FID',
        FINAL:'SANA · four-band FID optimizer on the common final 5,000'}
DISPLAY={'baseline':('SVD32','svd'),'anchor':('Starting weights','other'),'uniform':('Uniform K line','local'),
         'grouped':('Four-band K line','stable'),'selected':('FID160 choice','gain')}


def paths_for_final(root,route,decision,report):
    """Map physical quality observations to the files actually extracted by their generating deployment."""
    arms=decision['physical_arms']
    if (set(route['fresh']) & set(route['reused']) or set(arms)!=set(route['fresh'])|set(route['reused'])
            or len(arms)!=len(set(arms)) or set(report['feature_sha256'])!=set(arms)|{'reference'}):
        raise ValueError('Fresh and reused SANA depth arms disagree with final reports')
    result={}
    for a in arms:
        if a in route['reused']:
            donor=route['donor']
            key=route['reused'][a]
            if (not donor or donor['kind']!='masked_final' or donor['physical'][key]!=decision['physical'][a] or
                    donor['feature_sha256'][key]!=report['feature_sha256'][a]):
                raise ValueError('Wrong donor features or packed checkpoint in SANA depth final')
            result[a]=final.masked.OUT/'ordinary/features'/(donor['source_arms'][key]+'.npz')
        else:
            if report['fresh']['feature_sha256'][a]!=report['feature_sha256'][a]:
                raise ValueError('Wrong fresh features in SANA depth final')
            result[a]=root/'ordinary/features'/(a+'.npz')
    return result


def publish(plot, protocol, root, folder, manifest, selection_file, assignment, report, done, source, points, intervals):
    rows=plot.read(manifest)
    clock=plot.read(folder/'latency.json')
    arms=assignment['physical_arms']
    roles=assignment['roles']
    expected=400 if protocol==HOLDOUT else 5000
    if (len(rows)!=len({r['id'] for r in rows}) or len(rows)!=done['n'] or len(rows)!=report['n'] or len(rows)!=expected
            or report['roles']!=roles or set(arms)!=set(roles.values()) or set(arms)!=set(report['scores'])
            or report['run']!=done['run'] or done['confirmation_sha256']!=plot.digest(root/'confirmation.json')
            or not (report['latency_sha256']==done['latency_sha256']==plot.digest(folder/'latency.json'))
            or not (report['selection_sha256']==done['selection_sha256']==plot.digest(selection_file))
            or report['median_seconds']!=clock['median_seconds']):
        raise ValueError('Mismatched SANA depth selection, ordinary cohort, score or joint timing')
    final.masked.validate_timing(clock,arms,rows,report['run'],final.masked.timing_order(rows,arms))
    group_hash=confirm.objhash(confirm.groups(rows).tolist())
    if protocol==HOLDOUT and (report['assignment_sha256']!=plot.digest(root/'confirmation_assignment.json') or
            report['physical']!=assignment['physical'] or report['groups_sha256']!=group_hash):
        raise ValueError('The SANA depth holdout differs from its stored assignment')
    if protocol==FINAL and (report['final_manifest_sha256']!=plot.digest(manifest) or
            report['source_route_sha256']!=plot.digest(root/'source_route.json')):
        raise ValueError('The SANA depth final source route or ordered cohort changed')
    final_selection=(protocol==FINAL)
    ids=[r['id'] for r in rows]
    physical=set()
    for a in arms:
        aliases=[k for k,v in roles.items() if v==a]
        packed=assignment['physical'][a]
        sha=report['feature_sha256'][a]
        if (packed in physical or any(assignment['physical'][k]!=packed for k in aliases)
                or report['physical'][a]!=packed or plot.digest(source[a])!=sha):
            raise ValueError('SANA depth feature or physical alias differs from the measured checkpoint')
        physical.add(packed)
        label,style=DISPLAY[a]
        if 'selected' in aliases:
            if final_selection:
                logical=assignment['logical_winner']
                label='Four-band K' if logical.startswith('grouped_') else 'Uniform K'
            label+=' (FID160 pick)'
        arm=plot.Arm(source[a],sha,report['scores'][a]['fid'],dict(samples=clock['samples'][a],median_seconds=clock['median_seconds'][a]),
            dict(gains=assignment['points'][a],packed_sha256=packed,rank=32,native_projections=200,
                 trajectory='ordinary',line_selection=assignment.get('logical_winners',{}).get('selected',assignment.get('logical_winner'))),
            aliases,a,label,style)
        row=plot.development_row('sana',protocol,arm,len(rows),ids,plot.digest(manifest),20,root/'confirmation.json',folder/'latency.json',selection_file)
        points.append(dict(row,feature_path=plot.rel(source[a]),feature_sha256=sha,native_projection_count=200,total_projection_count=200))
    for key,c in report['contrasts'].items():
        left,right=key.split('_minus_')
        a,b=roles[left],roles[right]
        if a==b:
            continue
        if protocol==HOLDOUT:
            delta=c['full']['delta']['fid']
            bounds=c['intervals']['fid']['approximate_t95']
        else:
            delta,bounds=c['delta'],c['approximate_t95']
        if abs(delta-(report['scores'][a]['fid']-report['scores'][b]['fid']))>1e-7:
            raise ValueError('SANA depth paired contrast is inconsistent with its score')
        intervals.append(dict(model='sana',protocol=protocol,contrast=key,candidate=a,baseline=b,primary=key=='selected_minus_baseline',
             difference=delta,approximate_t95=bounds,groups=10,group_hash=group_hash,source=plot.rel(root/'confirmation.json'),
             source_sha256=done['confirmation_sha256']))


def collect(plot,metrics,points,intervals,pending,rejected):
    with ExitStack() as stack:
        # Verify completed receipts in place without writing to the scientific output directories.
        for module in (confirm,final,search,search.parent,final.masked,final.ordinary):
            stack.enter_context(patch.object(module,'record',frozen))
        prior_verified=False
        for protocol,root in [(HOLDOUT,confirm.OUT),(FINAL,final.OUT)]:
            end=root/'completion.json'
            if not end.exists():
                pending.append(dict(model='sana',study=root.name,missing=[plot.rel(end)]))
                continue
            done=plot.read(end)
            if protocol==HOLDOUT:
                confirm.execute('verify')
                prior_verified=True
                if done['status']!='measured':
                    raise ValueError('Invalid status for SANA depth 400-image result')
                assignment=plot.read(root/'confirmation_assignment.json')
                folder=root/'confirm400'
                manifest=root/'confirm400.json'
                selection=root/'line_selection.json'
                paths={a:folder/'features'/(a+'.npz') for a in assignment['physical_arms']}
            else:
                if not prior_verified:
                    raise ValueError('Depth FID5000 appeared before its FID400 decision')
                decision=plot.read(root/'selection.json')
                # The holdout was authenticated in full above. The final verifier also checks its linked hashes and gate.
                def verified_holdout(stage):
                    if stage!='verify':
                        raise ValueError('Generation requested while plotting')
                stack.enter_context(patch.object(confirm,'execute',verified_holdout))
                if decision['advance']:
                    report=plot.read(root/'confirmation.json')
                    fit=final.estimates
                    key='/'.join(('sana-depth-final-v1',plot.digest(Path(final.__file__)),plot.digest(root/'selection.json'),
                                 plot.digest(root/'protocol.json'),plot.digest(root/'source_route.json'),
                                 *(report['feature_sha256'][a] for a in ['reference',*decision['physical_arms']])))
                    def cached(banks,reference,labels,roles):
                        if key not in metrics.values:
                            metrics.values[key]=fit(banks,reference,labels,roles)
                        return metrics.values[key]
                    stack.enter_context(patch.object(final,'estimates',cached))
                final.run('verify')
                if not decision['advance']:
                    if done['status']!='not_advanced' or done['n']!=0:
                        raise ValueError('Unexpected score for closed SANA depth final')
                    rejected.append(dict(model='sana',study=root.name,status='not_advanced',source=plot.rel(end),sha256=plot.digest(end)))
                    continue
                if done['status']!='measured':
                    raise ValueError('Missing measured SANA depth FID5000')
                assignment=decision
                folder=root
                manifest=final.masked.MANIFEST
                selection=root/'selection.json'
                paths=paths_for_final(root,plot.read(root/'source_route.json'),decision,report)
            publish(plot,protocol,root,folder,manifest,selection,assignment,plot.read(root/'confirmation.json'),done,paths,points,intervals)
