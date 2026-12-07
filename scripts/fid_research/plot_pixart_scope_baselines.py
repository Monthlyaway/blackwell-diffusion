"""Audit the matched BF16 and custom text-K/V-BF16 deployment baseline comparison."""
import numpy as np

import pixart_scope_baselines400 as scope


def collect(plot,metrics,rows,intervals,pending):
    root,parent = scope.OUT,scope.PARENT
    marker = root/'completion.json'
    if not marker.exists():
        pending.append(dict(model='pixart',study=root.name,missing=[plot.rel(marker)]))
        return
    plan = plot.read(root/'protocol.json')['design']
    cohort = plot.read(parent/'manifest.json')
    selection = parent/'selection.json'
    sp,tp = root/'comparison.json',root/'latency.json'
    score,timing,end = plot.read(sp),plot.read(tp),plot.read(marker)
    ep = root/'execution.json'
    run = plot.digest(ep)
    exe = plot.read(ep)
    plot.require(end['status']=='measured' and end['n']==len(cohort)==score['n']==plan['n']==400 and
                 end['new_images']==800 and end['run']==score['run']==run and
                 end['implementation_sha256']==exe['implementation_sha256']==plot.digest(root/'implementation.json') and
                 end['latency_sha256']==score['latency_sha256']==plot.digest(tp) and end['comparison_sha256']==plot.digest(sp) and
                 score['protocol_sha256']==plot.digest(root/'protocol.json') and plan['parent_selection_sha256']==plot.digest(selection) and
                 score['parent_completion_sha256']==plot.digest(parent/'completion.json') and
                 plan['manifest_sha256']==plot.digest(parent/'manifest.json') and
                 plan['parent_run']==exe['parent_run']==plot.digest(parent/'execution.json') and
                 exe['roles']==score['roles']==plan['role_to_arm'] and exe['weights']==plan['weights'] and '5090' in exe['gpu'] and
                 set(plan['physical_arms'])==set(score['fid'])==set(timing['median_seconds']) and
                 end['unique_timed_arms']==len(plan['physical_arms']) and score['median_seconds']==timing['median_seconds'] and
                 score['group_sha256']==plan['delete_labels_sha256'] and score['scopes']==exe['scopes'] and
                 all((exe['scopes'][arm]['native'],exe['scopes'][arm]['bf16'])==counts for arm,counts in
                     [('bf16',(0,280)),('svd32_kv_bf16',(224,56)),('svd32',(280,0))]), 'Changed PixArt matched scope endpoint')
    arms = plan['physical_arms']
    schedule = scope.timing_order(cohort,arms)
    plot.require(scope.objhash(schedule)==plan['timing_order_sha256'],'Changed timing order')
    scope.validate_timing(timing,arms,cohort,run,schedule)
    banks,sources = scope.parent_banks(plan,cohort)
    plot.require(all(score['sources'][k]==v for k,v in sources.items()),'Changed parent ordinary quality sources')
    order = scope.orders(cohort,list(scope.NEW),'scope_baselines/generate')
    receipts = scope.objhash([plot.digest(root/'rows'/(r['filename']+'.json')) for r in cohort])
    plot.require(receipts==score['ordered_receipts_sha256'] and scope.objhash(order)==plan['generation_order_sha256'] and
                 all(scope.row_ready(r,order[r['id']],run) for r in cohort),'Changed supplementary generation receipts')
    for arm in scope.NEW:
        path = root/'features'/(arm+'.npz')
        banks[arm] = scope.verified_bank(path,cohort,[scope.image_path(arm,r) for r in cohort],
                       dict(plan['scorer'],run=run,source=arm,ordered_receipts_sha256=receipts))
        plot.require(score['sources'][arm]==dict(path=plot.rel(path),sha256=plot.digest(path)),'Wrong supplementary feature source')
    labels = scope.groups(cohort)
    plot.require(scope.objhash(labels.tolist())==plan['delete_labels_sha256'],'Changed deletion group')
    # Reuse full/deletion calculations across repeated report refreshes and the three shared parent feature banks.
    expected_fid,expected_pairs = scope.estimates(banks,plan['role_to_arm'],labels,timing['median_seconds'],
        cache=metrics.values,feature_ids={k:v['sha256'] for k,v in score['sources'].items()},group_hash=plan['delete_labels_sha256'])
    plot.require(set(expected_fid)==set(score['fid']) and set(expected_pairs)==set(score['contrasts']),'Incomplete scope comparisons')
    names = {'bf16':('BF16','bf16'),'svd32_kv_bf16':('Custom SVD32, BF16 text K/V','radius'),
             'svd32':('Custom SVD32','svd'),'fid':('FID fit','gain'),'kid':('KID fit','kid')}
    for arm in arms:
        f = expected_fid[arm]
        roles = [r for r,a in plan['role_to_arm'].items() if a==arm]
        ratio = timing['median_seconds']['bf16']/timing['median_seconds'][arm]
        plot.require(abs(f-score['fid'][arm])<1e-7 and score['speedup_vs_bf16'][arm]==ratio,'Changed matched FID or speedup')
        source = score['sources'][arm]
        native = exe['scopes'][arm if arm in scope.NEW else 'svd32']['native']
        params = dict(trajectory='ordinary',reused_quality=arm not in scope.NEW,quality_features=source['path'],
                      quality_sha256=source['sha256'],native_projections=native,total_projections=280,speedup_vs_bf16=ratio,
                      quality_run=plan['parent_run'] if arm not in scope.NEW else run,weight=plan['weights'].get(arm))
        label = ' = '.join(names[r][0] for r in roles)
        item = plot.Arm(plot.ROOT/source['path'],source['sha256'],f,dict(samples=timing['samples'][arm],
                        median_seconds=timing['median_seconds'][arm]),params,roles,arm,label,names[arm][1])
        row = plot.development_row('pixart',scope.PANEL,item,400,[r['id'] for r in cohort],
                                   plan['manifest_sha256'],20,sp,tp,root/'protocol.json')
        rows.append(dict(row,speedup_vs_bf16=ratio,native_projection_count=native,total_projection_count=280))
    for name,expected in expected_pairs.items():
        q = score['contrasts'][name]
        plot.require(q['candidate']==expected['candidate'] and q['control']==expected['control'] and
                     abs(q['delta']-expected['delta'])<1e-7 and np.allclose(q['approximate_t95'],expected['approximate_t95'],rtol=0,atol=1e-7) and
                     np.allclose(q['delete_group_deltas'],expected['delete_group_deltas'],rtol=0,atol=1e-7) and abs(q['se']-expected['se'])<1e-7 and
                     q['speedup_vs_control']==expected['speedup_vs_control'],'Changed matched scope comparison or timing')
        intervals.append(dict(model='pixart',protocol=scope.PANEL,candidate=q['candidate'],baseline=q['control'],contrast=name,
                              difference=expected['delta'],approximate_t95=expected['approximate_t95'],groups=10,
                              group_hash=plan['delete_labels_sha256'],source=plot.rel(sp),source_sha256=end['comparison_sha256'],
                              speedup_vs_control=q['speedup_vs_control']))
