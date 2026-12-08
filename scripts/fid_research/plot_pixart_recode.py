"""Read the stored-scale encoder's two sealed searches and its independent PixArt FID400."""

import numpy as np

from compare_flux_supervisors import read_feature
import pixart_recode_fid as study

PANEL = 'pixart_stored_scale400'
TITLE = 'PixArt-Σ · stored-scale NVFP4 activation encoding · independent FID400'
LABEL = {'wheel':'Released encoder', 'recode_q':'Stored scale, 28 Q', 'recode_all':'Stored scale, 224 sites',
         'plain_q':'Plain compiled, 28 Q', 'plain_all':'Plain compiled, 224 sites'}


def session_banks(plot, root, stage, rows, arms, spec, selection, impl):
    marker = root/stage/'completion.json'
    data = plot.read(marker)
    token = data['attempt']
    plot.require(len(token)==32 and set(token)<=set('0123456789abcdef'), 'Invalid encoder attempt ID')
    folder = root/'attempts'/token/stage
    ex = plot.read(folder/'execution.json')
    plot.require(data['status']=='measured' and data['n']==len(rows) and ex['stage']==stage and ex['arms']==arms
                 and ex['attempt']==token and ex['process']==data['process']
                 and ex['protocol_sha256']==plot.digest(root/'protocol.json')
                 and ex['implementation_sha256']==data['implementation_sha256']==impl
                 and ex['selected_sha256']==selection and ex['manifest_sha256']==spec['manifest_sha256']
                 and data['run']==plot.digest(folder/'execution.json')
                 and data['execution_file']==plot.rel(folder/'execution.json')
                 and data['new_generated_images']==len(arms)*len(rows)
                 and set(data['scores'])==set(arms) and set(data['feature_sha256'])=={'reference',*arms},
                 'Mismatched stored-scale encoder run')
    banks = {}
    ids = [r['id'] for r in rows]
    for arm,h in data['feature_sha256'].items():
        path = folder/'features'/(arm+'.npz')
        x,meta = read_feature(path,rows,h,dict(spec['scorer'],run=data['run'],source=arm,
                                              ordered_receipts_sha256=data['ordered_receipts_sha256']))
        plot.require(x.shape==(len(ids),2048) and x.dtype==np.float32 and np.isfinite(x).all()
                     and len(meta['image_hashes'])==len(ids), 'Invalid clean feature matrix')
        if arm=='reference':
            plot.require(study.kv.objhash(meta['image_hashes'])==spec['references_sha256'], 'Changed MJHQ references')
        banks[arm] = x
    return data,banks,folder


def collect(plot, metrics, points, intervals, pending):
    root = plot.RESULTS/'pixart/activation_recode_fid_v1'
    marker = root/'verified.json'
    proto = root/'protocol.json'
    if not marker.is_file():
        if proto.is_file():
            pending.append(dict(model='pixart',study=root.name,missing=[plot.rel(marker)]))
        return
    seal,done,spec,selection = [plot.read(root/name) for name in ('verified.json','completion.json','protocol.json','selection.json')]
    confirmation = root/'confirm/completion.json'
    sel = root/'selection.json'
    impl = plot.digest(root/'implementation.json')
    plot.require(seal['completion_sha256']==plot.digest(root/'completion.json') and done['status']=='measured' and done['n']==400
                 and done['confirmation_sha256']==plot.digest(confirmation) and done['selection_sha256']==plot.digest(sel)
                 and done['implementation_sha256']==selection['implementation_sha256']==impl
                 and selection['protocol_sha256']==plot.read(root/'implementation.json')['protocol_sha256']==plot.digest(proto)
                 and (spec['settings']['resolution'],spec['settings']['batch'],spec['settings']['steps'])==(1024,1,20)
                 and spec['hardware']=='NVIDIA GeForce RTX 5090' and spec['choices']==list(study.ORDER)
                 and spec['primary']==['selected_minus_wheel','selected_minus_local'],
                 'Changed encoder selection, implementation, or completion')
    paths = [plot.RESULTS/'pixart/masked_kv_fid_v1/search200.json',root/'confirm400.json']
    search,confirm = map(plot.read,paths)
    plot.require([len(search),len(confirm)]==[200,400] and [plot.digest(p) for p in paths]==
                 [spec[k]['manifest_sha256'] for k in ('search','confirm')]
                 and set(r['id'] for r in search).isdisjoint(r['id'] for r in confirm),
                 'Changed FID200 or independent FID400 manifest')
    search_rows = []
    search_runs = []
    searches = []
    for i,stage in enumerate(('search-a','search-b')):
        data,banks,folder = session_banks(plot,root,stage,search,list(study.ORDER),dict(spec['search'],scorer=spec['scorer']),None,impl)
        h = data['feature_sha256']
        plot.require(selection['search_sha256'][i]==plot.digest(root/stage/'completion.json') and selection['feature_sha256'][i]==h,
                     'Changed FID200 score or feature archive')
        ref = h['reference'],banks['reference']
        fids = {a:data['scores'][a]['fid'] for a in study.ORDER}
        plot.require(all(abs(v-metrics.fid((h[a],banks[a]),ref))<1e-7 for a,v in fids.items()),
                     'FID200 differs from its feature bank')
        searches.append(fids)
        search_runs.append(data)
        search_rows.append(dict(stage=stage,process=data['process'],scores=fids,source=plot.rel(root/stage/'completion.json'),
                                sha256=plot.digest(root/stage/'completion.json'),features=plot.rel(folder/'features'),feature_sha256=h))
    choice = study.select(*searches)
    plot.require(all(choice[k]==selection[k] for k in ('fids','mean_fids')), 'Changed two-run FID200 selection')
    winner = choice['winner']
    arms = study.confirm_arms(winner)
    plot.require(selection['winner']==done['selected']==winner and done['arms']==arms
                 and all(search_runs[0][k]!=search_runs[1][k] for k in ('process','attempt','order_sha256')),
                 'Changed mean-FID winner or search processes')
    data,banks,folder = session_banks(plot,root,'confirm',confirm,arms,dict(spec['confirm'],scorer=spec['scorer']),plot.digest(sel),impl)
    timing = folder/'latency.json'
    clock = plot.read(timing)
    labels = study.kv.groups(confirm)
    plot.require(data['arms']==arms and data['roles']==dict(wheel=study.WHEEL,selected=winner,local=study.ALL)
                 and seal['ordered_row_receipts_sha256']==data['ordered_receipts_sha256'] and seal['source_run']==data['run']
                 and seal['feature_sha256']==data['feature_sha256'] and data['latency_sha256']==plot.digest(timing)
                 and data['selection_sha256']==plot.digest(sel) and data['median_seconds']==clock['median_seconds']
                 and study.kv.objhash(labels.tolist())==spec['confirm']['groups_sha256'],'Mutated encoder holdout or clock')
    study.kv.validate_timing(clock,arms,confirm,data['run'],study.kv.timing_order(confirm,arms))
    # Recompute all paired deletion estimates once per immutable, byte-checked feature/clock set.
    key='/'.join(('pixart-stored-scale',plot.digest(marker),plot.digest(timing)))
    if key not in metrics.values:
        metrics.values[key] = study.estimates(banks,labels,winner)
    stats = metrics.values[key]
    for name,observed in stats.items():
        study.donor.compare(observed,data[name])
    source = plot.rel(confirmation)
    for arm in arms:
        absolute = stats['absolute'][arm]
        fid = absolute['estimate']
        plot.require(abs(fid-data['scores'][arm]['fid'])<1e-7,'Absolute FID400 differs from confirmation')
        path = folder/'features'/(arm+'.npz')
        roles = [k for k,v in data['roles'].items() if v==arm]
        item = plot.Arm(path,data['feature_sha256'][arm],fid,dict(samples=clock['samples'][arm],
                        median_seconds=clock['median_seconds'][arm]),dict(encoding=arm,search_fids=selection['fids'].get(arm),
                        search_mean_fid=selection['mean_fids'].get(arm),reference_path=plot.rel(folder/'features/reference.npz'),
                        reference_sha256=data['feature_sha256']['reference']),
                        roles,arm,LABEL[arm],'gain' if arm==winner else {'wheel':'official','recode_all':'local','plain_all':'svd','plain_q':'stable'}[arm])
        row = plot.development_row('pixart',PANEL,item,400,[r['id'] for r in confirm],spec['confirm']['manifest_sha256'],20,
                                   confirmation,timing,sel)
        lo,hi = absolute['approximate_t95']
        points.append(dict(row,feature_path=plot.rel(path),feature_sha256=item.feature_hash,fid_t95_lo=lo,fid_t95_hi=hi))
    for name,term in stats['contrasts'].items():
        intervals.append(dict(model='pixart',protocol=PANEL,contrast=name,candidate=term['candidate'],baseline=term['control'],
                              difference=term['estimate'],approximate_t95=term['approximate_t95'],primary=name in spec['primary'],
                              groups=10,group_hash=spec['confirm']['groups_sha256'],source=source,source_sha256=done['confirmation_sha256']))
    return dict(protocol=PANEL,status='measured',winner=winner,search=search_rows,mean_fids=selection['mean_fids'],
                absolute=stats['absolute'],contrasts=stats['contrasts'],primary=spec['primary'],timing=plot.rel(timing),
                timing_sha256=data['latency_sha256'],report=source,report_sha256=done['confirmation_sha256'],
                selection=plot.rel(sel),selection_sha256=plot.digest(sel),verified=plot.rel(marker),verified_sha256=plot.digest(marker))


def markdown(report):
    if not report:
        return []
    means=', '.join(f"{LABEL[a]} {x:.4f}" for a,x in report['mean_fids'].items())
    lines=[f"The mean of two independent process runs on the same 200 PixArt prompts selected **{LABEL[report['winner']]}**. "
           f"Mean search FIDs were {means}. The fresh FID400 panel includes each measured encoder route and its matched compiled controls.",'']
    for k,label in [('selected_minus_wheel','Selected encoder − release'),('selected_minus_local','Selected encoder − all-site recoding')]:
        d=report['contrasts'][k]
        lo,hi=d['approximate_t95']
        lines.append(f"{label} gave ΔFID400 {d['estimate']:+.4f}, paired 95% interval [{lo:+.4f}, {hi:+.4f}].")
    lines.extend(['',f"[Two-run selection](../../{report['selection'].removeprefix('results/')}) · "
                     f"[All paired contrasts](../../{report['report'].removeprefix('results/')}) · "
                     f"[Ten interleaved timings per arm](../../{report['timing'].removeprefix('results/')})",''])
    return lines
