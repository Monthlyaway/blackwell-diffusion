"""Verify the sealed rank-down backend × weight-selection factorial on the registered MJHQ400."""

import numpy as np

from compare_flux_supervisors import read_feature
import pixart_lattice_direct_fid as study

PANEL='pixart_lattice400'
TITLE='PixArt-Σ · rank-down backend and FID-selected K/V weights · independent FID400'
WEIGHTS={'svd32':'SVD32','keys':'K','values':'V','keys_values':'K+V','half_keys_values':'½ K+V'}


def banks(plot,folder,rows,receipt,spec,panel):
    result={}
    for arm,h in receipt['feature_sha256'].items():
        x,meta=read_feature(folder/'features'/(arm+'.npz'),rows,h,dict(spec['scorer'],run=receipt['run'],source=arm,
                             ordered_receipts_sha256=receipt['ordered_receipts_sha256']))
        plot.require(x.dtype==np.float32 and len(meta['image_hashes'])==len(rows),'Wrong lattice feature bank')
        if arm=='reference':
            plot.require(study.kv.objhash(meta['image_hashes'])==panel['references_sha256'],'Changed scored reference images')
        result[arm]=x
    return result


def collect(plot,metrics,points,intervals,pending):
    root=plot.RESULTS/'pixart/rank32_lattice_direct_fid_v1'
    marker=root/'verified.json'
    if not marker.exists():
        if (root/'protocol.json').is_file():
            pending.append(dict(model='pixart',study=root.name,missing=[plot.rel(marker)]))
        return
    seal=plot.read(marker)
    done,spec,impl,weights,donor,selection,val=[plot.read(root/(f+'.json')) for f in
                         ('completion','protocol','implementation','weights','donor','selection','confirmation')]
    implementation=plot.digest(root/'implementation.json')
    select=root/'selection.json'
    score=root/'confirmation.json'
    smoke=root.parent/'rank32_lattice_smoke_v1/completion.json'
    require=plot.require
    require(seal['status']=='verified' and seal['completion_sha256']==plot.digest(root/'completion.json')
            and done['status']=='measured' and done['n']==val['n']==400 and done['new_search_images']==1000
            and done['final5000_images']==0 and seal['implementation_sha256']==done['implementation_sha256']==implementation
            and impl['protocol_sha256']==plot.digest(root/'protocol.json') and spec['weights_sha256']==plot.digest(root/'weights.json')
            and spec['donor_sha256']==plot.digest(root/'donor.json') and done['confirmation_sha256']==plot.digest(score)
            and done['search_selection_sha256']==val['selection_sha256']==plot.digest(select)
            and done['smoke_sha256']==plot.digest(smoke) and plot.read(smoke)['advance'] is True
            and seal['ordered_receipts_sha256']==val['ordered_receipts_sha256']
            and seal['search_feature_sha256']==selection['feature_sha256'] and seal['confirm_feature_sha256']==val['feature_sha256'],
            'Different sealed PixArt rank-down study')
    parent=plot.ROOT/donor['donor']
    old=donor['original_selection']
    candidates=list(study.kv.POINTS)
    require(donor['files']['selection.json']==selection['donor_selection_sha256']==plot.digest(parent/'selection.json')
            and plot.read(parent/'selection.json')==old and candidates==weights['candidate_order']
            and [v['name'] for v in spec['candidates']]==candidates
            and old['aliases']==selection['aliases']=={a:a for a in candidates}
            and old['physical_sha256']==weights['signatures']['release']==val['original_physical_sha256']==selection['original_basis_sha256']
            and selection['physical_sha256']==weights['signatures']['hybrid']
            and all(len(set(weights['signatures'][b].values()))==5 for b in study.stats.BACKENDS),'Changed five physical candidates')
    panels,rows={},{}
    for stage,path in [('search',plot.ROOT/spec['search']['donor_manifest']),('confirm',root/'confirm400.json')]:
        panels[stage]=spec[stage]
        rows[stage]=plot.read(path)
        require(len(rows[stage])==len(set(r['id'] for r in rows[stage]))==spec[stage]['n']
                and plot.digest(path)==spec[stage]['manifest_sha256'],'Changed population')
    require(len(rows['search'])==200 and len(rows['confirm'])==400 and
            {r['id'] for r in rows['search']}.isdisjoint(r['id'] for r in rows['confirm']),'Different search/holdout rows')
    real_hash=spec['search']['common_reference_feature_sha256']
    require(real_hash==old['feature_sha256']['reference']==selection['selection_reference_feature_sha256']
            and old['n']==selection['n']==200 and old['order_sha256']==selection['order_sha256'],'Different shared FID200 scorer inputs')
    scores={}
    sources={}
    winner={}
    for backend,folder,receipt in [('release',parent/'search',old),('hybrid',root/'search',selection)]:
        require(set(receipt['feature_sha256'])=={'reference',*candidates} and set(receipt['scores'])==set(candidates)
                and plot.digest(folder/'execution.json')==receipt['run'],'Changed search features or execution')
        x=banks(plot,folder,rows['search'],receipt,spec,panels['search'])
        if backend=='release':
            common=(real_hash,x['reference'])
        for a in candidates:
            require(abs(metrics.fid((receipt['feature_sha256'][a],x[a]),common)-receipt['scores'][a]['fid'])<1e-7,
                    'FID200 differs from archived common reference')
        scores[backend]={a:receipt['scores'][a]['fid'] for a in candidates}
        winner[backend]=min(candidates,key=scores[backend].get)
        require(receipt['selected']==receipt['winner']==winner[backend],'Selection differs from minimum FID200')
        sources[backend]=dict(execution=plot.rel(folder/'execution.json'),run=receipt['run'],features=plot.rel(folder/'features'),
                              feature_sha256=receipt['feature_sha256'])
    release,hybrid=(winner[b] for b in study.stats.BACKENDS)
    roles,choices=study.stats.factorial(release,hybrid)
    folder=root/'confirm'
    ex=plot.read(folder/'execution.json')
    require(val['release_winner']==release and val['hybrid_winner']==hybrid and val['winners_identical']==(release==hybrid)
            and val['choices']==ex['choices']==choices and val['roles']==roles and done['unique_confirm_arms']==len(choices)
            and done['new_confirm_images']==400*len(choices) and done['run']==val['run']==plot.digest(folder/'execution.json')
            and ex['implementation_sha256']==implementation and ex['selection_sha256']==val['selection_sha256']
            and ex['weights_sha256']==spec['weights_sha256'] and ex['manifest_sha256']==spec['confirm']['manifest_sha256']
            and ex['gpu']=='NVIDIA GeForce RTX 5090' and set(val['scores'])==set(choices)
            and set(val['feature_sha256'])=={'reference',*choices}, 'Wrong ordinary held-out factorial')
    sec,timing_hash=study.clock({'weights':weights},folder,rows['confirm'],choices,done['run'])
    timing=plot.read(folder/'timing.json')
    path=folder/'clocks'/timing['attempt']/'latency.json'
    clock=plot.read(path)
    require(sec==val['median_seconds'] and timing_hash==done['timing_sha256']==val['timing_sha256'],'Different shared clock')
    x=banks(plot,folder,rows['confirm'],val,spec,panels['confirm'])
    labels=study.kv.groups(rows['confirm'])
    require(study.kv.objhash(labels.tolist())==val['groups_sha256']==spec['confirm']['groups_sha256']
            and val['feature_sha256']['reference']==val['common_reference_feature_sha256'],'Different balanced paired omissions or reference')
    cache='/'.join(('pixart-lattice-factorial',plot.digest(marker),val['groups_sha256']))
    if cache not in metrics.values:
        metrics.values[cache]=study.stats.heldout(x,roles,labels)
    stats=metrics.values[cache]
    for k,v in stats.items():
        study.donor.compare(v,val[k])
    measured=[]
    for label,(backend,candidate) in choices.items():
        estimate=stats['absolute'][label]
        fid=estimate['estimate']
        require(abs(fid-val['scores'][label]['fid'])<1e-7,'Changed FID400')
        aliases=[role for role,method in roles[backend].items() if method==label]
        feature=folder/'features'/(label+'.npz')
        params=dict(backend=backend,candidate=candidate,roles=aliases,physical=weights['signatures'][backend][candidate],
                    search_fid200=scores[backend][candidate],reference_sha256=val['common_reference_feature_sha256'])
        item=plot.Arm(feature,val['feature_sha256'][label],fid,dict(samples=clock['samples'][label],median_seconds=sec[label]),
                      params,aliases,label,backend.capitalize()+' · '+WEIGHTS[candidate],'gain' if backend=='hybrid' else 'svd')
        row=plot.development_row('pixart',PANEL,item,400,[r['id'] for r in rows['confirm']],spec['confirm']['manifest_sha256'],
                                 20,score,path,select)
        lo,hi=estimate['approximate_t95']
        measured.append(dict(row,backend=backend,candidate=candidate,roles=aliases,state_sha256=params['physical'],
                             feature_path=plot.rel(feature),feature_sha256=item.feature_hash,reference_path=plot.rel(folder/'features/reference.npz'),
                             reference_sha256=val['common_reference_feature_sha256'],fid_t95_lo=lo,fid_t95_hi=hi))
    points.extend(measured)
    primary=stats['contrasts']['primary_deployed']
    intervals.append(dict(model='pixart',protocol=PANEL,contrast='primary_deployed',primary=True,candidate=roles['hybrid']['hybrid_selected'],
                          baseline=roles['release']['baseline'],difference=primary['estimate'],approximate_t95=primary['approximate_t95'],
                          groups=10,group_hash=val['groups_sha256'],source=plot.rel(score),source_sha256=done['confirmation_sha256']))
    return dict(rows=measured,search_fids=scores,search_sources=sources,search_reference_sha256=real_hash,release_winner=release,
                hybrid_winner=hybrid,roles=roles,contrasts=stats['contrasts'],selection=plot.rel(select),selection_sha256=plot.digest(select),
                confirmation=plot.rel(score),confirmation_sha256=plot.digest(score),timing=plot.rel(path),timing_sha256=plot.digest(path),
                verified=plot.rel(marker),verified_sha256=plot.digest(marker))


def markdown(report):
    if report is None:
        return []
    roles=report['roles']
    measured={r['method']:r for r in report['rows']}
    a,b=measured[roles['hybrid']['hybrid_selected']],measured[roles['release']['baseline']]
    d=report['contrasts']['primary_deployed']
    lo,hi=d['approximate_t95']
    lines=['### PixArt rank-down backend and K/V weight selection','',
           f"The released backend selected {WEIGHTS[report['release_winner']]} on FID200. "
           f"The hybrid backend selected {WEIGHTS[report['hybrid_winner']]} on the same reference features. "
           f"Cross-deployment on 400 fresh prompts produced {len(measured)} distinct backend/weight pairs.",'',
           '| K/V weights | Released backend FID200 | Hybrid backend FID200 |','|---|---:|---:|']
    for k in study.kv.POINTS:
        lines.append(f"| {WEIGHTS[k]} | {report['search_fids']['release'][k]:.4f} | {report['search_fids']['hybrid'][k]:.4f} |")
    lines+=['',f"The registered primary difference (hybrid with its FID200 choice minus released SVD32) was "
            f"{d['estimate']:+.4f} FID400, paired 95% interval [{lo:+.4f}, {hi:+.4f}]. The two deployments took "
            f"{a['seconds']:.4f} and {b['seconds']:.4f} median seconds per image in the same ten-call benchmark.",'',
            '[FID400 and factorial contrasts](pixart_lattice_fid400.png) · [Vector figure](pixart_lattice_fid400.pdf) · '
            '[Per-deployment sources](pixart_lattice_fid400.csv) · [All registered contrasts](pixart_lattice_contrasts400.csv)','']
    return lines
