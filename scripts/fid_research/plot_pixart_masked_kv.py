"""Publish the ordinary native text K/V FID800 comparison selected by matched FID200."""
from collections import Counter
from pathlib import Path

import pixart_kv_fid_search as study
from plot_pixart_gated400 import bank, contrast

PANEL = 'pixart_masked_kv800'
TITLE = 'PixArt-Σ · mask-aware text K/V corrections selected by FID200'
BASE, MIXED = study.BASE, study.MIXED
PAIRS = [('fid',BASE),('fid',MIXED),(BASE,MIXED)]


def calibrated(plot, rec, impl):
    import pixart_text_kv_calibrate as fit
    p = fit.OUT
    done = plot.read(p/'completion.json')
    plot.require(done['status']=='measured' and done['native_layer_count']==56 and done['diagnostic_count']==60
                 and rec['fit_sha256']==plot.digest(p/'completion.json')
                 and done['protocol_sha256']==impl['calibration_protocol_sha256']==plot.digest(p/'protocol.json')
                 and done['fit_sha256']==plot.digest(p/'fit.json') and done['native_contract_sha256']==plot.digest(p/'native_contract.json')
                 and done['checkpoint_sha256']==plot.digest(p/'weights.safetensors'), 'Changed calibration for the K/V search')
    values = fit.load_calibration()
    _, aliases, physical = study.candidate_weights({k:v[0] for k,v in values.items()},{k:v[1] for k,v in values.items()})
    return aliases,physical


def check_panel(plot,metrics,root,stage,plan,rows,arms,result):
    folder = root/stage
    rec = plot.read(folder/'execution.json')
    run = plot.digest(folder/'execution.json')
    order = study.orders(rows,arms,'masked-kv/'+stage)
    check = plot.require
    check(rec['stage']==stage and rec['arms']==arms and result['n']==len(rows) and result['run']==run
          and rec['protocol_sha256']==plot.digest(root/'protocol.json') and rec['implementation_sha256']==plot.digest(root/'implementation.json')
          and rec['native_config_sha256']==plan['source_config_sha256'] and rec['manifest_sha256']==plan[stage+'_manifest_sha256']
          and rec['archive_sha256']==plan['archive_sha256'] and '5090' in rec['gpu']
          and rec['matmul_tf32']==plan['settings']['generation_matmul_tf32'] and rec['cudnn_tf32']==plan['settings']['generation_cudnn_tf32']
          and result['order_sha256']==study.objhash(order) and set(result['feature_sha256'])=={'reference',*arms}
          and set(result['scores'])==set(arms), 'Changed measured K/V panel')
    rgb = {a:[] for a in arms}
    receipts = []
    for r in rows:
        expected = order[r['id']]
        receipts.append(study.row_images(folder,r,expected,run))
        images = plot.read(folder/'rows'/(r['filename']+'.json'))['images']
        for a in arms:
            rgb[a].append(images[a])
    rgb['reference'] = [plot.digest(Path(r['reference_image'])) for r in rows]
    receipt = study.objhash(receipts)
    check(receipt==result['ordered_receipts_sha256'] and study.objhash(rgb['reference'])==rec['reference_sha256']==plan[stage+'_reference_ordered_sha256'],
          'Changed K/V reference or row receipts')
    banks = {a:bank(plot,folder/'features'/(a+'.npz'),rows,result['feature_sha256'][a],plan['scorer'],run,a,receipt,study.objhash(h))
             for a,h in rgb.items()}
    ref = banks.pop('reference')
    for a in arms:
        check(abs(result['scores'][a]['fid']-metrics.fid(banks[a],ref))<1e-7, 'Changed ordinary K/V FID')
    return rec,banks,ref


def collect(plot,metrics,points,intervals,pending):
    root = study.OUT
    protocol, select, confirm, timed, marker = [root/(k+'.json') for k in ('protocol','selection','confirmation','latency','completion')]
    if not protocol.is_file() and not marker.exists():
        pending.append(dict(model='pixart',study=root.name,missing=[plot.rel(protocol),plot.rel(marker)]))
        return
    plan = plot.read(protocol)
    query,cohort = [plot.read(root/name) for name in ('search200.json','confirm800.json')]
    check,sha = plot.require,plot.digest
    check(plan['candidates']==[list(g) for g in study.POINTS.values()] and plan['search_manifest_sha256']==sha(root/'search200.json')
          and plan['confirm_manifest_sha256']==sha(root/'confirm800.json') and plan['settings']['steps']==20
          and (plan['settings']['resolution'], plan['settings']['guidance'],plan['settings']['batch'])==(1024,4.5,1)
          and sorted(Counter(r['category'] for r in query).values())==[20]*10
          and sorted(Counter(r['category'] for r in cohort).values())==[80]*10
          and len({r['id'] for r in query+cohort})==1000, 'Invalid registered K/V search or confirmation cohort')
    if not marker.is_file():
        pending.append(dict(model='pixart',study=root.name,missing=[plot.rel(marker)],protocol_sha256=sha(protocol),
                            search_count=len(query),confirm_count=len(cohort)))
        return
    sel,score,timing,end,impl = [plot.read(p) for p in [select,confirm,timed,marker,root/'implementation.json']]
    ex = plot.read(root/'search/execution.json')
    aliases,physical = calibrated(plot,ex,impl)
    search_arms = list(dict.fromkeys(aliases.values()))
    check_panel(plot,metrics,root,'search',plan,query,search_arms,sel)
    winner = min(study.POINTS,key=lambda a:sel['scores'][aliases[a]]['fid'])
    check(sel['selected']==winner and sel['winner']==aliases[winner] and sel['gains']==list(study.POINTS[winner])
          and sel['physical_sha256']==ex['packed_weights']==physical and sel['aliases']==ex['aliases']==aliases,
          'Search winner differs from measured FID or calibrated weights')
    roles = {BASE:BASE,'fid':aliases[winner],MIXED:MIXED}
    arms = list(dict.fromkeys(roles.values()))
    rec,banks,ref = check_panel(plot,metrics,root,'confirm',plan,cohort,arms,score)
    run = sha(root/'confirm/execution.json')
    labels = study.groups(cohort)
    check(end['status']=='measured' and end['n']==len(cohort) and end['new_confirmation_images']==len(arms)*800
          and end['unique_arms']==len(arms) and end['run']==run and end['confirmation_sha256']==sha(confirm)
          and end['latency_sha256']==score['latency_sha256']==sha(timed) and impl['protocol_sha256']==sha(protocol)
          and end['selection_sha256']==score['selection_sha256']==rec['selection_sha256']==sha(select)
          and rec['packed_weights']==physical and rec['aliases']==aliases and rec['fit_sha256']==ex['fit_sha256']
          and score['roles']==roles and score['median_seconds']==timing['median_seconds']
          and score['delete_labels_sha256']==study.objhash(labels.tolist())
          and all(sorted(Counter(r['category'] for r,l in zip(cohort,labels) if g==l).values())==[8]*10 for g in range(10))
          and set(score['contrasts'])=={a+'_minus_'+b for a,b in PAIRS}, 'Changed K/V confirmation receipt or physical roles')
    study.validate_timing(timing,arms,cohort,run,study.timing_order(cohort,arms))
    for a in arms:
        same = [role for role,val in roles.items() if val==a]
        native = 224 if a==MIXED else 280
        gain = list(study.POINTS[a]) if a!=MIXED else None
        name = {BASE:'SVD32', MIXED:'BF16 text K/V'}.get(a)
        if 'fid' in same:
            name = ('SVD32 = FID pick' if a==BASE else 'FID pick (K=%g, V=%g)' % tuple(sel['gains']))
        style = 'svd' if a==BASE else ('radius' if a==MIXED else 'gain')
        item = plot.Arm(root/'confirm/features'/(a+'.npz'),banks[a][0],metrics.fid(banks[a],ref),
                        dict(samples=timing['samples'][a],median_seconds=timing['median_seconds'][a]),
                        dict(trajectory='ordinary',gains=gain,packed_sha256=physical.get(a),native_projections=native,total_projections=280),
                        same,a,name,style)
        row = plot.development_row('pixart',PANEL,item,len(cohort),[r['id'] for r in cohort],plan['confirm_manifest_sha256'],20,
                                   confirm,timed,select)
        points.append(dict(row,native_projection_count=native,total_projection_count=280))
    for a,b in PAIRS:
        key = a+'_minus_'+b
        out = contrast(plot,metrics,PANEL,key,roles[a],roles[b],banks[roles[a]],banks[roles[b]],ref,labels,
                       score['contrasts'][key],confirm,(a,b)==PAIRS[0])
        intervals.append(dict(out,speedup_vs_control=timing['median_seconds'][roles[b]]/timing['median_seconds'][roles[a]]))
