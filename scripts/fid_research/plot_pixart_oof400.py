"""Export the unconditional ordinary FID400 contrast of two frozen PixArt step rules."""
from pathlib import Path

import pixart_oof_confirm400 as study
from plot_pixart_gated400 import bank, checked_panel, contrast, timing

PANEL='pixart_oof_step400'
TITLE='PixArt-Σ · out-of-fold versus training-minimum FID step at ordinary deployment'
NAMES={study.BASE:'SVD32',study.TRAIN:'Training minimum',study.OOF:'Out-of-fold step'}
STYLE={study.BASE:'svd',study.TRAIN:'gain',study.OOF:'terminal'}


def collect(plot,metrics,points,intervals,pending):
    root=study.OUT
    done=root/'completion.json'
    if not done.is_file():
        pending.append(dict(model='pixart',study=root.name,missing=[plot.rel(done)]))
        return
    check,read,sha=plot.require,plot.read,plot.digest
    plan=read(root/'protocol.json')['design']
    manifest=root/'manifest.json'
    rows,labels=checked_panel(plot,manifest,dict(plan,ordered_ids_sha256=plan['ids_sha256'],delete_labels_sha256=plan['group_sha256']))
    logical=study.weights(plan)
    roles,unique=study.aliases(logical)
    arms=list(unique)
    sel=read(root/'selection.json')
    end=read(done)
    ex=read(root/'execution.json')
    run=sha(root/'execution.json')
    report=root/'fid.json'
    score=read(report)
    impl=read(root/'implementation.json')
    check(plan['arms']==study.ROLES and sel['role_to_arm']==end['role_to_arm']==score['role_to_arm']==roles
          and sel['weights']=={k:study.sha_tensor(v) for k,v in logical.items()} and end['status']=='measured'
          and end['n']==score['n']==400 and end['unique_arms']==len(arms) and end['ordinary_images']==400*len(arms)
          and end['run']==score['run']==run and end['protocol_sha256']==sel['protocol_sha256']==ex['protocol_sha256']==impl['protocol_sha256']==sha(root/'protocol.json')
          and end['selection_sha256']==ex['selection_sha256']==sha(root/'selection.json')
          and sel['implementation_sha256']==ex['implementation_sha256']==sha(root/'implementation.json')
          and ex['state']==impl['source_state'] and '5090' in ex['gpu'] and impl['preflight_sha256']==sha(study.FIT/'preflight.json')
          and end['fid_sha256']==sha(report) and end['latency_sha256']==sha(root/'latency.json')
          and score['primary']==study.OOF+'_minus_'+study.TRAIN and set(score['physical_fid'])==set(arms)
          and set(score['contrasts'])=={a+'_minus_'+b for a,b in study.PAIRS},'Changed OOF deployment or locked endpoint')
    for k,f in [(study.OOF,study.FIT),(study.TRAIN,study.FULL)]:
        check(sel['fit_locks'][k]==sha(f/'fit_selection.json') and sel['frozen_sha256'][k]==sha(f/'frozen_up.safetensors'),
              'Changed OOF selection or deployed checkpoint')
    proof=read(root/'equivalence.json')
    train_ids=[r['id'] for r in read(study.PARENT/'fit_manifest.json')[:2]]
    check(end['equivalence_sha256']==sha(root/'equivalence.json') and proof['run']==run and
          proof['checked']=={k:train_ids for k in arms} and proof['exact']==['native FF','latent','decoded','RGB'],
          'Missing physical OOF deployment equivalence')
    times=timing(plot,root,rows,arms,run)
    order=study.orders(rows,arms,'oof400/ordinary')
    check(read(root/'generation_order.json')==order and sha(root/'generation_order.json')==ex['order_sha256'],'Changed OOF arm order')
    receipts=[]
    img={k:[] for k in arms}
    for r in rows:
        p=root/'rows'/(r['filename']+'.json')
        v=read(p)
        check(v['run']==run and (v['id'],v['seed'])==(r['id'],r['seed']) and v['order']==order[r['id']] and set(v['sha256'])==set(arms),
              'Wrong ordinary generation receipt')
        receipts.append(sha(p))
        for k in arms:
            h=sha(root/'ordinary'/k/(r['filename']+'.png'))
            check(v['sha256'][k]==h,'Changed OOF RGB endpoint')
            img[k].append(h)
    receipt=plot.compact_hash(receipts)
    img['reference']=[sha(Path(r['reference_image'])) for r in rows]
    check(receipt==score['ordered_receipts_sha256'] and plot.compact_hash(img['reference'])==ex['reference_rows_sha256'],
          'OOF feature sources changed')
    files={k:root/'features'/(k+'.npz') for k in ['reference',*arms]}
    banks={k:bank(plot,f,rows,score['feature_sha256'][k],plan['scoring'],run,k,receipt,plot.compact_hash(img[k])) for k,f in files.items()}
    ref=banks.pop('reference')
    for k in arms:
        q=metrics.fid(banks[k],ref)
        check(abs(q-score['physical_fid'][k]['fid'])<1e-7,'Changed ordinary OOF FID')
        same=[role for role in study.ROLES if roles[role]==k]
        arm=plot.Arm(files[k],banks[k][0],q,dict(samples=times['samples'][k],median_seconds=times['median_seconds'][k]),
                     dict(weight_sha256=sel['weights'][k],trajectory='ordinary'),same,k,' = '.join(NAMES[role] for role in same),STYLE[k])
        points.append(plot.development_row('pixart',PANEL,arm,400,[r['id'] for r in rows],plan['manifest_sha256'],20,
                                         report,root/'latency.json',root/'selection.json'))
    for a,b in study.PAIRS:
        key=a+'_minus_'+b
        intervals.append(contrast(plot,metrics,PANEL,key,roles[a],roles[b],banks[roles[a]],banks[roles[b]],ref,labels,
                                  score['contrasts'][key],report,key==score['primary']))
