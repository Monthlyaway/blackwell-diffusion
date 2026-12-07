"""Audit two development-gated PixArt FID400 deployments, including zero-image decisions."""
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import t

from pixart_fid_kid_panel400 import orders
from pixart_last_step_paired2000 import groups
from pixart_scope_baselines400 import validate_timing
from pixart_tied_scale_confirm400 import gate

TIED, LOCAL = 'tied_scale_confirm400_v1', 'terminal_reconstruction_ellipsoid_v1/ordinary_confirm400'
PEER = 'large_real_fid_kid_confirm400_v1'
TIED_PANEL, LOCAL_PANEL = 'pixart_tied_scale400', 'pixart_constrained400'
TITLES = {TIED_PANEL:'PixArt-Σ · ordinary deployment of native E4M3 scale updates',
          LOCAL_PANEL:'PixArt-Σ · ordinary deployment of the reconstruction-constrained FID update'}
NAMES = dict(svd32='SVD32', tied='Row-tied scales',raw='Individual scales',constrained='Constrained FID',fid='FID fit',kid='KID fit')
STYLES = dict(svd32='svd',tied='terminal',raw='local',constrained='terminal',fid='gain',kid='kid')


def timing(plot,root,rows,arms,run):
    times=plot.read(root/'latency.json')
    schedule={}
    for namespace,part in [('warmup',rows[:3]),('timed',rows[3:13])]:
        schedule.update(orders([dict(r,category='timing') for r in part],arms,'latency/'+namespace))
    validate_timing(times,arms,rows,run,schedule)
    return times


def checked_panel(plot,manifest,plan):
    cohort=plot.read(manifest)
    ids=[r['id'] for r in cohort]
    labels=groups(cohort)
    plot.require(len(ids)==len(set(ids))==400 and sorted(Counter(r['category'] for r in cohort).values())==[40]*10
                 and plan['manifest_sha256']==plot.digest(manifest) and plan['ordered_ids_sha256']==plot.compact_hash(ids)
                 and plan['delete_labels_sha256']==plot.compact_hash(labels.tolist()),'Changed gated FID400 cohort')
    return cohort,labels


def bank(plot,path,cohort,sha,scoring,run,key,receipts,image_hash):
    ids,x,meta=plot.feature_data(path)
    plot.require(plot.digest(path)==sha and ids.tolist()==[r['id'] for r in cohort]
                 and all(meta[k]==v for k,v in scoring.items()) and meta['run']==run and meta['source']==key
                 and meta['ordered_receipts_sha256']==receipts and plot.compact_hash(meta['image_hashes'])==image_hash,
                 'Changed source of gated deployment features')
    return sha,x


def contrast(plot,metrics,panel,name,a,b,x,y,real,labels,observed,source,primary):
    full=metrics.fid(x,real)-metrics.fid(y,real)
    def deleted(pair):
        key='/'.join(('balanced-delete',pair[0],real[0],plot.compact_hash(labels.tolist())))
        if key not in metrics.values:
            metrics.values[key]=[plot.fid_terms(pair[1][labels!=g],real[1][labels!=g])['fid'] for g in range(10)]
        return np.asarray(metrics.values[key])
    v=deleted(x)-deleted(y)
    se=float(np.sqrt(.9*np.square(v-v.mean()).sum()))
    ci=full+np.array([-1,1])*t.ppf(.975,9)*se
    reported=observed['intervals']['fid']
    plot.require(len(observed['leave_group_out'])==10 and abs(observed['full']['delta']['fid']-full)<1e-7 and
                 np.allclose([r['delta']['fid'] for r in observed['leave_group_out']],v,rtol=0,atol=1e-7)
                 and abs(reported['delete_group_se']-se)<1e-7 and np.allclose(reported['approximate_t95'],ci,rtol=0,atol=1e-7),
                 'Changed paired FID400 interval')
    return dict(model='pixart',protocol=panel,candidate=a,baseline=b,contrast=name,primary=primary,
                difference=full,approximate_t95=ci.tolist(),groups=10,group_hash=plot.compact_hash(labels.tolist()),
                source=plot.rel(source),source_sha256=plot.digest(source))


def point(plot,cohort,manifest,panel,arm,same,quality,feature,score_path,latency_path,selection,times,params):
    data=plot.Arm(feature[0],feature[1],quality,dict(samples=times['samples'][arm],median_seconds=times['median_seconds'][arm]),
                  dict(trajectory='ordinary',**params),same,arm,' = '.join(NAMES[r] for r in same),STYLES[arm])
    return plot.development_row('pixart',panel,data,400,[r['id'] for r in cohort],plot.digest(manifest),20,score_path,latency_path,selection)


def tied(plot,metrics,root,points,intervals,rejected):
    read,sha,check=plot.read,plot.digest,plot.require
    end=read(root/'completion.json')
    sel=read(root/'selection.json')
    spec=read(root/'protocol.json')['design']
    fits={k:root.parent/n for k,n in [('tied','tied_scale_fid400_v1'),('raw','fullpanel_scale_fid400_v1')]}
    dev=read(fits['tied']/'comparison160.json')
    roles,weights=sel['role_to_arm'],sel['weights']
    values={k:r['fid'] for k,r in dev['scores'].items()}
    ok=gate(values)
    check(end['protocol_sha256']==sel['protocol_sha256']==sha(root/'protocol.json') and
          end['selection_sha256']==sha(root/'selection.json') and sel['implementation_sha256']==sha(root/'implementation.json')
          and sel['comparison160_sha256']==sha(fits['tied']/'comparison160.json') and dev['status']=='measured' and dev['n']==160
          and dev['raw_selection_sha256']==sha(fits['raw']/'selection.json') and dev['selection_sha256']==sha(fits['tied']/'fit_selection.json')
          and roles==end['role_to_arm'] and set(roles)==set(weights)==set(values)=={'svd32','raw','tied'}
          and roles['svd32']=='svd32' and dev['weights']==weights and spec['original_scale_sha256']==weights['svd32']
          and all(weights[roles[k]]==v for k,v in weights.items()) and len(set(roles.values()))==len(set(weights.values()))
          and sel['development_fid']==values and sel['gate_passed']==ok,'Changed conditional scale eligibility')
    for k,d in fits.items():
        lock=read(d/'fit_selection.json')
        trials=lock['training']
        i=int(np.argmin([r['fid'] for r in trials]))
        check(lock['fit_count']==400 and i==lock['fit_winner_index'] and trials[i]['weight']==weights[k]
              and trials[0]['weight']==weights['svd32'] and [r['fraction'] for r in trials]==spec['budgets']
              and sha(d/'fit_selection.json')==sel['fit_sha256'][k] and sha(d/'design.json')==spec['fit_protocol_sha256'][k]==lock['design_sha256']
              and sha(d/'frozen_scales.safetensors')==sel['checkpoint_sha256'][k]==lock['frozen_sha256' if k=='tied' else 'checkpoint_sha256'],
              'Changed physical scale training minimum')
    if not ok:
        check(end['status']=='skipped_development_gate' and end['ordinary_images']==0 and end['development_fid']==values,
              'Changed skipped scale result')
        rejected.append(dict(model='pixart',study=TIED,status='skipped',source_status=end['status'],source=plot.rel(root/'completion.json'),sha256=sha(root/'completion.json'),development_fid=values))
        return
    manifest=root/'manifest.json'
    cohort,labels=checked_panel(plot,manifest,spec)
    arms=list(dict.fromkeys(roles[k] for k in ('svd32','raw','tied')))
    run=sha(root/'execution.json')
    ex=read(root/'execution.json')
    report=root/'fid.json'
    score=read(report)
    check(end['status']=='measured' and end['n']==score['count']==400 and end['ordinary_images']==400*len(arms)
          and end['unique_arms']==len(arms) and end['run']==score['run']==run and end['fid_sha256']==sha(report)
          and end['latency_sha256']==sha(root/'latency.json') and end['selection_sha256']==ex['selection_sha256']
          and ex['protocol_sha256']==end['protocol_sha256'] and ex['implementation_sha256']==sel['implementation_sha256']
          and ex['native_state']==spec['native_state_fingerprint'] and '5090' in ex['gpu'] and score['role_to_arm']==roles
          and score['primary']=='tied_minus_svd32' and set(score['physical_fid'])==set(arms),'Changed ordinary scale deployment')
    timed=timing(plot,root,cohort,arms,run)
    order=orders(cohort,arms,'tied-scale/generation')
    check(order==read(root/'generation_order.json') and sha(root/'generation_order.json')==ex['order_sha256'],'Changed scale generation order')
    training_ids=[r['id'] for r in read(root.parent/'fullpanel_up_fid400_v1/fit_manifest.json')[:2]]
    check(set(end['equivalence'])==set(arms)-{'svd32'},'Missing native scale equivalence proof')
    for k,h in end['equivalence'].items():
        path=root/'equivalence'/k/'deployment_equivalence.json'
        proof=read(path)
        check(sha(path)==h and proof['run']==run and proof['checked']==training_ids and proof['exact']==['native FF','latent','decoded','RGB'],
              'Invalid ordinary scale equivalence proof')
    images={k:[] for k in arms}
    receipts=[]
    for r in cohort:
        path=root/'rows'/(r['filename']+'.json')
        row=read(path)
        check(row['run']==run and (row['id'],row['seed'])==(r['id'],r['seed']) and row['order']==order[r['id']]
              and set(row['sha256'])==set(arms),'Changed scale image receipts')
        receipts.append(sha(path))
        for k in arms:
            check(sha(root/'ordinary'/k/(r['filename']+'.png'))==row['sha256'][k],'Changed ordinary native scale PNG')
            images[k].append(row['sha256'][k])
    receipt=plot.compact_hash(receipts)
    check(plot.compact_hash([sha(Path(r['reference_image'])) for r in cohort])==ex['reference_rows_sha256'],'Changed scale reference images')
    check(receipt==score['ordered_receipts_sha256'],'Changed scored scale generation rows')
    src={k:root/'features'/(k+'.npz') for k in ['reference',*arms]}
    banks={k:bank(plot,p,cohort,score['feature_sha256'][k],spec['scoring'],run,k,receipt,
            ex['reference_rows_sha256'] if k=='reference' else plot.compact_hash(images[k])) for k,p in src.items()}
    for k in arms:
        v=metrics.fid(banks[k],banks['reference'])
        check(abs(v-score['physical_fid'][k]['fid'])<1e-7,'Changed native scale FID400')
        points.append(point(plot,cohort,manifest,TIED_PANEL,k,[r for r in roles if roles[r]==k],v,(src[k],banks[k][0]),
            report,root/'latency.json',root/'selection.json',timed,dict(weight_sha256=weights[k],timing_block='all distinct scale arms')))
    for a,b in [('tied','svd32'),('raw','svd32'),('tied','raw')]:
        key=a+'_minus_'+b
        intervals.append(contrast(plot,metrics,TIED_PANEL,key,roles[a],roles[b],banks[roles[a]],banks[roles[b]],banks['reference'],
                         labels,score['contrasts'][key],report,key==score['primary']))


def constrained(plot,metrics,root,points,intervals,rejected):
    read,sha,check=plot.read,plot.digest,plot.require
    parent=root.parent.parent/PEER
    replay=root.parent/'image_replay'
    rp=replay/'scores.json'
    images=read(rp)
    end=read(root/'completion.json')
    spec=read(root/'protocol.json')['design']
    tr,dev=[images[k][r]['fid']['delta'] for k,r in [('fit','fixed_real'),('development','matched')]]
    diag=read(root.parent/'diagnostic.json')
    check(end['protocol_sha256']==sha(root/'protocol.json') and end['replay_sha256']==sha(rp)
          and end['fixed_real_training_delta']==tr and end['matched_development_delta']==dev and np.isfinite([tr,dev]).all()
          and images['design_sha256']==spec['replay_design_sha256']==sha(replay/'design.json')
          and spec['checkpoint_sha256']==diag['checkpoint_sha256']==sha(root.parent/'frozen_up.safetensors') and diag['selected_up_sha256']==spec['selected_sha256']
          and (images['fit']['count'],images['development']['count'])==(400,160) and sha(parent/'protocol.json')==spec['parent_protocol_sha256'],
          'Changed constrained weights, replay scores or confirmation gate')
    if max(tr,dev)>=-1.e-6:
        check(end['status']=='not_advanced' and end['new_images']==0,'Invalid skipped constrained result')
        rejected.append(dict(model='pixart',study=LOCAL,status='skipped',source_status=end['status'],source=plot.rel(root/'completion.json'),sha256=sha(root/'completion.json'),
                             fit_delta=tr,development_delta=dev))
        return
    manifest=parent/'manifest.json'
    parent_plan=read(parent/'protocol.json')['design']
    cohort,labels=checked_panel(plot,manifest,parent_plan)
    report=root/'fid.json'
    score=read(report)
    run=sha(root/'execution.json')
    ex=read(root/'execution.json')
    other=read(parent/'completion.json')
    peer=read(parent/'fid.json')
    roles=peer['role_to_arm']
    check(end['status']=='measured' and end['new_images']==score['n']==400 and end['run']==score['run']==run
          and end['fid_sha256']==sha(report) and end['latency_sha256']==sha(root/'latency.json')
          and ex['protocol_sha256']==end['protocol_sha256'] and ex['replay_sha256']==end['replay_sha256'] and '5090' in ex['gpu']
          and ex['parent_completion_sha256']==sha(parent/'completion.json') and other['status']=='measured' and
          ex['parent_run']==other['run']==peer['run']==sha(parent/'execution.json') and other['fid_sha256']==sha(parent/'fid.json')
          and other['latency_sha256']==sha(parent/'latency.json') and spec['manifest_sha256']==sha(manifest)
          and spec['scoring']==parent_plan['scoring'] and set(roles)==set(score['contrasts'])=={'svd32','fid','kid'},
          'Changed constrained independent deployment or peer controls')
    timed=timing(plot,root,cohort,['svd32','constrained'],run)
    peer_arms=list(dict.fromkeys(roles[k] for k in ('svd32','fid','kid')))
    peer_timing=timing(plot,parent,cohort,peer_arms,ex['parent_run'])
    parent_receipts,own_receipts,imgs=[],[],[]
    peer_imgs={k:[] for k in peer_arms}
    for j,r in enumerate(cohort):
        name=r['filename']+'.json'
        p,q=root/'rows'/name,parent/'rows'/name
        x,y=read(p),read(q)
        check(x['run']==run and y['run']==ex['parent_run'] and x['seed']==y['seed']==r['seed'] and x['id']==y['id']==r['id']
              and x['same_trajectory_replay_checked']==(j<2),'Changed constrained or peer generation rows')
        check(sha(root/'ordinary_last_step'/(r['filename']+'.png'))==x['png_sha256'],'Changed ordinary constrained PNG')
        own_receipts.append(sha(p))
        parent_receipts.append(sha(q))
        imgs.append(x['png_sha256'])
        for k in peer_arms:
            check(sha(parent/'ordinary'/k/(r['filename']+'.png'))==y['image_hashes']['ordinary/'+k],'Changed ordinary peer PNG')
            peer_imgs[k].append(y['image_hashes']['ordinary/'+k])
    ph=plot.compact_hash(parent_receipts)
    check(ph==peer['ordered_receipts_sha256'],'Changed parent FID400 receipts')
    parent_ex=read(parent/'execution.json')
    check(plot.compact_hash([sha(Path(r['reference_image'])) for r in cohort])==parent_ex['ordered_reference_sha256'],'Changed constrained reference images')
    def previous(k):
        key=k if k=='reference' else 'ordinary/'+k
        f=parent/'features'/(key+'.npz')
        return bank(plot,f,cohort,peer['feature_sha256'][key],spec['scoring'],ex['parent_run'],key,ph,
                    parent_ex['ordered_reference_sha256'] if k=='reference' else plot.compact_hash(peer_imgs[k]))
    ref=previous('reference')
    pub={k:previous(k) for k in peer_arms}
    own=bank(plot,root/'features.npz',cohort,score['feature_sha256'],spec['scoring'],run,'constrained',plot.compact_hash(own_receipts),plot.compact_hash(imgs))
    val=metrics.fid(own,ref)
    check(abs(val-score['candidate']['fid'])<1e-7,'Changed constrained FID400')
    points.append(point(plot,cohort,manifest,LOCAL_PANEL,'constrained',['constrained'],val,(root/'features.npz',own[0]),report,
                  root/'latency.json',root/'protocol.json',timed,dict(weight_sha256=spec['selected_sha256'],timing_block='constrained and SVD32')))
    for k in peer_arms:
        v=metrics.fid(pub[k],ref)
        check(abs(v-peer['physical_fid']['ordinary/'+k]['fid'])<1e-7,'Changed parent ordinary FID400')
        measured_here=k=='svd32'
        points.append(point(plot,cohort,manifest,LOCAL_PANEL,k,[r for r,a in roles.items() if a==k],v,(parent/'features/ordinary'/(k+'.npz'),pub[k][0]),
              parent/'fid.json',(root if measured_here else parent)/'latency.json',parent/'selection.json',timed if measured_here else peer_timing,
              dict(reused_quality=True,timing_block='constrained and SVD32' if measured_here else 'original FID/KID comparison')))
    for role,k in roles.items():
        intervals.append(contrast(plot,metrics,LOCAL_PANEL,'constrained_minus_'+role,'constrained',k,own,pub[k],ref,labels,
                                  score['contrasts'][role],report,role=='svd32'))


def collect(plot,metrics,rows,intervals,pending,rejected):
    for name,method in [(TIED,tied),(LOCAL,constrained)]:
        root=plot.RESULTS/'pixart'/name
        marker=root/'completion.json'
        if not marker.is_file():
            pending.append(dict(model='pixart',study=name,missing=[plot.rel(marker)]))
        else:
            method(plot,metrics,root,rows,intervals,rejected)
