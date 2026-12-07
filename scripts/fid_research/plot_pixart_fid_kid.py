"""Read the matched PixArt FID/KID study, including its shared-prefix primary endpoint."""
from collections import Counter

import numpy as np
from scipy.stats import t

from pixart_fid_kid_panel400 import orders
from pixart_last_step_paired2000 import groups


STUDY = 'large_real_fid_kid_confirm400_v1'
PANELS = {'paired': 'pixart_fid_kid400_paired', 'ordinary': 'pixart_fid_kid400_ordinary'}
NAMES = {'fid': 'FID fit', 'kid': 'KID fit', 'svd32': 'SVD32'}
STYLES = {'fid': 'gain', 'kid': 'kid', 'svd32': 'svd'}
PAIRS = [('kid', 'fid'), ('fid', 'svd32'), ('kid', 'svd32')]


def collect(plot, metrics, rows, intervals, pending):
    root = plot.RESULTS/'pixart'/STUDY
    marker = root/'completion.json'
    if not marker.is_file():
        pending.append(dict(model='pixart', study=STUDY, missing=[plot.rel(marker)]))
        return
    read, digest, check = plot.read, plot.digest, plot.require
    manifest, protocol, selection = (root/path for path in ('manifest.json', 'protocol.json', 'selection.json'))
    sp, tp = root/'fid.json', root/'latency.json'
    cohort, plan, selected = read(manifest), read(protocol)['design'], read(selection)
    end, score, timing = read(marker), read(sp), read(tp)
    run_path, impl_path = root/'execution.json', root/'implementation.json'
    run, run_hash, implementation = read(run_path), digest(run_path), read(impl_path)
    ids = [row['id'] for row in cohort]
    labels = groups(cohort)
    roles, weights = selected['role_to_arm'], selected['weights']
    arms = list(weights)
    targets = [f'{mode}/{arm}' for mode in PANELS for arm in arms]
    check(end['status']=='measured' and end['n']==plan['n']==score['count']==len(set(ids))==len(ids)==400
          and sorted(Counter(r['category'] for r in cohort).values())==[40]*10
          and digest(manifest)==plan['manifest_sha256'] and plot.compact_hash(ids)==plan['ordered_ids_sha256']
          and plot.compact_hash(labels.tolist())==plan['delete_labels_sha256']
          and (plan['steps'],plan['size'],plan['batch'],plan['affected_step'])==(20,1024,1,20)
          and set(roles)==set(NAMES) and roles==end['role_to_arm']==score['role_to_arm']
          and roles['svd32']=='svd32' and set(arms)==set(roles.values())
          and weights==run['weights'] and len(set(weights.values()))==end['unique_arms']==len(arms)
          and weights['svd32']==plan['original_up_sha256'] and '5090' in run['gpu']
          and end['ordinary_images']==end['paired_images']==400*len(arms)
          and run_hash==end['run']==score['run']==timing['run']
          and end['protocol_sha256']==run['protocol_sha256']==selected['protocol_sha256']==implementation['protocol_sha256']==digest(protocol)
          and digest(impl_path)==run['implementation_sha256']==selected['implementation_sha256']
          and run['source']==plan['native_config_sha256']==implementation['native_config_sha256']
          and run['state']==implementation['native_state_fingerprint']
          and end['fid_sha256']==digest(sp) and end['latency_sha256']==digest(tp)
          and end['selection_sha256']==run['selection_sha256']==digest(selection)
          and score['groups']==10 and score['primary']=='paired/kid_minus_fid'
          and set(score['physical_fid'])==set(targets) and set(score['feature_sha256'])==set(targets)|{'reference'},
          'Changed PixArt FID/KID endpoint, panel or deployment identity')
    for role, folder in plan['fit_folders'].items():
        fitroot = root.parent/folder
        frozen = read(fitroot/'fit_selection.json')
        entry = selected['fits'][role]
        trials = frozen['training']
        winner = int(np.argmin([p[role] for p in trials]))
        design = read(fitroot/'design.json')['design']
        check(frozen['design_sha256']==selected['fit_design_sha256'][role]==implementation['fit_design_sha256'][role]==digest(fitroot/'design.json')
              and design['training']==plan['training_400_sha256'] and design['development']==plan['development_160_sha256']
              and design['budget']['physical_vjps']==400 and design['settings']==plan['settings']
              and design['real_protocol_sha256']==plan['real_protocol_sha256']
              and frozen['reference_features_sha256']==plan['real_feature_sha256']
              and [p['fraction'] for p in trials]==design['fractions']==plan['fractions']
              and entry['weight']==weights[roles[role]]==trials[winner]['weight']
              and entry['winner_index']==frozen['fit_winner_index']==winner
              and entry['loss']==trials[winner][role] and entry['fraction']==frozen['fraction']==trials[winner]['fraction']
              and entry['fit_selection_sha256']==digest(fitroot/'fit_selection.json')
              and entry['checkpoint_sha256']==frozen['checkpoint_sha256']==digest(fitroot/'frozen_up.safetensors'),
              'Changed PixArt training budget or frozen update')
    proof_path = root/'equivalence.json'
    proof = read(proof_path)
    check(end['equivalence_sha256']==digest(proof_path) and proof['run']==run_hash
          and proof['checked']=={arm:ids[:2] for arm in arms if arm!='svd32'}
          and proof['exact']==['native_FF','terminal_latent','decoded','RGB'], 'Changed PixArt equivalence proof')
    schedule = orders(cohort,arms+['capture'],'generation')
    order_path = root/'generation_order.json'
    check(run['generation_order_sha256']==digest(order_path) and read(order_path)==schedule, 'Changed generation order')
    receipts, image_hashes = [], {key:[] for key in targets}
    for row in cohort:
        path = root/'rows'/(row['filename']+'.json')
        receipt = read(path)
        check(receipt['run']==run_hash and (receipt['id'],receipt['seed'])==(row['id'],row['seed'])
              and receipt['order']==schedule[row['id']] and receipt['original_replay_exact_rgb']
              and set(receipt['image_hashes'])==set(targets), 'Changed PixArt generation receipt')
        receipts.append(digest(path))
        for key in targets:
            image_hashes[key].append(receipt['image_hashes'][key])
    receipts_hash = plot.compact_hash(receipts)
    check(receipts_hash==score['ordered_receipts_sha256'], 'PixArt scored rows differ from deployed rows')
    bank = {}
    for key in ['reference',*targets]:
        path = root/'features'/(key+'.npz')
        ix, data, meta = plot.feature_data(path)
        sha = digest(path)
        source_matches = (plot.compact_hash(meta['image_hashes'])==run['ordered_reference_sha256']
                          if key=='reference' else meta['image_hashes']==image_hashes[key])
        check(ix.tolist()==ids and sha==score['feature_sha256'][key] and source_matches
              and meta['ordered_receipts_sha256']==receipts_hash and meta['source']==key and meta['run']==run_hash
              and all(meta[k]==v for k,v in plan['scoring'].items()), 'Changed PixArt feature rows or preprocessing')
        bank[key] = sha,data
    measured, deleted = {}, {}
    for key in targets:
        measured[key] = metrics.fid(bank[key],bank['reference'])
        check(abs(measured[key]-score['physical_fid'][key]['fid'])<1e-7, 'Changed PixArt feature FID')
        cache_key = '/'.join(('balanced-delete',bank[key][0],bank['reference'][0],plan['delete_labels_sha256']))
        if cache_key not in metrics.values:
            metrics.values[cache_key] = [plot.fid_terms(bank[key][1][labels!=g],bank['reference'][1][labels!=g])['fid'] for g in range(10)]
        deleted[key] = np.asarray(metrics.values[cache_key])
    timed_order = {}
    for name, split in [('warmup',cohort[:3]),('timed',cohort[3:13])]:
        timed_order.update(orders([dict(row,category='timing') for row in split],arms,'latency/'+name))
    check((timing['warmup'],timing['timed'])==(3,10) and timing['order']==timed_order
          and set(timing['samples'])==set(timing['median_seconds'])==set(arms), 'Changed interleaved latency protocol')
    expected_pairs = {f'{mode}/{a}_minus_{b}' for mode in PANELS for a,b in PAIRS}
    check(set(score['contrasts'])==expected_pairs, 'Missing PixArt FID/KID contrasts')
    for mode, panel in PANELS.items():
        for arm in arms:
            samples = timing['samples'][arm]
            check([(s['id'],s['seed']) for s in samples]==[(r['id'],r['seed']) for r in cohort[3:13]], 'Changed timed prompts')
            key = f'{mode}/{arm}'
            same = [role for role in NAMES if roles[role]==arm]
            params = dict(trajectory=mode, latency_trajectory='ordinary', weight_sha256=weights[arm],
                          training_fits={k:v for k,v in selected['fits'].items() if k in same})
            point = plot.Arm(root/'features'/(key+'.npz'),bank[key][0],measured[key],
                             dict(samples=samples,median_seconds=timing['median_seconds'][arm]),params,same,arm,
                             ' = '.join(NAMES[r] for r in same),STYLES[arm])
            rows.append(plot.development_row('pixart',panel,point,400,ids,plan['manifest_sha256'],20,sp,tp,selection))
        for a,b in PAIRS:
            key = f'{mode}/{a}_minus_{b}'
            first,second = f'{mode}/{roles[a]}',f'{mode}/{roles[b]}'
            observed = score['contrasts'][key]
            delta = measured[first]-measured[second]
            leave_out = deleted[first]-deleted[second]
            se = np.sqrt(.9*np.square(leave_out-leave_out.mean()).sum())
            ci = delta+np.array([-1,1])*t.ppf(.975,9)*se
            check((observed['candidate'],observed['control'])==(first,second)
                  and abs(observed['delta']-delta)<1e-7 and abs(observed['se']-se)<1e-7
                  and np.allclose(observed['delete_group_deltas'],leave_out,rtol=0,atol=1e-7)
                  and np.allclose(observed['approximate_t95'],ci,rtol=0,atol=1e-7), 'Changed PixArt FID/KID contrast')
            intervals.append(dict(model='pixart',protocol=panel,candidate=roles[a],baseline=roles[b],
                                  contrast=key,primary=(key==score['primary']),difference=delta,approximate_t95=ci.tolist(),
                                  groups=10,group_hash=plan['delete_labels_sha256'],source=plot.rel(sp),source_sha256=end['fid_sha256']))
