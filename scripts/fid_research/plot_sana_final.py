"""Ingest the gated SANA final5000 deployment into the common MJHQ FID-latency figure."""
import numpy as np
from scipy.stats import t

from fit_stable_search import contents_hash, tag
from sana_final5000 import CONTROLS, ORDER, choose


def collect(plot, metrics, rows, intervals, pending, rejected):
    root = plot.RESULTS/'sana/frozen_supervisor_final5000_v1'
    endfile = root/'completion.json'
    if not endfile.is_file():
        pending.append(dict(model='sana',study=root.name,missing=[plot.rel(endfile)]))
        return
    spec = plot.read(root/'protocol.json')['design']
    decision = plot.read(root/'selection.json')
    done = plot.read(endfile)
    ranking,winner = choose(decision['estimates'],spec['role_order'],spec['max_latency_ratio'])
    role = winner['role'] if winner else None
    gains = winner['gains'] if winner else None
    plot.require(spec['role_order']==ORDER and spec['controls']==CONTROLS and spec['max_latency_ratio']==1.05 and
                 spec['n']==5000 and (spec['steps'],spec['resolution'],spec['batch'],spec['groups'])==(20,1024,1,10) and
                 done['protocol_sha256']==decision['protocol_sha256']==plot.digest(root/'protocol.json') and
                 done['selection_sha256']==plot.digest(root/'selection.json') and
                 all(plot.digest(plot.ROOT/k)==v for k,v in decision['holdout_inputs'].items()) and
                 decision['physical_ranking']==ranking and decision['gains']==gains and done['selected_role']==decision['selected_role']==role,
                 'Changed SANA final promotion')
    if role is None:
        plot.require(done['status']=='not_advanced' and done['n']==0 and not (root/'design.json').is_file(),
                     'Invalid SANA non-promotion receipt')
        rejected.append(dict(model='sana',study=root.name,status='not_advanced',source=plot.rel(endfile),sha256=plot.digest(endfile)))
        return
    plan = plot.read(root/'design.json')
    scorefile = root/'confirmation.json'
    scores = plot.read(scorefile)
    timefile = root/'latency.json'
    timing = plot.read(timefile)
    design_hash = plot.digest(root/'design.json')
    manifest = plot.RESULTS/'fid_protocol/final5000.json'
    cohort = plot.read(manifest)
    ids = [r['id'] for r in cohort]
    clock_panel = plot.RESULTS/'fid_protocol/search400.json'
    timing_rows = [(r['id'],r['seed']) for r in plot.read(clock_panel)[3:13]]
    configs = {k:dict(source='svd' if k=='selected' else k,gains=gains if k=='selected' else list(plot.BASE)) for k in [*CONTROLS,'selected']}
    plot.require(done['status']=='measured' and len(ids)==len(set(ids))==done['n']==scores['n']==5000 and
                 plot.digest(manifest)==plan['manifest_sha256']==spec['panel_sha256'] and contents_hash(cohort)==spec['ordered_rows_sha256'] and
                 plot.digest(clock_panel)==spec['timing_manifest_sha256'] and
                 done['confirmation_sha256']==plot.digest(scorefile) and done['latency_sha256']==plot.digest(timefile) and
                 scores['design_sha256']==timing['design_sha256']==design_hash and
                 scores['selection_sha256']==timing['selection_sha256']==plan['selection_sha256']==done['selection_sha256'] and
                 scores['selected_role']==role and scores['gains']==gains and scores['primary_control']=='i3' and
                 configs==plan['configurations'] and plan['features']==spec['feature_policy'] and
                 set(configs)==set(scores['scores'])==set(timing['measurements']) and set(CONTROLS)==set(scores['paired_selected_minus']),
                 'Unmatched final SANA controls, scores or timing')
    refpath = root/'svd/reference/final5000/real.npz'
    ref_ids,ref,metadata = plot.feature_data(refpath)
    real = plot.digest(refpath),ref
    plot.require(ref_ids.tolist()==ids and real[0]==scores['reference_sha256'] and
                 contents_hash(metadata['image_hashes'])==plan['reference_hashes_sha256'] and metadata['source']=='real MJHQ' and
                 all(metadata[k]==v for k,v in spec['feature_policy'].items()), 'Changed final SANA references or feature policy')
    display = dict(selected=('gain','Frozen winner','gain'),svd=('svd','SVD32','svd'),i3=('local','I3 output MSE','local'),bf16=('bf16','BF16','bf16'))
    arms = {}
    for key,cfg in configs.items():
        source,point = cfg['source'],cfg['gains']
        origin = root/source
        folder = origin/'final5000'/tag(point)
        path = folder/'features.npz'
        sc = scores['scores'][key]
        bank_ids,features,identity = plot.feature_data(path)
        sha = plot.digest(path)
        deploy = dict(source=source,design_sha256=design_hash,selection_sha256=done['selection_sha256'],count=len(ids),gains=point,
                      down_backend='bf16' if source=='bf16' else 'native')
        rawfile = root/'timings'/(source+'.json')
        raw = plot.read(rawfile)
        measurement = timing['measurements'][key]
        plot.require(plot.read(folder/'deployment.json')==deploy and sc==plot.read(folder/'fid.json') and
                     sc['count']==len(ids) and plot.read(folder/'manifest.json')==cohort and plot.read(folder/'gains.json')==sc['gains']==point and
                     bank_ids.tolist()==ids and sha==sc['features_sha256'] and identity['source']==plot.digest(origin/'source.json') and
                     identity['gains']==point and all(identity[k]==v for k,v in spec['feature_policy'].items()) and
                     abs(metrics.fid((sha,features),real)-sc['fid'])<1e-7 and raw['design_sha256']==design_hash and raw['warmup']==3 and
                     raw['repeats']==10 and raw['measurements'][tag(point)]==measurement and
                     [(r['id'],r['seed']) for r in measurement['samples']]==timing_rows,'Changed final SANA deployment, FID or latency')
        arm = plot.Arm(path,sha,sc['fid'],measurement,dict(cfg,selected_role=role if key=='selected' else None),[key],*display[key])
        arms[key] = arm
        rows.append(plot.development_row('sana','fresh_final5000',arm,len(ids),ids,spec['panel_sha256'],spec['steps'],scorefile,rawfile,root/'selection.json'))
    for ctrl in ('i3','svd','bf16'):
        stats = scores['paired_selected_minus'][ctrl]
        sel = arms['selected']
        ref = arms[ctrl]
        ratio = sel.timing['median_seconds']/ref.timing['median_seconds']
        file = root/'contrasts'/('selected_minus_'+ctrl+'.json')
        paired = plot.read(file)
        delta = sel.fid-ref.fid
        values = np.asarray(stats['leave_group_out_delta'])
        se = np.sqrt(.9*np.square(values-values.mean()).sum())
        ci = delta+np.array([-1.,1.])*t.ppf(.975,9)*se
        plot.require(abs(ratio-timing['selected_over_control'][ctrl])<1e-10 and paired['stats']==stats and paired['design_sha256']==design_hash and
                     paired['features']==[sel.feature_hash,ref.feature_hash,real[0]] and stats['seed']==spec['seed'] and stats['count']==len(ids) and
                     stats['groups']==10 and values.shape==(10,) and abs(stats['full']['difference']-delta)<1e-7 and
                     abs(stats['delete_group_se']-se)<1e-7 and np.allclose(stats['approximate_t95'],ci,rtol=0,atol=1e-7),
                     'Changed final SANA paired contrast or latency ratio')
        intervals.append(dict(model='sana',protocol='fresh_final5000',candidate=sel.method,baseline=ref.method,
                              difference=delta,approximate_t95=ci.tolist(),groups=10,seed=spec['seed'],
                              source=plot.rel(file),source_sha256=plot.digest(file)))
