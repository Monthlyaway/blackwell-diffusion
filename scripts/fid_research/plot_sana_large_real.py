"""Show SANA's 2,500-reference FID choice with all four arms timed in the same session."""
import hashlib
import json

import numpy as np

STUDY = 'large_real_supervisor_confirm256_v1'
PANEL = 'sana_large_real256'
CANDIDATE = 'FID128_2500'
CONTROLS = ('query_FID', 'baseline', 'anchored_KID_U')
DISPLAY = {CANDIDATE: ('large_real', 'FID, 2,500 real', 'radius'),
           'query_FID': ('gain', 'FID, 128 real', 'gain'),
           'baseline': ('svd', 'SVD32', 'svd'),
           'anchored_KID_U': ('kid', 'Paired KID', 'kid')}


def ordered_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def collect(plot, metrics, rows, intervals, pending):
    source = plot.RESULTS/'sana/direct_fid_v1'
    previous = plot.RESULTS/'sana/radius_supervisor_v1'
    root = plot.RESULTS/'sana'/STUDY
    report_path = root/'confirmation.json'
    if not report_path.is_file():
        pending.append(dict(model='sana',study=STUDY,missing=[plot.rel(report_path)]))
        return
    read, digest, require = plot.read, plot.digest, plot.require
    plan_path = root/'protocol.json'
    plan = read(plan_path)['design']
    report = read(report_path)
    protocol_hash = digest(plan_path)
    old = read(previous/'confirmation.json')
    selector = plot.RESULTS/'reports/gain_real_reference/selectors.json'
    search_loss = read(selector)['results']['sana']
    panel = plot.ROOT/'artifacts/data/search_confirm256.json'
    sample = read(panel)
    ids = [r['id'] for r in sample]
    search = read(plot.ROOT/'artifacts/data/search.json')
    times_path = root/'latency.json'
    rates = read(times_path)
    roles = plan['roles']
    require(report['complete'] and plan['model']=='SANA-1.6B' and (plan['resolution'],plan['steps'],plan['batch_size'])==(1024,20,1) and
            report['count']==len(set(ids))==len(ids)==256 and ordered_hash(sample)==report['rows_sha256']==plan['holdout_rows_sha256']==old['rows_sha256'] and
            digest(panel)==plan['holdout_manifest_sha256'] and ordered_hash(search)==plan['search128_rows_sha256'] and
            digest(previous/'confirmation.json')==plan['controls_confirmation_sha256'] and digest(previous/'selection.json')==plan['controls_selection_sha256'] and
            report['roles']==roles and set(roles)==set(DISPLAY)==set(report['scores'])==set(report['median_seconds'])==set(rates['measurements']) and
            len({tuple(v) for v in roles.values()})==4 and roles[CANDIDATE]==search_loss['fresh_reference_winner']==[1.,1.0625] and
            roles['query_FID']==search_loss['matched_reference_winner'] and list(plot.BASE)==roles['baseline'] and
            digest(selector)==plan['search_winner_sha256']==report['selection_sha256'] and report['primary_control']=='query_FID' and
            set(report['paired_candidate_minus'])==set(plan['scores_reused'])==set(CONTROLS) and digest(times_path)==report['latency_sha256'] and
            rates['protocol_sha256']==report['design_sha256']==protocol_hash and rates['warmup']==3 and rates['repeats']==10,
            'Changed SANA FID128/2500 selector, confirmation or timing design')
    refpath = source/'confirm/real.npz'
    rids, real_features, metadata = plot.feature_data(refpath)
    real = digest(refpath), real_features
    policy = plan['feature_policy']
    require(rids.tolist()==ids and real[0]==plan['reference_features_sha256']==report['real_features_sha256']==old['real_features_sha256'] and
            metadata['source']=='real MJHQ' and all(metadata[k]==v for k,v in policy.items()), 'Changed SANA256 reference features')
    banks, arms = {}, {}
    timed_rows = [(r['id'],r['seed']) for r in search[3:13]]
    for role, point in roles.items():
        reused = role in CONTROLS
        origin = root if not reused else previous if role=='anchored_KID_U' else source
        result = report['scores'][role]
        tag = plot.gain_tag(point,6)
        folder = origin/'confirm'/tag
        scored_path = folder/'fid.json'
        scored = read(scored_path)
        feature_file = folder/'features.npz'
        indexed, generated, props = plot.feature_data(feature_file)
        banks[role] = digest(feature_file), generated
        if reused:
            require(old['roles'][role]==tag and result==plan['scores_reused'][role] and
                    all(result[k]==v for k,v in old['scores'][tag].items()), 'Reused SANA256 score or earlier realization changed')
        else:
            require(read(folder/'deployment.json')==dict(protocol_sha256=protocol_hash,source_sha256=plan['control_source_sha256'],
                                                         gains=point,count=256),'Unregistered new SANA256 deployment')
        measurement = rates['measurements'][role]
        require(origin==plot.ROOT/result['source'] and feature_file==plot.ROOT/result['cache'] and
                read(folder/'manifest.json')==sample and read(folder/'gains.json')==point==scored['gains']==result['gains'] and
                indexed.tolist()==ids and props['source']==digest(origin/'source.json')==plan['control_source_sha256'] and props['gains']==point and
                all(props[k]==v for k,v in policy.items()) and banks[role][0]==scored['features_sha256']==result['features_sha256'] and
                scored['count']==256 and abs(scored['fid']-result['fid'])<1e-7 and abs(metrics.fid(banks[role],real)-result['fid'])<1e-7 and
                [(r['id'],r['seed']) for r in measurement['samples']]==timed_rows and measurement['median_seconds']==report['median_seconds'][role],
                'Changed SANA256 deployed weights, feature rows, FID or timing block')
        params = dict(gains=point,reused_quality=reused,timing_session=plot.rel(times_path),quality_source=plot.rel(scored_path),quality_sha256=digest(scored_path))
        arm = plot.Arm(feature_file,banks[role][0],scored['fid'],measurement,params,[role],*DISPLAY[role])
        arms[role] = arm
        rows.append(plot.development_row('sana',PANEL,arm,256,ids,digest(panel),20,scored_path,times_path,plan_path))
    for control in CONTROLS:
        stats = report['paired_candidate_minus'][control]
        pair = metrics.contrast(banks[CANDIDATE],banks[control],real,8,20261206)
        require(stats['count']==256 and stats['groups']==8 and stats['seed']==20261206 and
                abs(stats['full']['candidate']-arms[CANDIDATE].fid)<1e-7 and abs(stats['full']['control']-arms[control].fid)<1e-7 and
                abs(stats['full']['difference']-pair['difference'])<1e-7 and
                np.allclose(stats['approximate_t95'],pair['approximate_t95'],rtol=0,atol=1e-7),'Changed paired SANA256 contrast')
        intervals.append(dict(model='sana',protocol=PANEL,candidate=arms[CANDIDATE].method,baseline=arms[control].method,
                              **pair,source=plot.rel(report_path),source_sha256=digest(report_path)))
