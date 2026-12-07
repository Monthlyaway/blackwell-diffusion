"""Publish the freshly rendered expected-FID policy only with its verified physical clocks."""
import numpy as np

PANEL='flux_expected_fid2000'
TITLE='FLUX.1-schnell · ordinary expected-FID routing on 2,000 images'
DISPLAY={'unit':('Custom SVD32','svd'),'challenger':('Fixed FF ×1.0625','local'),
         'old_t5':('Projected-T5 policy','stable'),'live':('Expected-FID policy','gain'),
         'official':('Official NVFP4 (separate clock)','official')}
CLOCK_ARM={'unit':'unit','challenger':'challenger','old_t5':'t5','live':'rb'}


def banks(plot,study,end):
    timer,ctrl=study.timer,study.controls
    rows,_,hashes,mask=study.generation(True)
    extracted=plot.read(study.OUT/'extraction.json')
    policy=plot.read(ctrl.donor.SHARED/'design.json')['feature_policy']
    plot.require(extracted['policy']==policy and extracted['generation']==end['generation']
                 and end['high_count']==int(mask.sum()) and end['offline']==plot.digest(timer.RESULT),
                 'Live generation, extraction or selected routes changed')
    live,provenance=ctrl.donor.read_feature(study.FEATURES,rows,extracted['sha256'],dict(**policy,config_sha256=plot.digest(study.EXECUTION)))
    plot.require(provenance['image_hashes']==hashes,'Expected-FID features do not come from the ordinary policy PNGs')
    old=plot.read(ctrl.OUT/'outcome.json')
    plot.require(old['native_run']==plot.digest(ctrl.NATIVE) and old['extraction']==plot.digest(ctrl.OUT/'extraction.json')
                 and old['sources']['adaptive']['path']==plot.rel(ctrl.FEATURES),'Old T5 is not its ordinary native release')
    _,old_hashes=ctrl.ordinary(rows,plot.read(ctrl.OUT/'routes.json'))
    prev,p=ctrl.donor.read_feature(ctrl.FEATURES,rows,old['sources']['adaptive']['sha256'],dict(**policy,config_sha256=plot.digest(ctrl.NATIVE)))
    plot.require(p['image_hashes']==old_hashes,'Old T5 features do not come from the ordinary policy PNGs')
    values,sources=ctrl.replay.physical_banks(rows)
    ctrl.source_control_checks(rows,values,sources)
    plot.require(sources==end['sources'] and old['sources']['reference']==sources['reference'],
                 'Different official/fixed-control images or reference JPEGs')
    values.update(live=live,old_t5=prev)
    sources=dict(sources,live=dict(path=plot.rel(study.FEATURES),sha256=extracted['sha256']),old_t5=old['sources']['adaptive'])
    plot.require(set(values)==set(sources)=={'reference',*DISPLAY} and all(
        x.shape==(2000,2048) and x.dtype==np.float32 and np.isfinite(x).all() for x in values.values()),
        'Incomplete ordinary policy comparison banks')
    return rows,{k:(v['sha256'],values[k]) for k,v in sources.items()},sources


def verified_clock(plot,study,end):
    timer=study.timer
    marker=timer.OUT/'completion.json'
    receipt=plot.read(marker)
    plot.require((timer.OUT/'verified.sha256').read_text()==plot.digest(marker)+'  '+plot.rel(marker)+'\n'
                 and receipt['status']=='measured' and end['clock']==plot.digest(marker),
                 'Expected-FID quality and validated native timing refer to different sessions')
    plan,_,timed,_,_=timer.register()
    medians=timer.check_session(receipt,plan,timed)
    path=timer.OUT/'sessions'/receipt['session']/'latency.json'
    plot.require(plot.digest(path)==receipt['files']['latency'] and end['median_seconds']==medians,
                 'Raw RB session differs from the confirmed latency')
    return path,plot.read(path),receipt['session']


def collect(plot,metrics,points,intervals):
    parent=plot.RESULTS/'flux/policy_expected_fid_exploratory_v1'
    root=parent/'ordinary_quality2000'
    marker=root/'completion.json'
    if not marker.is_file():
        return
    import flux_policy_native_quality as study
    end=plot.read(marker)
    plot.require(root==study.OUT and (root/'gate.json').is_file() and end['protocol']==plot.digest(root/'protocol.json'),
                 'Different live quality registration or missing gate')
    eligible=study.qualified()
    if not eligible:
        plot.require(end==dict(protocol=plot.digest(root/'protocol.json'),clock=plot.digest(study.timer.OUT/'completion.json'),
                               status='not_advanced',fresh_native_images=0),'Closed quality gate contains measurements')
        return
    ctrl=study.controls
    plot.require(end['status']=='measured' and end['fresh_native_images']==end['reference_n']==2000
                 and (ctrl.OUT/'verified.sha256').is_file() and end['prior_t5']==plot.digest(ctrl.OUT/'outcome.json')
                 and end['generation']==plot.digest(root/'generation.json')
                 and end['extraction']==plot.digest(root/'extraction.json') and study.EXECUTION.is_file(),
                 'Missing or mismatched ordinary native generation, helper or T5 proof')
    manifest=ctrl.PANEL
    selection=parent/'selection.json'
    fixed=parent/'confirm2000_protocol.json'
    plot.require(plot.read(fixed)['development'][plot.rel(selection)]==plot.digest(selection),
                 'Expected-FID policy selection differs from the frozen model')
    clock,raw,session=verified_clock(plot,study,end)
    rows,data,src=banks(plot,study,end)
    ids=[r['id'] for r in rows]
    plot.require(rows==plot.read(manifest) and len(set(ids))==len(rows)==2000,'Different ordinary RB quality panel')
    previous=[r for r in points if (r['model'],r['protocol'],r['method'])==('flux','flux_context2000','official')]
    official=ctrl.donor.SHARED/'latency.json'
    plot.require(len(previous)==1 and previous[0]['feature_sha256']==src['official']['sha256']
                 and previous[0]['timing_source']==plot.rel(official) and previous[0]['timing_sha256']==plot.digest(official)
                 and previous[0]['quality_manifest_sha256']==plot.digest(manifest),
                 'Official reference has no verified separate clock on this cohort')
    stats=end['statistics']
    plot.require(stats['groups']==np.random.default_rng(20261207).permutation(len(rows)).reshape(10,-1).tolist(),
                 'Different paired delete groups on the ordinary policy panel')
    result_rows,new_pairs=[],[]
    ref=data['reference']
    for name,(label,style) in DISPLAY.items():
        score=metrics.fid(data[name],ref)
        plot.require(abs(score-stats['scores'][name])<1e-7,'Reported FID differs from the ordinary '+name+' feature matrix')
        if name=='official':
            t=plot.read(official)['measurements']['official']['baseline']
            tpath=official
            params=dict(deployment='official',clock_session='separate official donor')
        else:
            a=CLOCK_ARM[name]
            t=dict(samples=raw['samples'][a],median_seconds=raw['median_seconds'][a])
            tpath=clock
            params=dict(deployment='custom rank32',clock_session=session)
        params.update(native_groups=304,quality_origin=(
            'new ordinary expected-FID PNGs' if name=='live' else 'previous ordinary '+name+' PNGs'))
        if name=='live':
            params['high_count']=end['high_count']
        path=plot.ROOT/src[name]['path']
        arm=plot.Arm(path,src[name]['sha256'],score,t,params,[name],name,label,style)
        row=plot.development_row('flux',PANEL,arm,len(rows),ids,plot.digest(manifest),4,marker,tpath,selection)
        result_rows.append(dict(row,feature_path=plot.rel(path),feature_sha256=arm.feature_hash,
                                source_protocol=PANEL,common_timing_session='T2' if name=='official' else 'T1'))
        if name!='live':
            measured=metrics.contrast(data['live'],data[name],ref,10,20261207)
            reported=stats['paired_live_minus'][name]
            plot.require(abs(measured['difference']-reported['delta'])<1e-7
                         and np.allclose(measured['approximate_t95'],reported['t95'],atol=1e-7,rtol=0),
                         'Changed ordinary paired FID contrast '+name)
            new_pairs.append(dict(model='flux',protocol=PANEL,contrast='live_minus_'+name,candidate='live',baseline=name,primary=name=='old_t5',
                                  **measured,source=plot.rel(marker),source_sha256=plot.digest(marker)))
    points.extend(result_rows)
    intervals.extend(new_pairs)
