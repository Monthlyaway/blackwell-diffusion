"""Read sealed image-FID selections and matched dev confirmations for compensated FF2 ranges."""
from pathlib import Path

import numpy as np

from compare_flux_supervisors import row_hash
from flux_terminal_panel import disjoint
from pixart_last_step_paired2000 import objhash
from pixart_reround_fid import verify_values
from pixart_scope_baselines400 import timing_order, validate_timing
from plot_flux_dev_physical import read_bank

PANEL = 'flux_dev_dyadic256'
TITLE = 'FLUX.1-dev · compensated FF2 range · independent 256'
MODEL = 'flux_dev'


def read_stage(plot, metrics, root, split, spec, result, arms, done):
    folder = root / ('fit128' if split=='search' else 'confirm256')
    run_file = folder/'execution.json'
    ex, run = plot.read(run_file), plot.digest(run_file)
    proof = spec['cohorts'][split]
    manifest = plot.ROOT/proof['manifest']
    rows = plot.read(manifest)
    ids = [r['id'] for r in rows]
    n = 128 if split=='search' else 256
    plot.require(len(set(ids))==len(rows)==proof['n']==n==result['n'] and plot.digest(manifest)==proof['manifest_sha256']
                 and row_hash(rows)==proof['ordered_rows_sha256']==result['ordered_rows_sha256'] and ex['cohort']==proof,
                 'Changed dev manifest or ordered population')
    plot.require(ex['stage']==split and ex['arms']==result['fresh_roles']==arms and ex['protocol_sha256']==done['protocol_sha256']
                 and ex['implementation_sha256']==done['implementation_sha256'] and run==result['run']
                 and ex['physical']=={a:spec['physical'][a] for a in arms} and result['physical']==spec['physical']
                 and ex['scope']==spec['layers'] and ex['checkpoint_sha256']==spec['checkpoint_sha256']
                 and '5090' in ex['gpu'] and ex['generation_cpu_threads']==4
                 and ex['original_unit']==result['historical_unit']
                 and ex['selection_sha256']==result['selection_sha256']==(None if split=='search' else done['selection_sha256']),
                 'Changed dev execution or physical candidate')
    historical = spec['historical'][split]
    sources = {Path(p).name: (plot.ROOT/p,h) for p,h in historical.items()}
    plot.require(set(sources)=={'features.npz','real.npz','config.json','manifest.json','fid.json','samples.jsonl'}
                 and all(plot.digest(p)==h for p,h in sources.values()),'Changed historical official source')
    old_path, old_hash = sources['features.npz']
    old, old_meta = read_bank(plot,old_path,old_hash,ids)
    ref_path, ref_hash = sources['real.npz']
    old_ref, ref_meta = read_bank(plot,ref_path,ref_hash,ids)
    donor = result['historical_unit']
    old_score = plot.read(sources['fid.json'][0])
    plot.require(donor['feature_sha256']==old_hash==old_score['features_sha256'] and donor['reference_sha256']==ref_hash==old_score['ref_features_sha256']
                 and donor['fid']==old_score['fid'] and donor['stage']==split and donor['rows_sha256']==row_hash(rows)
                 and old_meta['config_sha256']==sources['config.json'][1] and ref_meta['source']=='real MJHQ'
                 and all(old_meta.get(k)==v==ref_meta.get(k) for k,v in spec['scorer'].items()),
                 'Different historical images, scorer or state')
    banks, hashes = {},result['feature_sha256']
    plot.require(set(hashes)=={'reference',*arms,'unit'} and set(result['scores'])=={*arms,'unit'},'Incomplete dyadic feature set')
    for arm in ['reference',*arms]:
        x, meta = read_bank(plot,folder/'features'/(arm+'.npz'),hashes[arm],ids)
        plot.require(meta['arm']==arm and meta['run']==run and meta['ordered_image_receipts_sha256']==result['ordered_receipts_sha256']
                     and all(meta.get(k)==v for k,v in spec['scorer'].items()),'Different dyadic feature origin')
        if arm=='reference':
            plot.require(np.array_equal(old_ref,x) and meta['image_hashes']==ref_meta['image_hashes']
                         and objhash(meta['image_hashes'])==proof['reference_images_sha256'],'Historical and fresh references differ')
        banks[arm]=x
    if split=='search':
        plot.require(hashes['unit']==old_hash,'Historical search unit was replaced')
        banks['unit']=old
    real = hashes['reference'],banks['reference']
    for arm in result['scores']:
        verify_values(result['scores'][arm]['fid'], metrics.fid((hashes[arm],banks[arm]),real))
    verify_values(donor['fid'],metrics.fid((old_hash,old),real))
    return rows,folder,banks,old


def collect(plot, metrics, points, intervals, pending):
    root = plot.RESULTS/'flux_dev/text_ff_dyadic_fid_v1'
    protocol, seal, marker = root/'protocol.json',root/'verified.sha256',root/'completion.json'
    if not seal.exists():
        if protocol.exists():
            pending.append(dict(model=MODEL,study=root.name,missing=[plot.rel(seal)]))
        return None
    import flux_dev_dyadic_fid as study
    sha = plot.digest(marker)
    plot.require(seal.read_text()==f'{sha}  {plot.rel(marker)}\n','Invalid dyadic completion stamp')
    spec,done = plot.read(protocol),plot.read(marker)
    selection,impl = root/'selection.json',root/'implementation.json'
    fit,implementation = plot.read(selection),plot.read(impl)
    winner = study.choose(fit['scores'])
    arms = list(study.states.ARMS)
    plot.require(done['protocol_sha256']==implementation['protocol_sha256']==plot.digest(protocol)
                 and done['selection_sha256']==plot.digest(selection) and done['implementation_sha256']==plot.digest(impl)
                 and done['winner']==fit['winner']==winner and done['physical_sha256']==spec['physical'][winner]
                 and spec['physical']==implementation['physical'] and len(set(spec['physical'].values()))==len(arms)
                 and spec['arm_order']==arms and spec['powers']==study.states.POWERS and spec['layers']==study.LAYERS
                 and (spec['model'],spec['steps'],spec['guidance'],spec['batch_size'],spec['resolution'],spec['precision'])
                     ==('FLUX.1-dev',50,3.5,1,1024,'nvfp4')
                 and (done['fit_reused_images'],done['fit_new_images'])==(128,256) and fit['inherited_roles']==['unit']
                 and fit['same_generation_session_as_unit'] is False,'Changed frozen dyadic selection')
    search,fit_folder,_,_ = read_stage(plot,metrics,root,'search',spec,fit,arms[1:],done)
    report = dict(status=done['status'],winner=winner,n=done['n'],advance=done['advance'],source=plot.rel(marker),sha256=sha,
                  selection_source=plot.rel(selection),selection_sha256=done['selection_sha256'],protocol_sha256=done['protocol_sha256'],
                  implementation_sha256=done['implementation_sha256'],physical=spec['physical'],powers=spec['powers'],
                  historical_sources=spec['historical'],cohorts=spec['cohorts'],
                  search_fids={a:fit['scores'][a]['fid'] for a in arms},search_features=fit['feature_sha256'],
                  search_historical_unit=fit['historical_unit']['feature_sha256'],search_fresh_roles=fit['fresh_roles'],
                  search_execution=plot.rel(fit_folder/'execution.json'),search_execution_sha256=fit['run'])
    if winner=='unit':
        plot.require((done['status'],done['advance'],done['n'],done['new_quality_images'],done['new_timing_calls'])==
                     ('closed_unit',False,0,0,0) and not any((root/k).exists() for k in ('confirm256','confirmation.json','adapter')),
                     'Unexpected independent measurements after a unit selection')
        return report
    score = root/'confirmation.json'
    val = plot.read(score)
    deployed = ['unit',winner]
    rows,folder,banks,old = read_stage(plot,metrics,root,'confirm',spec,val,deployed,done)
    disjoint(search,rows)
    clock_path = folder/'latency.json'
    clock = plot.read(clock_path)
    plot.require((done['status'],done['n'],done['new_quality_images'],done['new_timing_calls'])==('measured',256,512,26)
                 and done['confirmation_sha256']==plot.digest(score) and val['selected']==winner and val['same_generation_session_as_unit'] is True
                 and done['latency_sha256']==val['latency_sha256']==plot.digest(clock_path)
                 and clock['median_seconds']==val['median_seconds'] and val['advance']==done['advance']==study.promote(winner,val['scores'],val['median_seconds'])
                 and plot.read(fit_folder/'execution.json')['fixed']==plot.read(folder/'execution.json')['fixed'],
                 'Changed dyadic confirmation, gate or paired clock')
    timed=search[:13]
    plot.require(row_hash(timed)==spec['timing']['rows_sha256'],'Changed timing prompts')
    validate_timing(clock,deployed,timed,val['run'],timing_order(timed,deployed))
    labels=study.floor.stratify(rows)
    plot.require(labels.tolist()==spec['uncertainty']['indices'],'Changed paired deletion groups')
    hashes=val['feature_sha256']
    for name,a,b,x,y,control_hash in [
            ('selected_minus_unit',winner,'unit',banks[winner],banks['unit'],hashes['unit']),
            ('repeat_fresh_minus_historical','unit','historical_unit',banks['unit'],old,val['historical_unit']['feature_sha256'])]:
        key='/'.join(('dev-dyadic-pair',done['implementation_sha256'],hashes[a],control_hash,hashes['reference'],objhash(labels.tolist())))
        if key not in metrics.values:
            metrics.values[key]=study.floor.contrast(x,y,banks['reference'],labels)
        observed=metrics.values[key]
        verify_values(val[name],observed)
        report[name]=dict(candidate=a,baseline=b,**observed)
    primary=report['selected_minus_unit']
    intervals.append(dict(model=MODEL,protocol=PANEL,contrast='selected_minus_unit',primary=True,candidate=winner,baseline='unit',
                          difference=primary['full']['difference'],approximate_t95=primary['approximate_t95'],groups=8,
                          group_hash=primary['group_indices_sha256'],source=plot.rel(score),source_sha256=done['confirmation_sha256']))
    cohort=spec['cohorts']['confirm']
    for arm in deployed:
        feature=folder/'features'/(arm+'.npz')
        roles=['unit' if arm=='unit' else 'selected']
        label='Official NVFP4 (fresh)' if arm=='unit' else f"FF2 scale × 2^{spec['powers'][arm]}"
        params=dict(physical=spec['physical'][arm],layers=spec['layers'],power=spec['powers'][arm],winner=winner,
                    reference_path=plot.rel(folder/'features/reference.npz'),reference_sha256=hashes['reference'],search_fids=report['search_fids'])
        point=plot.Arm(feature,hashes[arm],val['scores'][arm]['fid'],dict(samples=clock['samples'][arm],median_seconds=val['median_seconds'][arm]),
                       params,roles,arm,label,'official' if arm=='unit' else 'gain')
        row=plot.development_row(MODEL,PANEL,point,256,[r['id'] for r in rows],cohort['manifest_sha256'],50,score,clock_path,selection)
        points.append(dict(row,feature_path=plot.rel(feature),feature_sha256=hashes[arm],state_sha256=spec['physical'][arm],
                           checkpoint_sha256=spec['checkpoint_sha256'],encoder_sha256=spec['encoder_sha256']))
    report.update(confirmation_source=plot.rel(score),confirmation_sha256=done['confirmation_sha256'],
                  timing_source=plot.rel(clock_path),timing_sha256=done['latency_sha256'],seconds=val['median_seconds'],
                  confirm_fids={a:val['scores'][a]['fid'] for a in deployed},feature_sha256=hashes,
                  historical_confirm_fid=val['historical_unit']['fid'],historical_confirm_features=val['historical_unit']['feature_sha256'])
    return report


def markdown(report):
    if report is None:
        return []
    winner = report['winner']
    scores = ', '.join(f"{a} {v:.4f}" for a,v in report['search_fids'].items())
    select = '../../' + report['selection_source'].removeprefix('results/')
    source = '../../' + report['source'].removeprefix('results/')
    lines = [f"FLUX.1-dev two-block compensated-scale FID128 selected {winner}. Raw search scores were {scores}. "
             f"The official unit images came from the registered earlier run. The two new candidates shared a generation session. "
             f"[Search selection]({select})", '']
    if report['status']=='closed_unit':
        lines.extend([f"The unit choice closed the study with zero independent FID256 images and zero timing calls. "
                      f"[Decision]({source})", ''])
        return lines
    primary = report['selected_minus_unit']
    delta = primary['full']['difference']
    lo,hi = primary['approximate_t95']
    repeat = report['repeat_fresh_minus_historical']
    rlo,rhi = repeat['approximate_t95']
    lines += [f"On 256 disjoint prompts, {winner} achieved {report['confirm_fids'][winner]:.4f} FID at "
              f"{report['seconds'][winner]:.4f} s/image and the fresh official unit achieved {report['confirm_fids']['unit']:.4f} "
              f"FID at {report['seconds']['unit']:.4f} s/image. Selected minus fresh unit was {delta:+.4f} "
              f"(paired approximate 95% interval [{lo:+.4f}, {hi:+.4f}]). The fresh official unit minus its historical "
              f"realization was {repeat['full']['difference']:+.4f} [{rlo:+.4f}, {rhi:+.4f}]. Both latency medians use "
              f"ten synchronized calls per arm in the fresh session. [Verified decision]({source})", '']
    return lines
