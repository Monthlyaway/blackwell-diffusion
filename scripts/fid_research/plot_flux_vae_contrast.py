"""Publish the held-out FLUX decoder intervention and its matched full-BF16 control."""
from pathlib import Path

PANEL = 'flux_vae_contrast256'
TITLE = 'FLUX.1-schnell · physical VAE output convolution'
STUDY = 'vae_contrast_fid_v1'
PROTOCOL = '0ec13c5443461b7eb7ee5657dbbc48c10237dfc4cbab2d0141acea28dd56f18b'
DISPLAY = {'native_stock':('NVFP4 · stock decoder','svd'), 'native_selected':('NVFP4 · FID-selected decoder','gain'),
           'bf16_stock':('BF16 · stock decoder','bf16'), 'bf16_selected':('BF16 · FID-selected decoder','stable')}


def verified_quality(plot, rt, score, spec, choice):
    study = rt.study
    root = study.OUT
    for stage in ('fit','holdout'):
        manifest = study.PANELS[stage]
        plot.require(spec['sources'][plot.rel(manifest)]==plot.digest(manifest) and (root/stage/'sources.json').is_file(),
                     'Different VAE fit or holdout panel or missing generated-image sources')
        # Rebuild the existing immutable image index from physical row receipts, embeddings,
        # device sessions, the installed endpoint and the canonical PNG locations.
        rt.collect_sources(stage)
    expected, fit_rows, fit_refs = score.fit_result(study,PROTOCOL)
    select = root/'selection.json'
    score.store_result(select,expected)
    hold = study.rows('holdout')
    data,receipts,refs = score.archive(study,'holdout',PROTOCOL,hold,plot.digest(select))
    ids = [r['id'] for r in hold]
    plot.require(len(ids)==len(set(ids))==256 and set(ids).isdisjoint(r['id'] for r in fit_rows)
                 and set(refs).isdisjoint(fit_refs),'VAE quality panel overlaps fit or repeats a prompt')
    real = data.pop('real')
    stats = score.factorial(data,real)
    # Compare all scores, eight shared group deletions and the interaction at the producer's tolerance.
    score.store_result(root/'holdout_fid.json',dict(protocol=PROTOCOL,selection=plot.digest(select),
                       winner=choice['winner'],alpha=choice['alpha'],physical=choice['physical'],
                       n=len(ids),ids=ids,holdout=receipts,**stats))
    return ids, stats, plot.read(root/'holdout/banks.json')['arm_files']


def clocks(plot, rt, spec, end):
    root = rt.study.OUT
    winner = end['winner']
    times = {}
    for precision in ('native','bf16'):
        path = root/'clock'/precision/'timing.json'
        plot.require(end['clock_sha256'][precision]==plot.digest(path),'Different VAE clock receipt')
        medians = rt.validate_clock(precision,spec,winner)
        plot.require(end['seconds'][precision]==medians,'Different VAE clock medians')
        rec = plot.read(path)
        for role,endpoint in [('stock','stock'),('selected',winner)]:
            raw = rec['measured'][endpoint]
            samples = plot.read(plot.ROOT/raw['path'])['events'][3:]
            times[precision+'_'+role] = (path,dict(median_seconds=medians[endpoint],samples=samples),raw)
    return times


def collect(plot, points, intervals):
    root = plot.RESULTS/'flux'/STUDY
    end_path = root/'completion.json'
    if not end_path.is_file():
        return
    end = plot.read(end_path)
    select = root/'selection.json'
    choice = plot.read(select)
    winner = choice['winner']
    protocol = root/'protocol.json'
    spec = plot.read(protocol)
    plot.require(end['protocol']==choice['protocol']==plot.digest(protocol)==PROTOCOL and end['selection']==plot.digest(select)
                 and end['winner']==winner and end['alpha']==choice['alpha']==spec['alpha'][winner]
                 and choice['physical']==spec['physics'][winner]['identity'],'Different frozen VAE decoder selection')
    if winner=='stock':
        plot.require(end==dict(protocol=PROTOCOL,selection=plot.digest(select),winner='stock',alpha=0,
                               new_holdout_images=0,latency=None),'Unexpected stock-closure receipt')
        return

    import flux_vae_contrast_runtime as rt
    import flux_vae_contrast_score as score
    holdout = root/'holdout_fid.json'
    plot.require(root==rt.study.OUT and winner in ('teacher','real') and end['status']=='measured' and end['n']==256
                 and end['holdout_fid']==plot.digest(holdout) and set(end['clock_sha256'])==set(end['seconds'])=={'native','bf16'},
                 'Incomplete VAE quality/clock evidence')
    for name in ('stock',winner):
        endpoint = spec['physics'][name]
        plot.require(plot.digest(plot.ROOT/endpoint['path'])==endpoint['file_sha256'],'VAE endpoint bytes changed')
    for module in (rt,rt.study,score,rt.study.physical):
        path = Path(module.__file__)
        plot.require(plot.digest(path)==spec['sources'][plot.rel(path)],'Changed VAE rendering or scoring source')
    photometry = root.parent/'photometric_repeat_v1/pixels.json'
    photometry_sha = spec['sources'][plot.rel(photometry)]
    plot.require(plot.digest(photometry)==photometry_sha,'Changed paired photometry behind the decoder direction')
    ids,stats,hashes = verified_quality(plot,rt,score,spec,choice)
    times = clocks(plot,rt,spec,end)
    manifest = rt.study.PANELS['holdout']
    ref = root/'holdout/features/real.npz'
    new_points,new_intervals = [],[]
    for name,(label,style) in DISPLAY.items():
        precision,role = name.split('_')
        endpoint = 'stock' if role=='stock' else winner
        state = spec['physics'][endpoint]
        path,observations,raw = times[name]
        features = root/'holdout/features'/(name+'.npz')
        params = dict(denoiser=precision,decoder=endpoint,decoder_path=state['path'],decoder_sha256=state['file_sha256'],
                      reference_path=plot.rel(ref),reference_sha256=hashes['real'],
                      clock_events=raw['path'],clock_events_sha256=raw['sha256'],selection=winner)
        arm = plot.Arm(features,hashes[name],stats['scores'][name],observations,params,[name],name,label,style)
        row = plot.development_row('flux',PANEL,arm,len(ids),ids,plot.digest(manifest),4,holdout,path,select)
        new_points.append(dict(row,feature_path=plot.rel(features),feature_sha256=hashes[name]))
    for key,record in stats['contrasts'].items():
        a,b = (('native decoder effect','BF16 decoder effect') if key=='interaction' else (key+'_selected',key+'_stock'))
        new_intervals.append(dict(model='flux',protocol=PANEL,contrast=key,primary=key=='interaction',candidate=a,baseline=b,
                                  groups=8,seed=stats['seed'],difference=record['delta'],approximate_t95=record['t95'],
                                  source=plot.rel(holdout),source_sha256=end['holdout_fid']))
    points.extend(new_points)
    intervals.extend(new_intervals)
    return dict(selection=plot.rel(select),selection_sha256=end['selection'],winner=winner,alpha=choice['alpha'],
                fit_prompts=choice['n'],fit_real_reference_count=choice['primary_real_n'],
                holdout_source=plot.rel(holdout),holdout_sha256=end['holdout_fid'],score=stats['scores'],
                completion_source=plot.rel(end_path),completion_sha256=plot.digest(end_path),contrasts=stats['contrasts'],
                clocks={p:plot.rel(root/'clock'/p/'timing.json') for p in end['clock_sha256']},clock_sha256=end['clock_sha256'],seconds=end['seconds'],
                design_photometry=plot.rel(photometry),design_photometry_sha256=photometry_sha,
                design_native_repeats=['unit1','unit2'],holdout_generations_per_prompt_per_arm=1)
