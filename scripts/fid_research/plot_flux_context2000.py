"""Expose only freshly rendered deployment measurements for the schnell T5 verification panel."""
import csv
from pathlib import Path

from verify_deployment_table import lookup, verify

PANEL = 'flux_context2000'
TITLE = 'FLUX.1-schnell · native prompt-conditioned gain on 2,000 verification images'
DISPLAY = dict(unit=('Custom SVD32','svd'), challenger=('Fixed FF ×1.0625','local'),
               adaptive=('T5-selected FF gain','gain'), official=('Official NVFP4','official'))


def collect(plot, points, intervals):
    root = plot.RESULTS/'flux/context_gain_confirm2000_v1'
    marker = root/'verified.sha256'
    if not marker.is_file():
        return
    sealed = {}
    for line in marker.read_text().splitlines():
        checksum, name = line.split('  ',1)
        plot.require(name not in sealed and Path(name).name==name and plot.digest(root/name)==checksum,
                     'Different verified schnell comparison file')
        sealed[name] = checksum
    necessary = {'outcome.json','routes.json','native_generation.json','extraction.json','intent.json',
                 'native_timing.json','deployment_sources.csv','native_verified.json','implementation.json'}
    plot.require(necessary <= set(sealed), 'Incomplete T5 deployment verification')
    receipt = plot.read(root/'outcome.json')
    manifest = plot.RESULTS/'fid_protocol/verification2000.json'
    selection = plot.RESULTS/'reports/flux_context_gain_fid_v1/selection.json'
    quality = root/'outcome.json'
    ids = [r['id'] for r in plot.read(manifest)]
    with (root/'deployment_sources.csv').open(newline='') as handle:
        table = list(csv.DictReader(handle))
    plot.require(len(table)==len(DISPLAY) and {r['method'] for r in table}==set(DISPLAY)
                 and len(ids)==len(set(ids))==receipt['n']==receipt['new_native_images']==2000
                 and receipt['timing']==sealed['native_timing.json']
                 and receipt['native_generation']==sealed['native_generation.json']
                 and receipt['extraction']==sealed['extraction.json']
                 and plot.read(root/'routes.json')['selection']==plot.digest(selection),
                 'Different physical deployment panel')
    stats = receipt['statistics']
    fixed = {r['method']:r for r in table}
    for name,(label,style) in DISPLAY.items():
        row = fixed[name]
        clock = (plot.RESULTS/'flux/prospective_supervisors_v1/latency.json'
                 if name=='official' else root/'native_timing.json')
        gen = receipt['sources'][name]
        real = receipt['sources']['reference']
        plot.require(row['protocol']=='MJHQ2000_native_1024_4step_T5' and int(row['count'])==2000
                     and row['model']=='flux' and int(row['calls'])==10 and row['manifest']==plot.rel(manifest)
                     and row['score_source']==plot.rel(quality) and row['score_sha256']==sealed['outcome.json']
                     and row['fid_key']=='statistics/scores/'+name and row['timing_source']==plot.rel(clock)
                     and row['samples_key']==('measurements/official/baseline/samples' if name=='official' else 'samples/'+name)
                     and (row['generated'],row['generated_sha256'])==(gen['path'],gen['sha256'])
                     and (row['reference'],row['reference_sha256'])==(real['path'],real['sha256']),
                     'Wrong endpoint table or timing session')
        fid, seconds = verify(row)
        samples = lookup(plot.read(clock), row['samples_key'])
        params = dict(checkpoint='official' if name=='official' else 'custom SVD rank 32',
                      fresh_dynamic=name=='adaptive', high_gain_count=receipt['high_gain_count'] if name=='adaptive' else None,
                      native_fused_groups=304)
        arm = plot.Arm(plot.ROOT/row['generated'],gen['sha256'],fid,dict(samples=samples,median_seconds=seconds),
                       params,[name],name,label,style)
        measured = plot.development_row('flux',PANEL,arm,2000,ids,row['manifest_sha256'],4,quality,clock,selection)
        points.append(dict(measured,feature_path=gen['path'],feature_sha256=gen['sha256'],
                           common_timing_session='T2' if name=='official' else 'T1',source_protocol=PANEL))
    for name in ('challenger','unit','official'):
        key = 'adaptive_minus_'+name
        report = stats['paired'][key]
        plot.require(abs(stats['scores']['adaptive']-stats['scores'][name]-report['delta'])<1e-7,
                     'Wrong T5 FID contrast')
        intervals.append(dict(model='flux', protocol=PANEL, contrast=key, candidate='adaptive', baseline=name,
                              difference=report['delta'], approximate_t95=report['approximate_t95'],groups=10,
                              seed=stats['group_seed'], source=plot.rel(quality), source_sha256=sealed['outcome.json']))
