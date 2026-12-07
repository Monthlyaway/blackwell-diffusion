"""Read the verified 256-image public Lite comparison from its physical deployment sources."""
import csv
from pathlib import Path

from verify_deployment_table import verify

PANEL='flux_public_lite256'
TITLE='FLUX.1-schnell · original and Lite runtimes with matched BF16 text'
DISPLAY={'official':('lite_original_clock','Official (new clock)','official'),
         'lite':('public_lite','Nunchaku Lite','other')}


def collect(plot,points,intervals):
    root=plot.RESULTS/'flux/nunchaku_lite_public_v1'
    marker=root/'verified.sha256'
    if not marker.is_file():
        return
    sealed={}
    for line in marker.read_text().splitlines():
        checksum,name=line.split('  ',1)
        plot.require(Path(name).name==name and name not in sealed and plot.digest(root/name)==checksum,
                     'Invalid public Lite completion checksum')
        sealed[name]=checksum
    expected={'intent.json','environment.json','official_source.json','quality_design.json','clock_design.json',
              'extraction.json','comparison.json','deployment_sources.csv','README.md'}
    plot.require(set(sealed)==expected,'Incomplete Lite verification')
    result=plot.read(root/'comparison.json')
    with (root/'deployment_sources.csv').open(newline='') as f:
        table=list(csv.DictReader(f))
    plot.require(len(table)==2 and {r['method'] for r in table}==set(DISPLAY) and result['n']==256
                 and result['protocol']==sealed['intent.json'] and result['environment']==sealed['environment.json']
                 and result['extraction']==sealed['extraction.json'],'Changed Lite sources')
    additions=[]
    for row in table:
        name=row['method']
        method,label,style=DISPLAY[name]
        clock=root/name/'latency.json'
        score=root/'comparison.json'
        manifest=plot.ROOT/row['manifest']
        original=plot.ROOT/'artifacts/data/search_confirm256.json'
        real=result['sources']['reference']
        gen=result['sources'][name]
        plot.require(row['protocol']=='schnell_public_lite256_cached_bf16' and row['model']=='flux'
                     and (int(row['count']),int(row['steps']),int(row['resolution']),int(row['calls']))==(256,4,1024,10)
                     and row['manifest_sha256']==plot.digest(manifest)==plot.digest(original)
                     and row['score_source']==plot.rel(score) and row['score_sha256']==sealed['comparison.json']
                     and row['fid_key']=='image_fid/'+name and row['samples_key']=='samples'
                     and row['timing_source']==plot.rel(clock) and row['timing_sha256']==plot.digest(clock)
                     and (row['generated'],row['generated_sha256'])==(gen['path'],gen['sha256'])
                     and (row['reference'],row['reference_sha256'])==(real['path'],real['sha256']),
                     'Wrong Lite panel, source bank, or clock')
        fid,seconds=verify(row)
        ids=[r['id'] for r in plot.read(manifest)]
        arm=plot.Arm(plot.ROOT/gen['path'],gen['sha256'],fid,
                     dict(samples=plot.read(clock)['samples'],median_seconds=seconds),
                     dict(runtime=name,shared_bf16_text=True,independent_clock=True),[name],method,label,style)
        point=plot.development_row('flux',PANEL,arm,256,ids,row['manifest_sha256'],4,score,clock,root/'intent.json')
        additions.append(dict(point,feature_path=gen['path'],feature_sha256=gen['sha256'],source_protocol=PANEL))
    plot.require(len({r['timing_sha256'] for r in additions})==2,'Two software stacks need distinct clocks')
    difference=result['statistics']['paired']
    delta=difference['full']['difference']
    plot.require(abs(result['image_fid']['lite']-result['image_fid']['official']-delta)<1e-7,'Wrong Lite contrast')
    points.extend(additions)
    intervals.append(dict(model='flux',protocol=PANEL,contrast='lite_minus_original',candidate='public_lite',
                          baseline='lite_original_clock',difference=delta,approximate_t95=difference['approximate_t95'],
                          groups=difference['groups'],seed=difference['seed'],source=plot.rel(root/'comparison.json'),
                          source_sha256=sealed['comparison.json']))


def include_on_confirmation(panel,rows):
    extra=[r for r in rows if r['model']=='flux' and r['protocol']==PANEL]
    if not extra:
        return panel
    original=[r for r in panel if r['method']=='official']
    clocks=[r for r in extra if r['method']=='lite_original_clock']
    if len(original)!=1 or len(clocks)!=1:
        raise ValueError('Missing or duplicated original schnell clock')
    official,repeated=original[0],clocks[0]
    signature=('count','steps','resolution','quality_manifest_sha256','ids_sha256')
    if (len(extra)!=2 or {r['method'] for r in extra}!={v[0] for v in DISPLAY.values()}
            or any(any(r[k]!=official[k] for k in signature) for r in extra)
            or abs(official['fid']-repeated['fid'])>1e-7):
        raise ValueError('New 256-image Lite rows differ from the historic native panel')
    return panel+extra
