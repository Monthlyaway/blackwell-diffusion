"""Fit a terminal native velocity blend by the mixed-prompt anchored image FD."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from compare_flux_supervisors import read_feature
from pixart_poll_winner import store_result
from search_fid_features import fid_terms
from second_order_transport_public import checked_bank
import sana_terminal_blend_local as local
import sana_terminal_blend_render as render
from sana_terminal_blend_register import CAPTURE, GRID, OUT, ROOT, SOURCE, read, register, require, sha


def bind():
    design = register()
    upstream = read(SOURCE/'design.json')
    require(upstream['cpu'] == torch.backends.cpu.get_cpu_capability() and upstream['torch'] == torch.__version__
            and upstream['threads'] == torch.get_num_threads() == design['cpu_threads'] and all(sha(ROOT/path)==value
                for path,value in upstream['software'].items()), 'Changed source renderer or execution backend')
    scorer = read(SOURCE/'scoring_inputs.json')
    require(all(sha(ROOT/path)==value for path,value in scorer['source_sha256'].items()), 'Changed anchored FD implementation')
    files = [Path(__file__),Path(render.__file__),Path(local.__file__),Path(checked_bank.__code__.co_filename)]
    spec = dict(design_sha256=sha(OUT/'design.json'), sources={str(p.relative_to(ROOT)):sha(p) for p in files})
    require((OUT/'implementation.json').exists() or not any((OUT/n).exists() for n in ('fit.json','local_fit.json','result.json')),
            'Missing pre-query implementation')
    render.source.freeze(OUT/'implementation.json',spec)
    return design


def reference_banks():
    info = read(SOURCE/'scoring_inputs.json')
    rows = read(ROOT/info['anchor_manifest'])
    path = ROOT/info['anchor_features']
    study = path.parents[2]
    report = read(study/'confirmation.json')
    require(sha(study/'verified.sha256') == info['anchor_verification_sha256'] and
            (study/'verified.sha256').read_text().split() == [sha(study/'completion.json'),str((study/'completion.json').relative_to(ROOT))]
            and read(study/'completion.json')['confirmation_sha256'] == sha(study/'confirmation.json')
            and len(rows) == report['n'] == 400 and report['physical']['public_nvfp4'] == read(SOURCE/'design.json')['captured_native']
            and report['manifest_sha256'] == sha(ROOT/info['anchor_manifest']) and sha(path) == info['anchor_features_sha256']
            and info['anchor_run'] == report['ordinary']['run'] == sha(study/'execution.json'), 'Different native MJHQ anchor')
    anchor = checked_bank(study/'ordinary',rows,'public_nvfp4',report['ordinary'],info['anchor_provenance'],np.arange(len(rows)))
    directory = ROOT/'results/fid_protocol/real_fit2500'
    rows, marker = read(directory/'manifest.json'), read(directory/'real_fit2500.json')
    source = read(directory/'protocol.json')
    require(len(rows) == marker['count'] == 2500 and sha(directory/'manifest.json') == source['manifest_sha256']
            and sha(directory/'protocol.json') == marker['source']['protocol_sha256'] and
            marker['sha256'] == info['real_fit_sha256'] and source['scoring'] == info['reference_provenance']
            and all(not any(v.values()) for v in info['overlap'].values()), 'Changed disjoint fitting references')
    real,_ = read_feature(ROOT/info['real_fit_features'],rows,marker['sha256'],marker['source']|source['scoring'])
    return anchor, real


def load_split(design,split):
    binding = read(CAPTURE/'fit/binding.json')
    lookup = {r['id']:r for r in read(ROOT/'artifacts/data/calibration.json')}
    all_ids = design['fit'] + design['heldout']
    rows = []
    for key in design[split]:
        row,i = lookup[key],all_ids.index(key)
        require(row['source'] == 'qdiff-coco' and 'reference_image' not in row, 'Different calibration corpus')
        rows.append((i,row,render.captured(row,i,binding)))
    return rows


def run_scores(rows,run,coefs,renderer,anchor,real,split):
    data = [renderer.row(row,i,fields,run,list(coefs.values())) for i,row,fields in rows]
    values = {}
    for key,a in coefs.items():
        x = np.stack([v[a][0] for v in data])
        values[key] = fid_terms(np.concatenate([anchor,x]),real)
    control = 'stock' if run == 'native' else 'repeat'
    archived = read(SOURCE/'scoring.json')['cohorts'][split]['mixed_fid']['fid'][control]
    drift = max(abs(archived[k]-v) for k,v in values['stock'].items())
    require(drift < 1e-9,'Freshly scored control differs from the prior identical-cohort anchored image FD')
    evidence = {k:[record[a][1] for record in data] for k,a in coefs.items()}
    return dict(fd={key:v['fid'] for key,v in values.items()}, terms=values, archived_control_max_abs_change=drift,
                minus_stock={k:v['fid']-values['stock']['fid'] for k,v in values.items()},rows=evidence)


def mechanism(rows):
    return [local.row_stats(data,render.source.guided) for _,_,data in rows]


def fit(design,anchor,real,renderer):
    rows = load_split(design,'fit')
    records = mechanism(rows)
    coefs = local.fit(records)
    basic = {'stock':0., **coefs}
    summary = local.evaluate(records,basic)
    local_fit = dict(design=sha(OUT/'design.json'),implementation=sha(OUT/'implementation.json'),fit_ids=design['fit'],coefficients=coefs,
                     unconstrained=local.fit(records,bounded=False),local=summary,per_prompt_moments=dict(zip(design['fit'],records,strict=True)))
    store_result(OUT/'local_fit.json',local_fit)
    grid = {'stock' if a==0 else f'grid_{a:g}':a for a in GRID}
    scored = run_scores(rows,'native',grid|{'local_mse':coefs['mse']},renderer,anchor,real,'fit')
    selected = min(grid,key=scored['fd'].__getitem__)
    result = dict(design=sha(OUT/'design.json'),implementation=sha(OUT/'implementation.json'),local_fit=sha(OUT/'local_fit.json'),
                  fit_ids=design['fit'], grid=grid, selection=selected, image_coefficient=grid[selected],
                  fit=scored,coefficients={'stock':0.,'image_fd':grid[selected],'local_mse':coefs['mse'],'repeat':coefs['repeat']},
                  fit_local=local.evaluate(records,{'image_fd':grid[selected],**basic}))
    store_result(OUT/'fit.json',result)
    return read(OUT/'fit.json')


def evaluate(design,chosen,anchor,real,renderer):
    require(chosen['design']==sha(OUT/'design.json') and chosen['implementation']==sha(OUT/'implementation.json')
            and chosen['local_fit']==sha(OUT/'local_fit.json') and chosen['fit_ids']==design['fit'], 'Unbound fit choice')
    grid, image = chosen['grid'], chosen['selection']
    require(chosen['image_coefficient'] == grid[image] and image == min(grid,key=chosen['fit']['fd'].__getitem__)
            and chosen['coefficients']['local_mse'] == read(OUT/'local_fit.json')['coefficients']['mse'], 'Changed frozen choice')
    rows = load_split(design,'heldout')
    coefs = chosen['coefficients']
    records = mechanism(rows)
    image_coefs = {k:coefs[k] for k in ('stock','image_fd','local_mse')}
    scores = {run:run_scores(rows,run,image_coefs,renderer,anchor,real,'heldout') for run in local.RUNS}
    shifts = {k:scores['native_repeat']['fd'][k]-scores['native']['fd'][k] for k in image_coefs}
    result = dict(design=sha(OUT/'design.json'),fit=sha(OUT/'fit.json'),heldout_ids=design['heldout'],coefficients=coefs,
                  image_rows_per_run=len(rows),anchor=400,training_references=len(real),image=scores,repeat_minus_first_fd=shifts,
                  local=local.evaluate(records,coefs),per_prompt={key:local.evaluate([r],coefs) for key,r in zip(design['heldout'],records,strict=True)})
    store_result(OUT/'result.json',result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','fit','evaluate','verify','run'))
    stage = parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with (OUT/'.blend.lock').open('a') as lock, torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        design = bind()
        if stage == 'register':
            return
        anchor,real = reference_banks()
        renderer = render.Renderer()
        if stage == 'verify':
            require((OUT/'result.json').exists(), 'Missing experiment result')
        chosen = read(OUT/'fit.json') if stage == 'evaluate' else fit(design,anchor,real,renderer)
        if stage != 'fit':
            evaluate(design,chosen,anchor,real,renderer)


if __name__ == '__main__':
    main()
