"""Register, select and evaluate one SANA FID-supervised native checkpoint on fresh MJHQ5000."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import gc
import math
from pathlib import Path

import numpy as np
import torch

from blackwell_quant.evaluation import ImageEvaluator, load_manifest
from blackwell_quant.runtime import ROOT, embedding_provenance, encode_manifest, encoder_cache_key, load_pipeline
from fit_stable_search import BASE, SOURCES, contents_hash, evaluate, ieee_scoring, make_plan, measure, tag
from flux_final5000 import final_rows
from paired_fid_sensitivity import paired_sensitivity
from promote_pixart import complete_references
from sana_radius_holdout import I3, PARENT, PROTOCOL, OUT as RADIUS, read, stable_arms, validate_time
from sana_radius_supervisor import OUT as SEARCH, picture_features
from search_fid_features import digest
from search_flux_gains import exclusive, save
from search_gains import Experiment

OUT = ROOT/'results/sana/frozen_supervisor_final5000_v1'
BF_SOURCE = SOURCES['svd'].parent/'bf16/config.json'
ORDER = ['query_FID','anchored_KID_U','radius_corrected_FID','native','deterministic']
CONTROLS = ['svd','i3','bf16']
SPLIT = 'final5000'
SEED = 20261207


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def prepare():
    rows = final_rows()
    parent = read(PARENT/'design.json')
    radius = read(RADIUS/'protocol.json')
    bf = read(BF_SOURCE)
    require(make_plan(parent['data'])==parent and radius['parent_design_sha256']==digest(PARENT/'design.json') and
            radius['source_configurations']==parent['sources'] and radius['selection_sha256']==digest(SEARCH/'selection.json'),
            'SANA source, scorer, checkpoint or software changed')
    require(bf['execution_kind']=='bf16' and bf['model']=='sana' and bf['state_dir'] is None and
            bf['encoder_provenance']==embedding_provenance('sana') and bf['resolution']==1024 and bf['denoising_steps']==20 and
            all(digest(ROOT/'src/blackwell_quant'/k)==v for k,v in bf['runtime_sha256'].items()), 'Invalid BF16 control')
    spec = dict(n=len(rows), resolution=1024, steps=20, guidance=4.5, batch=1, model='SANA-1.6B', hardware=parent['hardware'],
        panel_sha256=digest(PROTOCOL/'final5000.json'), ordered_rows_sha256=contents_hash(rows),
        data_registry_sha256=digest(PROTOCOL/'protocol.json'), real_archive_sha256=parent['data']['archive_sha256'],
        holdout_manifest_sha256=radius['verification_sha256'], timing_manifest_sha256=radius['timing_manifest_sha256'],
        search128_selection_sha256=digest(SEARCH/'selection.json'), search400_design_sha256=digest(PARENT/'design.json'),
        radius_protocol_sha256=digest(RADIUS/'protocol.json'), source_configurations=parent['sources'],
        bf16_source_sha256=digest(BF_SOURCE), source_assets=parent['base_model_sha256'], packages=parent['packages'],
        feature_policy=radius['feature_policy'], generation_tf32=parent['tf32_generation'],
        controls=CONTROLS, role_order=ORDER, max_latency_ratio=1.05, seed=SEED, groups=10,
        candidate_policy='Consider only frozen search128 FID, KID, and radius selectors and both previously registered search400 selectors. '
            'Evaluate every unique pair of native gains once for promotion. For duplicate roles use the first role in the fixed order, '
            'including cases where the same gain was measured twice in independent holdout runs.',
        gate='On its own 2000-image ordinary-deployment run, require FID strictly below both the unit SVD32 and the I3 output-scale native controls, '
            'and median runtime no greater than 1.05 times the SVD32 median. Rank eligible distinct configurations by FID minus the lower of their '
            'two matching control FIDs, then fixed role order. Promote one or record zero final images.',
        outcome='Fresh MJHQ5000 primary is selected minus I3 FID. Also report selected minus SVD32 and BF16 with median latency ratios. '
            'Fixed seeds, ten equal jointly deleted PCG64 groups and t(9) intervals. All arms use full 20-step batch-one native deployment or BF16 reference.',
        timing='After 3 warmups, 10 synchronized end-to-end calls on the same 13 search400 rows for every arm. SVD32 and selected gains alternate '
            'in matched prompt blocks. I3 and BF16 use the same rows in separate model loads. Cached embedding input through PIL, exclude PNG and scoring.',
        implementation={p.name:digest(p) for p in (Path(__file__),*[Path(__file__).with_name(k) for k in ('sana_radius_holdout.py',
            'fit_stable_search.py','sana_radius_supervisor.py','search_gains.py','flux_final5000.py','promote_pixart.py')],
            ROOT/'scripts/paired_fid_sensitivity.py',ROOT/'scripts/single_image_io.py',ROOT/'scripts/search_fid_features.py')})
    path = OUT/'protocol.json'
    if path.exists():
        require(read(path)['design']==spec,'Registered SANA final evaluation changed')
    else:
        require(not any((RADIUS/k).exists() for k in ('inputs_at_execution.json','confirmation.json')) and
                not any((PARENT/k).exists() for k in ('verification.json','svd/verification2000','i3/verification2000')) and
                not (OUT/'selection.json').exists(),'Register before any new SANA FID2000 scores or generations')
        save(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=spec),immutable=True)
    return rows,spec


def choose(estimates, order, limit):
    """Use the first realization of each physical arm and its own measured controls."""
    ranking = []
    by_gain = {}
    for role in order:
        row = estimates[role]
        gains = tuple(row['gains'])
        require(len(gains)==2 and np.isfinite(gains).all() and
                all(math.isfinite(row[k]) for k in ('fid','svd_fid','i3_fid','seconds','svd_seconds')) and
                min(row['svd_seconds'],row['seconds'])>0,'Invalid holdout quality or time')
        if gains in by_gain:
            by_gain[gains]['roles'].append(role)
            continue
        delta = row['fid']-min(row['svd_fid'],row['i3_fid'])
        ratio = row['seconds']/row['svd_seconds']
        entry = dict(role=role,roles=[role],**row,delta_vs_stronger=delta,latency_ratio=ratio,
                     eligible=gains!=BASE and delta<0 and ratio<=limit)
        by_gain[gains] = entry
        ranking.append(entry)
    winner = min((r for r in ranking if r['eligible']),key=lambda r:r['delta_vs_stronger'],default=None)
    return ranking, winner


def freeze(spec,timing_rows):
    r = read(RADIUS/'confirmation.json')
    v = read(PARENT/'verification.json')
    st = read(PARENT/'latency.json')
    search = read(PARENT/'selection.json')
    parent = read(PARENT/'design.json')
    reg = read(RADIUS/'protocol.json')
    _, boundary = stable_arms(parent,reg)
    fixed = read(SEARCH/'selection.json')['winners']
    rolekeys = {role:tag(gains) for role,gains in fixed.items()}
    require(r['complete'] and r['count']==v['count_per_deployed_configuration']==reg['count']==2000 and
            reg['verification_sha256']==spec['holdout_manifest_sha256'] and
            r['protocol_sha256']==spec['radius_protocol_sha256'] and
            r['roles']==reg['roles']==dict(svd=tag(BASE),i3=I3,**rolekeys) and
            v['selection_sha256']==st['selection_sha256']==boundary and v['design_sha256']==st['design_sha256']==spec['search400_design_sha256'] and
            v['deployment_backend']=='native' and st['samples_per_configuration']==10 and st['warmup_per_configuration']==3 and
            set(r['scores'])==set(r['evidence'])==set(r['deployed_latency'])==set(r['roles'].values()) and
            set(v['scores'])==set(st['measurements'])=={tag(BASE),I3,*v['winner_aliases'].values()},
            'Holdout design, roles or timing provenance changed')
    inputs = read(RADIUS/'inputs_at_execution.json')
    require(r['inputs_at_execution_sha256']==digest(RADIUS/'inputs_at_execution.json') and
            r['embedding_receipt_sha256']==inputs['embeddings_sha256']==digest(RADIUS/'embeddings.json') and
            inputs['protocol_sha256']==spec['radius_protocol_sha256'], 'Changed SANA2000 input routing')
    for key in r['scores']:
        ev,tm = r['evidence'][key],r['deployed_latency'][key]
        fn = ROOT/ev['features']
        cfg = reg['configurations'][key]
        origin = PARENT if inputs['arms'][key]['stable_full'] else RADIUS
        require(fn==origin/cfg['source']/'verification2000/native'/tag(cfg['gains'])/'features.npz' and
                digest(fn)==ev['features_sha256']==read(fn.parent/'fid.json')['features_sha256'] and
                ev['source']==cfg['source'] and ev['gains']==cfg['gains'] and digest(fn.parent/'deployment.json')==ev['deployment_sha256'] and
                abs(r['scores'][key]['fid']-read(fn.parent/'fid.json')['fid'])<1e-7, 'Radius holdout physical source changed')
        use_parent = inputs['arms'][key]['stable_timing']
        tp = PARENT/'latency.json' if use_parent else RADIUS/'timings'/(cfg['source']+'.json')
        block = read(tp)['measurements'][key if use_parent else tag(cfg['gains'])]
        require(tp==ROOT/tm['source'] and digest(tp)==tm['source_sha256'] and
                all(tm[k]==block[k] for k in ('samples','median_seconds')), 'Changed radius timing source')
    for key,sc in v['scores'].items():
        src = 'i3' if key==I3 else 'svd'
        folder = PARENT/src/'verification2000/native'/tag(sc['gains'])
        require(read(folder/'fid.json')==sc and digest(folder/'features.npz')==sc['features_sha256'] and
                read(folder/'deployment.json')==dict(gains=sc['gains'],count=2000,source=src,down_backend='native',
                        design_sha256=spec['search400_design_sha256'],selection_sha256=boundary), 'Changed stable holdout physical source')
    estimates = {}
    for role in spec['role_order']:
        if role in fixed:
            gains = fixed[role]
            scores,times = r['scores'],r['deployed_latency']
            family = 'search128'
        else:
            gains = search['supervisors'][role]['chosen']
            require(v['winner_aliases'][role]==tag(gains), 'Stable winner changed')
            scores,times = v['scores'],st['measurements']
            family = 'search400'
        key = tag(gains)
        for name in (key,tag(BASE),I3):
            validate_time(times[name],timing_rows)
        estimates[role] = dict(study=family,gains=gains,fid=scores[key]['fid'],svd_fid=scores[tag(BASE)]['fid'],
            i3_fid=scores[I3]['fid'],seconds=times[key]['median_seconds'],svd_seconds=times[tag(BASE)]['median_seconds'])
    ranking,winner = choose(estimates,spec['role_order'],spec['max_latency_ratio'])
    decision = dict(protocol_sha256=digest(OUT/'protocol.json'),holdout_inputs={str(p.relative_to(ROOT)):digest(p) for p in (
        RADIUS/'confirmation.json',PARENT/'verification.json',PARENT/'latency.json',PARENT/'selection.json')},
        estimates=estimates,physical_ranking=ranking,selected_role=winner['role'] if winner else None,gains=winner['gains'] if winner else None)
    save(OUT/'selection.json',decision,immutable=True)
    return decision


class BF16Experiment(Experiment):
    """Use the ordinary SANA generation, scoring and timing entry points for BF16."""
    def __init__(self,output,spec):
        self.model,self.steps,self.resolution = 'sana',spec['steps'],spec['resolution']
        self.output,self.feature_policy = output,spec['feature_policy']
        self.pipe = load_pipeline(self.model)
        self.evaluator = ImageEvaluator(device='cuda',batch_size=8)
        save(output/'source.json',dict(model='sana',execution_kind='bf16',source_config_sha256=spec['bf16_source_sha256'],
             feature_policy=self.feature_policy,generator_sha256=digest(Path(__file__))),immutable=True)

    def set_gains(self,gains):
        require(tuple(gains)==BASE,'Invalid BF16 scaling')


def run(rows,spec,decision,timing_rows):
    protocol_hash = digest(OUT/'protocol.json')
    selection_hash = digest(OUT/'selection.json')
    if decision['selected_role'] is None:
        require(not (OUT/'design.json').exists(),'Unexpected previous final generation')
        save(OUT/'completion.json',dict(status='not_advanced',n=0,selected_role=None,protocol_sha256=protocol_hash,
             selection_sha256=selection_hash),immutable=True)
        return
    exclusive()
    require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name(),'Requires a single RTX 5090 SM120')
    require(complete_references(rows)==spec['real_archive_sha256'],'Final MJHQ archive changed')
    all_rows = rows+timing_rows[:13]
    folder = encode_manifest('sana',all_rows)
    embed_hash = contents_hash([digest(folder/(encoder_cache_key(row)+'.pt')) for row in all_rows])
    gains = decision['gains']
    configs = dict(selected=dict(source='svd',gains=gains),svd=dict(source='svd',gains=list(BASE)),
                   i3=dict(source='i3',gains=list(BASE)),bf16=dict(source='bf16',gains=list(BASE)))
    require(len({(c['source'],tuple(c['gains'])) for c in configs.values()})==len(configs),'Duplicate physical checkpoint in final deployment')
    design = dict(protocol_sha256=protocol_hash,selection_sha256=selection_hash,configurations=configs,
        features=spec['feature_policy'],embedding_content_sha256=embed_hash,manifest_sha256=spec['panel_sha256'],
        reference_hashes_sha256=contents_hash([digest(Path(r['reference_image'])) for r in rows]),device=torch.cuda.get_device_name())
    save(OUT/'design.json',design,immutable=True)
    design_hash = digest(OUT/'design.json')
    scores,timings,banks = {},{},{}
    real = None
    refpath = OUT/'svd/reference/final5000/real.npz'
    for source in ('svd','i3','bf16'):
        exp = BF16Experiment(OUT/source,spec) if source=='bf16' else Experiment('sana',OUT/source,SOURCES[source])
        require(exp.feature_policy==spec['feature_policy'] and (source=='bf16' or len(exp.layers)==200), 'Final native layers or scorer changed')
        options = {k:p['gains'] for k,p in configs.items() if p['source']==source}
        with ieee_scoring(exp):
            if real is None:
                real = exp.real('reference/final5000',rows)
                refsha = digest(refpath)
            for role,point in options.items():
                ident = dict(source=source,design_sha256=design_hash,down_backend='bf16' if source=='bf16' else 'native',selection_sha256=selection_hash)
                sc = evaluate(exp,SPLIT,rows,point,real,ident)
                dest = OUT/source/SPLIT/tag(point)
                require(read(dest/'manifest.json')==rows and read(dest/'gains.json')==point,'Changed final images or gains')
                scores[role] = sc
                banks[role] = picture_features(dest/'features.npz',rows,sc['features_sha256'],dict(spec['feature_policy'],
                    source=digest(OUT/source/'source.json'),gains=point),[dest/'images'/(r['filename']+'.png') for r in rows])
        tp = OUT/'timings'/(source+'.json')
        if not tp.is_file():
            save(tp,dict(design_sha256=design_hash,warmup=3,repeats=10,
                         measurements=measure(exp,options.values(),timing_rows)),immutable=True)
        bench = read(tp)
        require(bench['design_sha256']==design_hash and bench['warmup']==3 and bench['repeats']==10 and
                set(bench['measurements'])=={tag(v) for v in options.values()},'Final benchmark configuration changed')
        for role,point in options.items():
            timings[role] = validate_time(bench['measurements'][tag(point)],timing_rows)
        del exp
        gc.collect()
        torch.cuda.empty_cache()
    intervals = {}
    for ctrl in CONTROLS:
        path = OUT/'contrasts'/('selected_minus_'+ctrl+'.json')
        proof = dict(design_sha256=design_hash,features=[scores['selected']['features_sha256'],scores[ctrl]['features_sha256'],refsha])
        if not path.exists():
            stats = paired_sensitivity(banks['selected'],banks[ctrl],real,groups=spec['groups'],seed=spec['seed'])
            stats.pop('omitted_indices')
            save(path,dict(**proof,stats=stats),immutable=True)
        item = read(path)
        stats = item['stats']
        require(all(item[k]==v for k,v in proof.items()) and stats['count']==len(rows) and stats['seed']==spec['seed'] and
                stats['groups']==spec['groups'] and abs(stats['full']['difference']-(scores['selected']['fid']-scores[ctrl]['fid']))<1e-7,
                'Final paired FID disagrees with the scored configurations')
        intervals[ctrl] = stats
    save(OUT/'confirmation.json',dict(n=len(rows),design_sha256=design_hash,selection_sha256=selection_hash,
        selected_role=decision['selected_role'],gains=gains,scores=scores,reference_sha256=refsha,paired_selected_minus=intervals,
        primary_control='i3'),immutable=True)
    save(OUT/'latency.json',dict(design_sha256=design_hash,selection_sha256=selection_hash,measurements=timings,
        selected_over_control={k:timings['selected']['median_seconds']/timings[k]['median_seconds'] for k in CONTROLS}),immutable=True)
    save(OUT/'completion.json',dict(status='measured',n=len(rows),selected_role=decision['selected_role'],
        protocol_sha256=protocol_hash,selection_sha256=selection_hash,confirmation_sha256=digest(OUT/'confirmation.json'),
        latency_sha256=digest(OUT/'latency.json')),immutable=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true',help='Validate inputs and register before the 2000-image results')
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(4)
        panel,spec = prepare()
        if args.prepare:
            print('Registered',OUT/'protocol.json',len(panel),flush=True)
        else:
            timing = load_manifest(PROTOCOL/'search400.json')
            decision = freeze(spec,timing)
            run(panel,spec,decision,timing)
            print(read(OUT/'completion.json'),flush=True)
