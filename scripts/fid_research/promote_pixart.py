"""Advance the frozen PixArt candidate through the registered 2K and 5K MJHQ panels."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import math
from pathlib import Path
import statistics
import time
from zipfile import ZipFile

import numpy as np
import torch

from audit_next_round_data import lexical
from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator, load_manifest
from blackwell_quant.runtime import ROOT, embedding_provenance, encode_manifest, generate_one, load_pipeline, replace_layers
from confirm_pixart_terminal import (BANK, DEFAULT_OUTPUT, DEFAULT_PILOT, STATE, frozen_biases, identities,
                                     object_hash, policy, read, record, score_precision, set_biases)
from paired_fid_sensitivity import paired_sensitivity
from run_experiments import state_fingerprint
from search_fid_features import cache_features, digest, fid_terms
from single_image_io import SingleImageTimings, atomic_save_png

STUDY = ROOT/'results/pixart/registered_panels_v1'
PROTOCOL = STUDY/'protocol.json'
PANELS = ROOT/'results/fid_protocol'


def panel_rows(protocol, split):
    previous_ids, previous_text = set(), set()
    panels = read(PANELS/'protocol.json')['panels']
    result = None
    for key in ('anchor1000', 'search400', 'verification2000', 'final5000'):
        path = PANELS/(key+'.json')
        rows = load_manifest(path)
        fact = {'n':len(rows), 'sha256':digest(path)}
        if panels[key] != fact or (key in protocol['working_sets'] and protocol['working_sets'][key] != fact):
            raise ValueError(f'Changed registered {key}')
        ids = {r['id'] for r in rows}
        words = {lexical(r['prompt']) for r in rows}
        if (len(rows) != len(ids) or len(rows) != len(words) or ids & previous_ids or words & previous_text
                or set(Counter(r['category'] for r in rows).values()) != {len(rows)//10}
                or any(r['split'] != key for r in rows)):
            raise ValueError(f'Unexpected overlap or imbalance in {key}')
        previous_ids.update(ids)
        previous_text.update(words)
        if key == split:
            result = rows
    return result


def complete_references(rows):
    source = read(ROOT/'artifacts/data/image_assets.json')['files'][0]
    if digest(Path(source['path'])) != source['sha256']:
        raise ValueError('Reference archive changed')
    with ZipFile(source['path']) as archive:
        for row in rows:
            member = row['category']+'/'+row['filename']+'.jpg'
            path = Path(row['reference_image'])
            if path.resolve() != (ROOT/'artifacts/data/mjhq_images'/member).resolve():
                raise ValueError('Reference path does not match manifest')
            raw = archive.read(member)
            if path.exists():
                if path.read_bytes() != raw:
                    raise ValueError(f'Reference bytes changed: {path}')
            else:
                path.parent.mkdir(exist_ok=True, parents=True)
                tmp = path.with_suffix('.materializing')
                tmp.write_bytes(raw)
                tmp.replace(path)
    return source['sha256']


def frozen_selection(protocol):
    confirm_path = ROOT/protocol['source_fit']
    details = read(confirm_path)
    receipt = read(DEFAULT_OUTPUT/'design.json')
    if (details['n'] != 400 or details['design_sha256'] != digest(DEFAULT_OUTPUT/'design.json')
            or receipt['panel_sha256'] != protocol['working_sets']['search400']['sha256']):
        raise ValueError('Unregistered FID400 selection')
    configs, _ = frozen_biases(DEFAULT_PILOT, BANK, True)
    roles, _ = identities(configs, state_fingerprint(STATE))
    if roles != receipt['roles']:
        raise ValueError('Physical choices differ from FID400 sources')
    scores = details['fid400']
    unique = [role for role in protocol['candidate_roles'] if roles[role] != roles['original']]
    if not all(math.isfinite(x) for x in scores.values()):
        raise ValueError('Nonfinite scored configuration')
    winner = min(unique, key=lambda k:scores[k], default=None)
    if winner and scores[winner] >= scores['original']:
        winner = None
    return winner, configs, dict(source_sha256=digest(confirm_path), roles=roles, scores=scores, selected=winner)


def parent_config(protocol, method):
    path = ROOT/'results/pixart/search1024'/method/'config.json'
    cfg = read(path)
    if (digest(path) != protocol['control_config_hashes'][method] or cfg['model'] != 'pixart'
            or cfg['resolution'] != 1024 or cfg['denoising_steps'] != 20
            or cfg['encoder_provenance'] != embedding_provenance('pixart')
            or any(digest(ROOT/'src/blackwell_quant'/name) != sha for name,sha in cfg['runtime_sha256'].items())
            or state_fingerprint(cfg['state_dir']) != cfg['state_fingerprint']):
        raise ValueError(f'Changed parent {method}')
    return cfg


def evaluate_arm(out, name, cfg, bias, rows, evaluator, feature_policy, real):
    root = out/name
    root.mkdir(exist_ok=True, parents=True)
    score_path, time_path = root/'fid.json', root/'latency.json'
    config = {'design_sha256':digest(out/'design.json'), 'arm':name, 'state_fingerprint':cfg['state_fingerprint'],
              'execution_kind':cfg['execution_kind']}
    record(root/'config.json',config,immutable=True)
    record(root/'manifest.json',rows,immutable=True)
    image_paths = [root/'images'/(r['filename']+'.png') for r in rows]
    feature_path = root/'features.npz'
    for file in (score_path, time_path):
        if file.exists() and read(file)['design_sha256'] != config['design_sha256']:
            raise ValueError(f'Incompatible receipt {file}')
    exclusive()
    pipe = load_pipeline('pixart')
    if cfg['state_dir']:
        replace_layers(pipe.transformer, cfg['state_dir'], 'native')
    if bias is not None:
        set_biases(pipe, bias)
    image_paths[0].parent.mkdir(exist_ok=True)
    timings = SingleImageTimings(root/'samples.jsonl')
    for i, (r, path) in enumerate(zip(rows, image_paths, strict=True)):
        if timings.complete(r, path):
            continue
        torch.cuda.synchronize()
        start = time.perf_counter()
        im = generate_one(pipe, 'pixart', r, cfg['resolution'], cfg['denoising_steps'])
        torch.cuda.synchronize()
        s = time.perf_counter()-start
        atomic_save_png(im,path)
        timings.record({'filename':r['filename'], 'seed':r['seed'], 'seconds':s, 'includes_capture_hooks':False})
        if not i % 100:
            print(out.name,name,i+1,'/',len(rows),flush=True)
    with score_precision():
        features = cache_features(feature_path, evaluator, rows, image_paths, feature_policy, {'config_sha256':digest(root/'config.json')})
    if not score_path.exists():
        record(score_path, {'fid':fid_terms(features, real)['fid'], 'features_sha256':digest(feature_path),
              'design_sha256':config['design_sha256'], 'n':len(rows)}, immutable=True)
    if read(score_path)['features_sha256'] != digest(feature_path):
        raise ValueError(f'Cached score differs from current features {feature_path}')
    if not time_path.exists():
        times = []
        for i,row in enumerate(rows[:13]):
            exclusive()
            torch.cuda.synchronize()
            start = time.perf_counter()
            generate_one(pipe,'pixart',row,cfg['resolution'],cfg['denoising_steps'])
            torch.cuda.synchronize()
            if i>=3:
                times.append(time.perf_counter()-start)
        record(time_path, {'design_sha256':config['design_sha256'], 'median_seconds':statistics.median(times),
                           'seconds':times, 'warmup':3, 'batch_size':1}, immutable=True)
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return features


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=['verification2000','final5000'])
    p.add_argument('--check-protocol',action='store_true',help='Check all frozen panels and control identities without generation')
    a=p.parse_args()
    protocol = read(PROTOCOL)
    rows=panel_rows(protocol,a.split)
    controls = [name for name in protocol['control_config_hashes'] if name!='bf16' or a.split=='final5000']
    configs = {name:parent_config(protocol, name) for name in controls}
    if a.check_protocol:
        print('REGISTERED', a.split,len(rows),controls,digest(PROTOCOL))
        return
    out=STUDY/a.split
    winner, biases, decision=frozen_selection(protocol)
    outcome={'protocol_sha256':digest(PROTOCOL), **decision}
    if a.split=='final5000':
        prior=read(STUDY/'verification2000'/'outcome.json')
        if ({k:prior[k] for k in outcome}!=outcome):
            raise ValueError('Verification and confirmation decisions disagree')
        if not prior['advance']:
            record(out/'outcome.json',dict(**outcome, advance=False, generated=False,
                   verification_sha256=digest(STUDY/'verification2000'/'outcome.json')),immutable=True)
            return
        outcome['verification_sha256']=digest(STUDY/'verification2000'/'outcome.json')
    if winner is None:
        record(out/'outcome.json',dict(**outcome, advance=False, generated=False),immutable=True)
        return
    exclusive()
    torch.set_num_threads(4)
    ref_hash = complete_references(rows)
    encode_manifest('pixart', rows, encoder_override=ROOT/'artifacts/models/flux/text_encoder_2')
    policy_info = policy()
    design = dict(outcome, panel=protocol['working_sets'][a.split], controls=controls,
                  archive_sha256=ref_hash, evaluator=policy_info, driver_sha256=digest(Path(__file__)),
                  selected_physical_sha256=decision['roles'][winner], ordered_id_sha256=object_hash([r['id'] for r in rows]),
                  timing='Same 13 prompt rows per arm, 3 warmups then 10 synchronized generation calls, batch one; cached embeddings, denoiser, VAE, PIL.')
    record(out/'design.json',design,immutable=True)
    evaluator=ImageEvaluator(device='cuda',batch_size=8)
    with score_precision():
        real=cache_features(out/'real.npz',evaluator,rows,[Path(r['reference_image']) for r in rows],policy_info,{'source':'MJHQ'})
    arms=[winner,*controls]
    features={}
    for name in arms:
        cfg=configs['svd_iter_r32'] if name==winner else configs[name]
        features[name]=evaluate_arm(out,name,cfg,biases[winner] if name==winner else None,rows,evaluator,policy_info,real)
    scores = {name:read(out/name/'fid.json')['fid'] for name in arms}
    seconds={name:read(out/name/'latency.json')['median_seconds'] for name in arms}
    intervals={}
    for control in controls:
        f=out/('paired_'+control+'.json')
        if not f.exists():
            pair=paired_sensitivity(features[winner],features[control],real,10,20261207)
            record(f, dict(design_sha256=digest(out/'design.json'), candidate=winner, control=control, **pair))
        intervals[control]=read(f)['approximate_t95']
    record(out/'outcome.json', dict(**outcome, generated=True, advance=all(scores[winner]<scores[k] for k in controls if k!='bf16'),
           fid=scores, n=len(rows), median_seconds=seconds, paired_approximate_t95=intervals,
           design_sha256=digest(out/'design.json')), immutable=True)


if __name__=='__main__':
    main()
