"""Compare SANA gain selection by ordinary and deterministic-down terminal clean FID400.

Both search arms render every candidate on the same 400 prompt/seed pairs. Both
winners are frozen jointly, then transferred to the original native deployment
and scored on the same fresh 2000-prompt panel alongside SVD32 and native I3.
Run with the pilot Triton 3.4 overlay first on PYTHONPATH (see --help).
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import gc
import hashlib
import io
import json
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from audit_next_round_data import lexical
from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import DEFAULT_ASSETS, load_manifest
from blackwell_quant.runtime import ROOT, embedding_provenance, encode_manifest, encoder_cache_key
from pilot_deterministic_down import benchmark
from run_experiments import state_fingerprint
from search_fid_features import digest
from search_flux_gains import scoring_precision
from search_gains import Experiment, record

SANA = ROOT/'results/sana'
SOURCES = {'svd': SANA/'search1024/svd_iter_r32', 'i3': SANA/'search1024/i3_output_mse'}
ARMS = ('native', 'deterministic')
BASE = (1.,1.)
GRID = (BASE, (1.0625,1.), (.9375,1.), (1.,1.0625), (1.,.9375))


def tag(point):
    return 'a%.6f_f%.6f' % tuple(point)


def contents_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def check_panels(directory):
    protocol_path = directory/'protocol.json'
    protocol = json.loads(protocol_path.read_text())
    panels, info = {}, {}
    used_ids, used_text = set(), set()
    for name, expected in protocol['excluded_manifest_sha256'].items():
        path = ROOT/'artifacts/data'/(name+'.json')
        if digest(path) != expected:
            raise ValueError(f'Historical data changed at {path}')
        historic = load_manifest(path)
        used_ids.update(r['id'] for r in historic)
        used_text.update(lexical(r['prompt']) for r in historic)
    for name, n in (('anchor1000',1000),('search400',400),('verification2000',2000),('final5000',5000)):
        path = directory/(name+'.json')
        fingerprint = digest(path)
        if protocol['panels'][name] != {'n':n,'sha256':fingerprint}:
            raise ValueError(f'Changed protocol panel {name}')
        rows = load_manifest(path)
        ids, text = {r['id'] for r in rows}, {lexical(r['prompt']) for r in rows}
        counts = Counter(r['category'] for r in rows)
        if (len(rows)!=n or len(ids)!=n or len(text)!=n or used_ids & ids or used_text & text
                or len(counts)!=10 or set(counts.values())!={n//10} or any(
                    r['split']!=name or r['source']!='MJHQ-30K' or r['id']!='mjhq:'+r['filename'] for r in rows)):
            raise ValueError(f'Invalid, duplicate or overlapping prompts in {name}')
        used_ids.update(ids); used_text.update(text)
        if name in {'search400','verification2000'}:
            panels[name]=rows
            info[name]=dict(path=str(path.resolve()), sha256=fingerprint, count=n, category_counts=dict(sorted(counts.items())))
    archive=ROOT/'artifacts/data/sources/mjhq/mjhq30k_imgs.zip'
    assets=json.loads((ROOT/'artifacts/data/image_assets.json').read_text())['files'][0]
    if archive.stat().st_size!=assets['bytes'] or digest(archive)!=assets['sha256']:
        raise ValueError('MJHQ archive failed its pinned SHA256')
    with ZipFile(archive) as z:
        for name, rows in panels.items():
            hashes=[]
            for row in rows:
                member=row['category']+'/'+row['filename']+'.jpg'
                path=Path(row['reference_image'])
                if path.resolve()!=(ROOT/'artifacts/data/mjhq_images'/member).resolve():
                    raise ValueError(f'Wrong reference for {row["id"]}')
                raw=path.read_bytes()
                if z.read(member)!=raw:
                    raise ValueError(f'Reference bytes differ from pinned MJHQ archive: {path}')
                with Image.open(io.BytesIO(raw)) as image:
                    image.load()
                    if image.format!='JPEG' or min(image.size)<1:
                        raise ValueError(f'Invalid clean-FID reference: {path}')
                hashes.append(hashlib.sha256(raw).hexdigest())
            info[name]['ordered_reference_content_sha256']=contents_hash(hashes)
    return panels, dict(protocol_sha256=digest(protocol_path), archive_sha256=assets['sha256'], panels=info)


def make_plan(data):
    pilot=json.loads((SANA/'deterministic_down_pilot16/design.json').read_text())
    v1=json.loads((SANA/'direct_fid_v1/selection.json').read_text())
    measured=[tuple(item['gains']) for item in v1['realized_search']]
    if tuple(measured)!=GRID:
        raise ValueError('The five actual V1 probes differ from the registered grid')
    files=[Path(__file__), Path(__file__).with_name('search_gains.py'), Path(__file__).with_name('search_flux_gains.py'),
           Path(__file__).with_name('pilot_deterministic_down.py'),ROOT/'scripts/search_fid_features.py', ROOT/'scripts/single_image_io.py',
           ROOT/'scripts/atomic_metadata.py',ROOT/'scripts/run_experiments.py',ROOT/'scripts/benchmark_frozen_runs.py',
           ROOT/'src/blackwell_quant/evaluation.py', ROOT/'src/blackwell_quant/research/deterministic_down.py']
    code={str(p.resolve().relative_to(ROOT)):digest(p) for p in files}
    for name,d in pilot['code_sha256'].items():
        if code.get(name)!=d:
            raise ValueError(f'Experiment code differs from measured pilot: {name}')
    packages={k:version(k) for k in pilot['packages']}
    if packages!=pilot['packages']:
        raise ValueError(f'Use the pilot software environment (including triton 3.4): {packages}')
    tf32=dict(cudnn=torch.backends.cudnn.allow_tf32, matmul=torch.backends.cuda.matmul.allow_tf32)
    if tf32!=pilot['tf32_generation']:
        raise ValueError('Generation numeric policy changed since the pilot')
    layout=json.loads((SANA/'deterministic_down_pilot16/layout_validation.json').read_text())
    if not layout['repeated_triton_bit_exact'] or layout['layers']!=200 or layout['layout_elements']!=8192:
        raise ValueError('Missing validated rank32 SANA pilot layout')
    assets=ROOT/'artifacts/models/sana'
    base_files=[assets/'model_index.json', assets/'scheduler/scheduler_config.json']
    for sub in ('transformer','vae'):
        base_files.extend([assets/sub/'config.json',assets/sub/'diffusion_pytorch_model.bf16.safetensors'])
    model_hashes={str(p.relative_to(assets)):digest(p) for p in base_files}
    enc=embedding_provenance('sana')
    inputs={}
    for name,run in SOURCES.items():
        cfg=json.loads((run/'config.json').read_text())
        if (cfg['model']!='sana' or cfg['execution_kind']!='native' or cfg['resolution']!=1024 or cfg['denoising_steps']!=20
                or cfg['encoder_provenance']!=enc or state_fingerprint(cfg['state_dir'])!=cfg['state_fingerprint']):
            raise ValueError(f'Parent config/state mismatch: {run}')
        for source,fingerprint in cfg['runtime_sha256'].items():
            if digest(ROOT/'src/blackwell_quant'/source)!=fingerprint:raise ValueError(f'Changed runtime file {source}')
        inputs[name]=dict(source_config=str(run/'config.json'), config_sha256=digest(run/'config.json'),
                          state_fingerprint=cfg['state_fingerprint'], runtime_sha256=cfg['runtime_sha256'])
    return dict(model='sana', study='matched FID400 supervisor search and common native FID2000 deployment',
                data=data, sources=inputs, candidate_gains=[list(v) for v in GRID], search_supervisors=list(ARMS),
                search_images_per_gain_per_supervisor=400, search_images_per_supervisor=2000,
                search_order='registered gain order; native first on even gain index, deterministic first on odd index',
                winner='minimum measured clean FID400 within each supervisor; tie goes to first in candidate_gains',
                selection_boundary='freeze both search winners before any verification score or generation',
                deployment='ordinary native NVFP4 single image generation; deduplicate identical winning gains and unit baseline; also run independently calibrated I3 at unit gains',
                verification_images_per_deployed_choice=2000, generation_batch_size=1, denoising_steps=20,resolution=1024,guidance_scale=4.5,
                fid='clean Inception 2048, IEEE FP32 extraction (batch 8), float64 sample-space empirical Gaussian Frechet distance',
                inception_sha256=digest(DEFAULT_ASSETS/'inception-2015-12-05.pt'), encoder_sha256=enc['sha256'],
                timing='3 warmups + 10 paired batch1 wall times per deployed configuration, cached embedding load through PIL, excludes initial packing/PNG/FID. SVD gains interleaved; I3 in a separate model load using the identical timing rows.',
                base_model_sha256=model_hashes, expected_packed_layout_sha256=layout['layout_sha256'],
                pilot_design_sha256=digest(SANA/'deterministic_down_pilot16/design.json'), source_sha256=code,
                packages=packages, tf32_generation=tf32, hardware='NVIDIA GeForce RTX 5090 (SM120)')


@contextmanager
def ieee_scoring(exp):
    ordinary=exp.evaluator.fid_features
    def captured(paths):
        with scoring_precision():return ordinary(paths)
    with patch.object(exp.evaluator,'fid_features',captured):yield


def score_path(out,arm,point):
    return out/'svd/search400'/arm/tag(point)/'fid.json'


def freeze(out, design_hash):
    decisions={}
    for arm in ARMS:
        scores=[]
        for point in GRID:
            path=score_path(out,arm,point)
            item=json.loads(path.read_text())
            if (item['count']!=400 or item['gains']!=list(point) or not np.isfinite(item['fid'])
                    or item['features_sha256']!=digest(path.parent/'features.npz')):
                raise ValueError(f'Incomplete or mismatched realized FID400 at {path}')
            scores.append(dict(gains=list(point), fid=item['fid'], score_sha256=digest(path), features_sha256=item['features_sha256']))
        best=min(scores,key=lambda v:v['fid'])
        decisions[arm]=dict(realized_search=scores, chosen=best['gains'], chosen_fid400=best['fid'])
    decision=dict(design_sha256=design_hash, supervisors=decisions, selection_endpoint='measured clean FID400')
    record(out/'selection.json',decision,immutable=True)
    return decision


def evaluate(exp, relative, rows, point, real, identity):
    directory=exp.output/relative/tag(point)
    marker=directory/'deployment.json'
    if (directory/'images').exists() and any((directory/'images').iterdir()) and not marker.exists():
        raise ValueError(f'Unregistered existing image files in {directory}')
    record(marker,dict(gains=list(point), count=len(rows), **identity),immutable=True)
    _, score=exp.run(relative,rows,point,real)
    if score['count']!=len(rows) or not np.isfinite(score['fid']):raise ValueError('Incomplete realized FID')
    return score


def embedding_receipt(out,panels):
    rows=[r for split in panels.values() for r in split]
    encode_manifest('sana',rows)
    # generate_one validates prompt, embedder fingerprint and model on every call.
    # Also bind the exact encoded tensors used by any rerun of this study.
    labels=[digest(ROOT/'artifacts/embeddings/sana'/(encoder_cache_key(r)+'.pt')) for r in rows]
    record(out/'embeddings.json',dict(count=len(rows), encoder_sha256=embedding_provenance('sana')['sha256'],
                                     ordered_file_sha256=contents_hash(labels)),immutable=True)


def measure(exp,points,rows):
    opts={tag(point):list(point) for point in points}
    args=SimpleNamespace(backends=['native'],warmup=3,measurements=10)
    return benchmark(exp,opts,lambda _:nullcontext(),rows,args)['native']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panels',type=Path,default=ROOT/'results/fid_protocol')
    parser.add_argument('--output',type=Path,default=SANA/'stable_search400')
    parser.add_argument('--dry-run',action='store_true',help='CPU: validate real data, state/code/environment, and freeze the pre-generation design only')
    args=parser.parse_args(); torch.set_num_threads(4)
    panels,data=check_panels(args.panels)
    plan=make_plan(data);out=args.output
    if not (out/'design.json').exists() and out.exists() and any(out.iterdir()):
        raise ValueError('Choose a new study directory; unregistered existing files are present')
    record(out/'design.json',plan,immutable=True)
    study_sha=digest(out/'design.json')
    if args.dry_run:
        print('VALIDATED CPU plan',study_sha,'400 search and 2000 verification MJHQ references, two matched five-gain panels',flush=True)
        return
    exclusive()
    if torch.cuda.get_device_capability()!=(12,0) or '5090' not in torch.cuda.get_device_name():raise RuntimeError('Expected the single target RTX 5090')
    embedding_receipt(out,panels)
    search,verify=panels['search400'],panels['verification2000']
    exp=Experiment('sana',out/'svd',SOURCES['svd'])
    if len(exp.layers)!=200:raise ValueError('Incomplete original SANA gain coverage')
    if not (out/'selection.json').exists():
        if any((out/k/'verification2000').exists() for k in SOURCES):raise ValueError('Verification data without a joint selection freeze')
        from blackwell_quant.research.deterministic_down import DeterministicDown
        controller=DeterministicDown(exp.pipe.transformer)
        if controller.validation['layout_sha256']!=plan['expected_packed_layout_sha256']:
            raise ValueError('Packed layout mapping differs from the verified pilot')
        record(out/'layout_validation.json',controller.validation)
        with ieee_scoring(exp):
            real=exp.real('reference/search400',search)
            for i,point in enumerate(GRID):
                for arm in (ARMS if i%2==0 else ARMS[::-1]):
                    with (controller.enabled() if arm=='deterministic' else nullcontext()):
                        evaluate(exp,'search400/'+arm,search,point,real,dict(design_sha256=study_sha, down_backend=arm, source='svd'))
        del controller
    decision=freeze(out,study_sha)
    boundary=digest(out/'selection.json')
    print('FROZEN BOTH', {arm:decision['supervisors'][arm]['chosen'] for arm in ARMS}, boundary,flush=True)
    verifying=dict(design_sha256=study_sha, down_backend='native', selection_sha256=boundary)
    points=list(dict.fromkeys([BASE]+[tuple(decision['supervisors'][arm]['chosen']) for arm in ARMS]))
    # Existing export_gains.py can export either selected up factor vector
    # from these compact run records without changing the native runtime.
    for arm in ARMS:
        small=out/'exports'/arm
        record(small/'source.json',json.loads((out/'svd/source.json').read_text()),immutable=True)
        record(small/'selection.json',dict(chosen=decision['supervisors'][arm]['chosen'],joint_selection_sha256=boundary),immutable=True)
    scores={}; latency={}
    with ieee_scoring(exp):
        real=exp.real('reference/verification2000',verify)
        for point in points:
            scores[tag(point)]=evaluate(exp,'verification2000/native',verify,point,real,dict(source='svd',**verifying))
    # Dedicated pure-native timing. Releasing the separate deterministic weights
    # removes calibration-only allocation, and no down-replacement context is active.
    latency.update(measure(exp,points,search))
    del exp
    gc.collect(); torch.cuda.empty_cache()
    exp=Experiment('sana',out/'i3',SOURCES['i3'])
    if len(exp.layers)!=200:raise ValueError('Incomplete native I3 layer coverage')
    with ieee_scoring(exp):
        scores['i3_output_mse']=evaluate(exp,'verification2000/native',verify,BASE,real,dict(source='i3',**verifying))
    latency['i3_output_mse']=measure(exp,[BASE],search)[tag(BASE)]
    winners={arm:tag(decision['supervisors'][arm]['chosen']) for arm in ARMS}
    comparison={arm:{k:scores[winners[arm]]['fid']-scores[k]['fid'] for k in (tag(BASE),'i3_output_mse')} for arm in ARMS}
    summary=dict(design_sha256=study_sha, selection_sha256=boundary, deployment_backend='native',
                 count_per_deployed_configuration=len(verify), winner_aliases=winners, scores=scores,
                 delta_winner_minus_control=comparison, winner_deterministic_minus_native_fid2000=scores[winners['deterministic']]['fid']-scores[winners['native']]['fid'])
    record(out/'verification.json',summary)
    record(out/'latency.json',dict(design_sha256=study_sha,selection_sha256=boundary,samples_per_configuration=10,warmup_per_configuration=3,measurements=latency))
    print('VERIFIED',json.dumps(comparison),flush=True)


if __name__=='__main__':main()
