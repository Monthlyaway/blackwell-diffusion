"""Compare four actual overlapping FLUX.1-dev renders from the smoke and gain-search entry points."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import flux_direction_stability as study
from blackwell_quant.evaluation import ImageEvaluator
from pixart_poll_winner import store_result
from search_fid_features import digest, fid_terms

ROOT=study.ROOT
DEV=ROOT/'results/flux_dev'
OUT=DEV/'repeat_features4_v1'
SEARCH=DEV/'direct_fid_gains_v1'


def native_inputs(kind, rows, design):
    folder=DEV/'smoke'/kind
    config=study.read(folder/'config.json')
    official=design['source']['official']
    common=['base_revision','base_receipt_sha256','encoder_provenance']
    if kind=='native':
        common+=['native_checkpoint_sha256','native_checkpoint_revision','nunchaku']
    identity=(kind,50,3.5,1024,512,1,4)
    keys=['execution_kind','denoising_steps','guidance_scale','resolution','max_sequence_length','generation_batch_size','sample_count']
    if tuple(config[k] for k in keys)!=identity or any(config[k]!=official[k] for k in common):
        raise ValueError('Smoke and gain search model or generation settings differ')
    if config['runtime_sha256']['flux_dev.py']!=design['source_sha256']['src/blackwell_quant/research/flux_dev.py']:
        raise ValueError('The two entry points used a different generation implementation')
    if study.read(folder/'manifest.json')!=rows:
        raise ValueError('Prior prompts, seeds and reference paths differ')
    lines=[json.loads(s) for s in (folder/'samples.jsonl').read_text().splitlines()]
    if [(v['filename'],v['seed']) for v in lines]!=[(r['filename'],r['seed']) for r in rows]:
        raise ValueError('Prior sample identities differ')
    return folder


def paths(folder, rows):
    return [folder/'images'/(r['filename']+'.png') for r in rows]


def pixels(a,b):
    with Image.open(a) as ia, Image.open(b) as ib:
        if ia.mode!=ib.mode or ia.mode!='RGB' or ia.size!=ib.size or ia.size!=(1024,1024):
            raise ValueError('Mismatched generation format')
        d=np.asarray(ia,dtype=np.float32)-np.asarray(ib,dtype=np.float32)
    return dict(equal_png=digest(a)==digest(b),rmse_rgb_255=float(np.square(d).mean()**.5),
                fraction_different_pixels=float(np.any(d!=0,axis=2).mean()))


def main():
    torch.set_num_threads(2)
    protocol=study.read(study.OUT/'protocol.json')
    native_features,gpu_real,rows,audit=study.load_inputs('dev',protocol)
    subset=rows[:4]
    design=study.read(SEARCH/'design.json')
    arm_folders={k:SEARCH/'official/search'/('a%.9f_f%.9f'%pair) for k,pair in zip(study.NAMES,study.POINTS,strict=True)}
    arm_folders.update(native_smoke=native_inputs('native',subset,design),bf16_smoke=native_inputs('bf16',subset,design))
    ev=ImageEvaluator(device='cpu',batch_size=8)
    if digest(ev.assets/'inception-2015-12-05.pt')!=design['feature_policy']['extractor_sha256']:
        raise ValueError('Inception checkpoint differs')
    center=ev.fid_features(paths(arm_folders['center'],rows))
    real=ev.fid_features([Path(r['reference_image']) for r in rows])
    n=len(subset)
    original=fid_terms(center,real)['fid']
    gpu_center=native_features[0]
    gpu_fid=fid_terms(gpu_center,gpu_real)['fid']
    result=dict(scope='Four existing common prompt/seed rows, from two earlier entry points. Cross-entry-point differences can include runtime effects. No trajectory variance, per-kernel cause, or full-panel repeat effect is identified.',
                native_smoke_cpu_threads=8,search_cpu_threads=4,scorer_device='cpu',feature_source=digest(Path(__file__)),
                original_search=audit,manifest_ids=[r['id'] for r in subset],seeds=[r['seed'] for r in subset],
                native_smoke_config=digest(arm_folders['native_smoke']/'config.json'),bf16_smoke_config=digest(arm_folders['bf16_smoke']/'config.json'),
                center_fid128_cpu=original,center_fid128_gpu=gpu_fid,center_cpu_gpu_feature_max_abs=float(np.abs(center-gpu_center).max()),
                reference_cpu_gpu_feature_max_abs=float(np.abs(real-gpu_real).max()),arms={})
    base_paths=paths(arm_folders['center'],subset)
    for key,folder in arm_folders.items():
        files=paths(folder,subset)
        features=center[:n] if key=='center' else ev.fid_features(files)
        replaced=center.copy()
        replaced[:n]=features
        fid=fid_terms(replaced,real)['fid']
        distances=np.linalg.norm((features-center[:n]).astype(np.float64),axis=1)
        result['arms'][key]=dict(image_hashes=[digest(p) for p in files],pixels=[pixels(a,b) for a,b in zip(files,base_paths,strict=True)],
                                 inception_l2_by_row=distances.tolist(),mean_inception_l2=float(distances.mean()),
                                 actual_fid128_with_four_replacements=fid,delta_vs_center=fid-original)
    store_result(OUT/'result.json',result)
    for key,v in result['arms'].items():
        print(key,round(v['mean_inception_l2'],4),round(v['delta_vs_center'],4),flush=True)


if __name__=='__main__':
    main()
