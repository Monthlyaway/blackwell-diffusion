"""Recover BF16 and additional native control features to test small-panel FID selection across multiple arms."""
import argparse
from importlib.metadata import version

import torch

from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator, _image_path, load_manifest
from compare_flux_supervisors import AUDIT, DATA, ROOT, read
from full_fid_sensitivity import METRICS, extract_source
from search_fid_features import digest

OUT=ROOT/'results/reports/selector_controls'
CACHE=ROOT/'artifacts/fid_features/historical5000'
EXTRA={'flux':['official_native_v2','bf16'],'sana':['naive','bf16']}


def extract(model):
    registry=read(AUDIT/'summary.json')
    policy=registry['feature_provenance']
    manifest=DATA/'test5000.json'
    rows=load_manifest(manifest)
    if (len(rows)!=5000 or policy['manifest_sha256']!=digest(manifest)
            or policy['weights_sha256']!=digest(DEFAULT_ASSETS/METRICS)
            or policy['evaluation_source_sha256']!=digest(ROOT/'src/blackwell_quant/evaluation.py')
            or any(version(k)!=v for k,v in policy['packages'].items())):
        raise ValueError('Historical evaluation changed')
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(policy['threads'])
    torch.set_num_interop_threads(1)
    ev=ImageEvaluator(device='cpu',batch_size=policy['batch_size'])
    for method in EXTRA[model]:
        folder=ROOT/'results'/model/'test5000'
        run=folder/method
        plan=folder/'frozen_plan.json'
        metrics=read(run/'metrics.json')
        request=metrics['scoring_request']
        official=next(s for s in request['sources'] if s['run']==str(run))
        if (not read(plan)['test_manifest_sha256']==digest(manifest) or
                load_manifest(run/'manifest.json')!=rows or request['rows']!=rows
                or request['evaluation_source_sha256']!=policy['evaluation_source_sha256']
                or request['numeric_policy']['cuda_matmul_allow_tf32'] or request['numeric_policy']['cudnn_allow_tf32']
                or request['device']!='cuda' or metrics['metrics']['fid']['count']!=5000
                or metrics['metrics']['fid']['status']!='ok' or metrics['evaluation_assets'][METRICS]['files'][0]['sha256']!=policy['weights_sha256']
                or official['config_sha256']!=digest(run/'config.json')):
            raise ValueError(f'Control scoring provenance differs at {run}')
        identity=dict(label=model+'_'+method,config_sha256=official['config_sha256'],
                      metrics_sha256=digest(run/'metrics.json'),plan_sha256=digest(plan))
        images=[_image_path(run/'images',r) for r in rows]
        hashes=[official['images'][r['filename']] for r in rows]
        extract_source(ev,policy,rows,images,hashes,identity,OUT,CACHE/model/(method+'.npz'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=tuple(EXTRA))
    extract(p.parse_args().model)
