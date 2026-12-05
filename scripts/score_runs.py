"""Score complete matched generation subsets, reusing real metric models."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from blackwell_quant.evaluation import ImageEvaluator, load_manifest


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--reference', type=Path, help='BF16 output run directory, for paired LPIPS/PSNR')
    p.add_argument('--limit', type=int)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--metrics', nargs='+', default=['clip_score','image_reward','lpips','psnr'])
    p.add_argument('--output-name', default='metrics.json')
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    # Match the CPU search scorer and the measured CUDA validation protocol.
    # cuDNN enables TF32 convolutions by default even when matmul TF32 is off.
    if a.device=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    rows=load_manifest(a.manifest)[a.offset:]
    if a.limit is not None: rows=rows[:a.limit]
    if not rows: raise ValueError('Empty scoring subset')
    if set(a.metrics)&{'lpips','psnr'} and a.reference is None:
        raise ValueError('Paired BF16 reference run is required for LPIPS/PSNR')
    reference_config=json.loads((a.reference/'config.json').read_text()) if a.reference else None
    if reference_config and reference_config['execution_kind']!='bf16':
        raise ValueError('Paired reference must be genuine BF16 generation')
    evaluator=ImageEvaluator(device=a.device)
    for run in a.runs:
        config=json.loads((run/'config.json').read_text())
        sources=[run]+([a.reference] if a.reference else [])
        fingerprints=[]
        for source in sources:
            registry={r['filename']:r for r in load_manifest(source/'manifest.json')}
            for row in rows:
                if row['filename'] not in registry or registry[row['filename']]!=row:
                    raise ValueError(f'Prompt/seed manifest mismatch: {source}/{row["filename"]}')
            fingerprints.append({'run':str(source.resolve()),'config_sha256':sha(source/'config.json'),
                'images':{r['filename']:sha(source/'images'/(r['filename']+'.png')) for r in rows}})
        if reference_config:
            for key in ['model','resolution','denoising_steps','encoder_provenance']:
                if config.get(key)!=reference_config.get(key):
                    raise ValueError(f'BF16 reference protocol mismatch: {key}')
        request={'rows':rows,'metrics':a.metrics,'device':a.device,'sources':fingerprints,
                 'evaluation_source_sha256':sha(Path(__file__).resolve().parents[1]/'src/blackwell_quant/evaluation.py')}
        if a.device=='cuda':
            request['numeric_policy']={'float32':'IEEE FP32; TF32 disabled',
                'cuda_matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
                'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32}
        destination=run/a.output_name
        if destination.exists():
            old=json.loads(destination.read_text())
            if old.get('scoring_request')==request:
                print('SKIP verified metrics',run,flush=True);continue
        result=evaluator.evaluate(rows,run/'images',a.reference/'images' if a.reference else None,a.metrics)
        result['scoring_request']=request
        temporary=destination.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
        temporary.replace(destination)
        print('SCORED',run,{k:v.get('mean') for k,v in result['metrics'].items()},flush=True)

if __name__=='__main__':main()
