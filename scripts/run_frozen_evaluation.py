"""Execute fixed official MJHQ test5000 after I7 search confirmation.

A concrete plan is written and hashed before any test image is generated. The
chosen configuration and requested controls are immutable; no test metric
changes this list. Text encoding uses the original provenance, including an
explicit PixArt encoder override when applicable.
"""
import argparse, hashlib, importlib.metadata, json, os, subprocess
from pathlib import Path
import torch
from atomic_metadata import atomic_write_text
from campaign import run, ROOT
from run_experiments import state_fingerprint, sha256_file


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--selection',type=Path,required=True)
 p.add_argument('--bf16-run',type=Path,required=True)
 p.add_argument('--controls',type=Path,nargs='*',default=[])
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--execute',action='store_true')
 p.add_argument('--score-threads',type=int,default=4)
 p.add_argument('--score-device',choices=['cpu','cuda'],default='cpu')
 p.add_argument('--batch-size',type=int,default=1)
 p.add_argument('--batching-report',type=Path)
 a=p.parse_args()
 cuda_validation=None
 if a.score_device=='cuda':
  validation_path=ROOT/'results/cuda_metric_validation.json'
  validation=json.loads(validation_path.read_text())
  if validation.get('status')!='ok' or validation.get('test_set_scored') is not False:
   raise ValueError('Require successful search-only CUDA metric validation')
  for key,path in [('script_sha256','scripts/validate_cuda_metrics.py'),('evaluation_source_sha256','src/blackwell_quant/evaluation.py')]:
   if validation['provenance'][key]!=sha256_file(ROOT/path):raise ValueError('CUDA validation source changed')
  settings=validation['validated_backend_settings']
  if settings['cuda_matmul_allow_tf32'] or settings['cudnn_allow_tf32']:raise ValueError('Require validated IEEE FP32 metric execution')
  cuda_validation={'path':str(validation_path),'sha256':sha256_file(validation_path),
   'numeric_policy':'IEEE FP32; matmul and cuDNN TF32 disabled',
   'score_runner_sha256':sha256_file(ROOT/'scripts/score_runs.py')}
 if a.batch_size<1:raise ValueError('Batch size must be positive')
 selected=json.loads(a.selection.read_text())
 if (selected['stage'] not in ('confirm','independent_confirm') or selected['held_out_test_used_for_selection']
     or selected['sample_count']<128):
  raise ValueError('Require completed I7 search confirmation with no test use')
 source_runs=list(dict.fromkeys([a.bf16_run.resolve(),Path(selected['baseline_run']).resolve(),
  Path(selected['chosen_run']).resolve(),*[f.resolve() for f in a.controls]]))
 configs=[json.loads((f/'config.json').read_text()) for f in source_runs]
 for config in configs:config['generation_batch_size']=config.get('generation_batch_size',1)
 frozen={str(Path(item['run']).resolve()):item['config'] for item in selected['ranking']}
 frozen_keys=('model','resolution','denoising_steps','state_dir','state_fingerprint','backend','execution_kind',
  'execution_system','native_checkpoint_sha256','activation_groups','generation_batch_size','runtime_sha256','encoder_provenance','torch','diffusers')
 for source,config in zip(source_runs,configs):
  if str(source) in (str(Path(selected['baseline_run']).resolve()),str(Path(selected['chosen_run']).resolve())):
   previous=dict(frozen[str(source)]);previous.setdefault('generation_batch_size',1)
   ranking_item=next(item for item in selected['ranking'] if Path(item['run']).resolve()==source)
   if sha256_file(Path(ranking_item['metrics_path']))!=ranking_item['metrics_sha256']:
    raise ValueError('Confirmed quality metrics changed')
   from report_search import verified
   canonical={r['id']:r for r in json.loads(Path(selected['search_manifest']).read_text())}
   verified(source,canonical,Path(ranking_item['metrics_path']).name)
   if any(config.get(key)!=previous.get(key) for key in frozen_keys):raise ValueError('Confirmed candidate changed after selection')
 reference=configs[0]
 if reference['execution_kind']!='bf16':raise ValueError('BF16 control is required')
 actual_runtime={name:sha256_file(ROOT/'src/blackwell_quant'/name) for name in reference['runtime_sha256']}
 actual_versions={'torch':str(torch.__version__),'diffusers':importlib.metadata.version('diffusers')}
 shared=('model','resolution','denoising_steps','encoder_provenance','runtime_sha256','torch','diffusers','timing_scope','generation_batch_size')
 for source,config in zip(source_runs,configs):
  if any(config.get(key)!=reference.get(key) for key in shared):raise ValueError(f'Protocol differs: {source}')
  if config['runtime_sha256']!=actual_runtime or any(config[key]!=v for key,v in actual_versions.items()):
   raise ValueError('Runtime changed since search; rerun matched search before final test')
  if state_fingerprint(config.get('state_dir'))!=config.get('state_fingerprint'):raise ValueError('State changed since search')
  checkpoint=config.get('native_checkpoint')
  if checkpoint and sha256_file(Path(checkpoint))!=config.get('native_checkpoint_sha256'):
   raise ValueError('Native checkpoint changed')
 model=reference['model'];manifest=ROOT/'artifacts/data/test5000.json'
 batching_evidence=None
 if a.batch_size>1:
  if a.batching_report is None:raise ValueError('Choose final batch size using a completed search-only batching report')
  from batching_evidence import validate
  validate(a.batching_report,model,a.batch_size,a.bf16_run,Path(selected['baseline_run']))
  from blackwell_quant.artifacts import load_state
  for config in configs:
   if config.get('state_dir'):
    for path in Path(config['state_dir']).glob('*.pt'):
     if load_state(path)['config']['activation_outer']=='tensor':
      raise ValueError('Tensor-outer scaling couples samples; preserve single-image protocol for this candidate')
  batching_evidence={'path':str(a.batching_report.resolve()),'sha256':sha256_file(a.batching_report),
   'implementation_sha256':sha256_file(ROOT/'src/blackwell_quant/batching.py'),
   'batch_size':a.batch_size,'same_batch_for_all_test_controls':True}
 rows=json.loads(manifest.read_text())
 if len(rows)!=5000 or len({r['id'] for r in rows})!=5000 or any(r['split']!='test5000' for r in rows):
  raise ValueError('Require official complete test5000 manifest')
 stages=[];seen=set()
 for source,config in zip(source_runs,configs):
  identity=(config['execution_kind'],config.get('state_fingerprint'),config.get('native_checkpoint_sha256'),config.get('execution_system'))
  if identity in seen:continue
  seen.add(identity)
  stages.append({'source_run':str(source),'source_config_sha256':sha256_file(source/'config.json'),
   'output':str(a.output.resolve()/source.name),'config':config})
 if len({x['output'] for x in stages})!=len(stages):raise ValueError('Control names collide')
 plan={'selection':str(a.selection.resolve()),'selection_sha256':sha256_file(a.selection),
  'test_manifest_sha256':sha256_file(manifest),'model':model,'count':5000,'runs':stages,
  'test_scores_used_for_selection':False,'metrics':['clip_score','image_reward','lpips','psnr','fid'],
  'batch_size':a.batch_size,'batching_evidence':batching_evidence,'score_device':a.score_device,'cuda_metric_validation':cuda_validation,
  'latency_note':'Generation timings include recorded pipeline scope; dedicated quiet-host benchmark remains a separate measurement.'}
 a.output.mkdir(parents=True,exist_ok=True);plan_path=a.output/'frozen_plan.json'
 if plan_path.exists() and json.loads(plan_path.read_text())!=plan:raise ValueError('Existing frozen plan differs')
 atomic_write_text(plan_path,json.dumps(plan,indent=2,ensure_ascii=False))
 print(json.dumps({'plan':str(plan_path),'runs':[x['output'] for x in stages],'execute':a.execute},indent=2),flush=True)
 if not a.execute:return
 log=ROOT/'artifacts/logs';args=['scripts/run_experiments.py','encode','--model',model,'--manifest',str(manifest)]
 provenance=json.loads((ROOT/f'artifacts/embeddings/{model}/provenance.json').read_text())
 if provenance!=reference['encoder_provenance']:raise ValueError('Encoder cache provenance changed')
 if provenance.get('encoder_override'):args+=['--encoder-override',provenance['encoder_override']]
 run(args,log/f'{model}_test5000_encode.log')
 for stage in stages:
  config=stage['config'];args=['scripts/run_experiments.py','generate','--model',model,'--manifest',str(manifest),
   '--resolution',str(config['resolution']),'--steps',str(config['denoising_steps']),
   '--backend',config['backend'],'--batch-size',str(a.batch_size),'--output',stage['output']]
  for key in ('state_dir','native_checkpoint','activation_groups'):
   if config.get(key):args+=['--'+key.replace('_','-'),config[key]]
  run(args,log/f'{model}_test5000_{Path(stage["output"]).name}.log')
 args=[str(ROOT/'.venv/bin/python'),'scripts/score_runs.py','--runs',*[s['output'] for s in stages],
  '--manifest',str(manifest),'--reference',stages[0]['output'],'--device',a.score_device,'--threads',str(a.score_threads),
  '--metrics',*plan['metrics']]
 score_env=dict(os.environ,OMP_NUM_THREADS=str(a.score_threads),MKL_NUM_THREADS=str(a.score_threads))
 if a.score_device=='cpu':score_env['CUDA_VISIBLE_DEVICES']=''
 with (log/f'{model}_test5000_score.log').open('a') as stream:
  subprocess.run(args,cwd=ROOT,check=True,stdout=stream,stderr=subprocess.STDOUT,
   env=score_env)
 print('Frozen generation and metrics complete',model,flush=True)

if __name__=='__main__':main()
