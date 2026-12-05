"""Execute fixed official MJHQ test5000 after I7 search confirmation.

A concrete plan is written and hashed before any test image is generated. The
chosen configuration and requested controls are immutable; no test metric
changes this list. Text encoding uses the original provenance, including an
explicit PixArt encoder override when applicable.
"""
import argparse, hashlib, importlib.metadata, json, os, subprocess
from pathlib import Path
import torch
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
 a=p.parse_args()
 selected=json.loads(a.selection.read_text())
 if (selected['stage'] not in ('confirm','independent_confirm') or selected['held_out_test_used_for_selection']
     or selected['sample_count']<128):
  raise ValueError('Require completed I7 search confirmation with no test use')
 source_runs=list(dict.fromkeys([a.bf16_run.resolve(),Path(selected['baseline_run']).resolve(),
  Path(selected['chosen_run']).resolve(),*[f.resolve() for f in a.controls]]))
 configs=[json.loads((f/'config.json').read_text()) for f in source_runs]
 frozen={str(Path(item['run']).resolve()):item['config'] for item in selected['ranking']}
 frozen_keys=('model','resolution','denoising_steps','state_dir','state_fingerprint','backend','execution_kind',
  'execution_system','native_checkpoint_sha256','activation_groups','runtime_sha256','encoder_provenance','torch','diffusers')
 for source,config in zip(source_runs,configs):
  if str(source) in (str(Path(selected['baseline_run']).resolve()),str(Path(selected['chosen_run']).resolve())):
   previous=frozen[str(source)]
   if any(config.get(key)!=previous.get(key) for key in frozen_keys):raise ValueError('Confirmed candidate changed after selection')
 reference=configs[0]
 if reference['execution_kind']!='bf16':raise ValueError('BF16 control is required')
 actual_runtime={name:sha256_file(ROOT/'src/blackwell_quant'/name) for name in reference['runtime_sha256']}
 actual_versions={'torch':str(torch.__version__),'diffusers':importlib.metadata.version('diffusers')}
 shared=('model','resolution','denoising_steps','encoder_provenance','runtime_sha256','torch','diffusers','timing_scope')
 for source,config in zip(source_runs,configs):
  if any(config.get(key)!=reference.get(key) for key in shared):raise ValueError(f'Protocol differs: {source}')
  if config['runtime_sha256']!=actual_runtime or any(config[key]!=v for key,v in actual_versions.items()):
   raise ValueError('Runtime changed since search; rerun matched search before final test')
  if state_fingerprint(config.get('state_dir'))!=config.get('state_fingerprint'):raise ValueError('State changed since search')
  checkpoint=config.get('native_checkpoint')
  if checkpoint and sha256_file(Path(checkpoint))!=config.get('native_checkpoint_sha256'):
   raise ValueError('Native checkpoint changed')
 model=reference['model'];manifest=ROOT/'artifacts/data/test5000.json'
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
  'latency_note':'Generation timings include recorded pipeline scope; dedicated quiet-host benchmark remains a separate measurement.'}
 a.output.mkdir(parents=True,exist_ok=True);plan_path=a.output/'frozen_plan.json'
 if plan_path.exists() and json.loads(plan_path.read_text())!=plan:raise ValueError('Existing frozen plan differs')
 plan_path.write_text(json.dumps(plan,indent=2,ensure_ascii=False))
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
   '--backend',config['backend'],'--output',stage['output']]
  for key in ('state_dir','native_checkpoint','activation_groups'):
   if config.get(key):args+=['--'+key.replace('_','-'),config[key]]
  run(args,log/f'{model}_test5000_{Path(stage["output"]).name}.log')
 args=[str(ROOT/'.venv/bin/python'),'scripts/score_runs.py','--runs',*[s['output'] for s in stages],
  '--manifest',str(manifest),'--reference',stages[0]['output'],'--device','cpu','--threads',str(a.score_threads),
  '--metrics',*plan['metrics']]
 with (log/f'{model}_test5000_score.log').open('a') as stream:
  subprocess.run(args,cwd=ROOT,check=True,stdout=stream,stderr=subprocess.STDOUT,
   env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS=str(a.score_threads),MKL_NUM_THREADS=str(a.score_threads)))
 print('Frozen generation and metrics complete',model,flush=True)

if __name__=='__main__':main()
