"""Expand measured search32 survivors to the original search128, then confirm.

Run only after the initial GPU queues and all score watchers have exited. The
held-out test is never generated or scored here. The full initial search report
and metadata snapshot are preserved before extending shared run directories.
"""
import argparse,json,os,shutil,subprocess,sys
from pathlib import Path
from campaign import ROOT,run
from report_search import verified
from select_candidates import rank_candidates


def active(script):
 for proc in Path('/proc').iterdir():
  if not proc.name.isdigit():continue
  try:args=(proc/'cmdline').read_bytes().split(b'\0')
  except (FileNotFoundError,PermissionError,ProcessLookupError):continue
  if len(args)>1 and Path(args[1].decode(errors='ignore')).name==script:return True
 return False


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--model',choices=['pixart','sana','flux'],required=True)
 p.add_argument('--top-k',type=int,default=4)
 p.add_argument('--score-device',choices=['cpu','cuda'],default='cuda')
 p.add_argument('--source-root',type=Path,help='Optional already scored32 directory with a different batching protocol')
 p.add_argument('--selection-output',type=Path)
 a=p.parse_args();model=a.model
 if a.score_device=='cuda':
  from batching_evidence import sha
  validation=json.loads((ROOT/'results/cuda_metric_validation.json').read_text())
  if validation.get('status')!='ok' or validation['provenance']['evaluation_source_sha256']!=sha(ROOT/'src/blackwell_quant/evaluation.py'):
   raise ValueError('CUDA confirmation requires current successful CPU/CUDA metric validation')
 if any(active(s) for s in ['continue_crossmodels.py','continue_refinements.py','score_watch.py']):
  raise RuntimeError('Wait for initial GPU queues and score watchers to exit')
 directory=a.source_root.resolve() if a.source_root else ROOT/f'results/{model}/search1024';manifest=ROOT/'artifacts/data/search.json'
 rows=json.loads(manifest.read_text());canonical={r['id']:r for r in rows}
 if len(rows)!=128:raise ValueError('This confirmation uses the original fixed128 search pool')
 baseline=directory/('custom_svd_iter_r32' if model=='flux' else 'svd_iter_r32')
 output=a.selection_output if a.selection_output else ROOT/f'results/{model}/selection';output.mkdir(parents=True,exist_ok=True)
 screening=output/'screen32.json';confirmation=output/'confirm128.json'
 if not screening.exists():
  candidates=[];completed=[];excluded=[]
  for folder in sorted(directory.iterdir()):
   if not folder.is_dir() or not (folder/'nvidia-smi.txt').exists():continue
   config=json.loads((folder/'config.json').read_text())
   if config.get('valid_for_quality_comparison') is False:continue
   # Early diagnostic outputs can have a GPU snapshot but fewer than the
   # required screening images (e.g. the obsolete eight-image FLUX kernel
   # probe). Preserve them without treating them as completed candidates.
   if config.get('sample_count',0)<32:
    excluded.append({'run':str(folder),'sample_count':config.get('sample_count'),
                     'reason':'Incomplete diagnostic subset, below required32 screening images'})
    continue
   data=verified(folder,canonical)
   if data['metrics']['image_reward']['count']!=32:raise ValueError('Expected complete32 initial score: '+str(folder))
   completed.append(folder)
   if config['execution_kind']=='native':candidates.append(folder)
  result=rank_candidates(candidates,baseline,manifest,'metrics.json','screen',a.top_k,None,20261205,10000)
  result['candidate_eligibility']='Native quantized configurations; BF16 is a quality/cost control, not an I7 quantization choice'
  result['screening_exclusions']=excluded
  snapshot=output/'screen32_metadata';snapshot.mkdir()
  for folder in completed:
   target=snapshot/folder.name;target.mkdir()
   for filename in ['config.json','manifest.json','samples.jsonl','metrics.json','nvidia-smi.txt']:
    shutil.copy2(folder/filename,target/filename)
  report=ROOT/f'results/reports/{model}_search1024'
  if report.exists():shutil.copytree(report,output/'screen32_report')
  screening.write_text(json.dumps(result,indent=2))
 else:result=json.loads(screening.read_text())
 survivors=list(dict.fromkeys([Path(s) for s in result['survivors']]+[baseline]))
 controls=[directory/'bf16']
 if model=='pixart':controls.append(directory/'svd_iter_r32+gptq')
 if model=='flux':
  # Only screened, verified controls can enter confirmation. Incomplete older
  # checkpoints in this directory may have a different generation runtime.
  controls += [Path(item['run']) for item in result['ranking']
               if item['config'].get('native_checkpoint') and not item['config'].get('state_dir')]
 expanded=list(dict.fromkeys(controls+survivors))
 for folder in expanded:
  config=json.loads((folder/'config.json').read_text())
  command=['scripts/run_experiments.py','generate','--model',model,'--manifest',manifest,
   '--resolution',config['resolution'],'--steps',config['denoising_steps'],'--backend',config['backend'],
   '--batch-size',config.get('generation_batch_size',1),'--output',folder]
  for key in ['state_dir','native_checkpoint','activation_groups']:
   if config.get(key):command+=['--'+key.replace('_','-'),config[key]]
  run(command,ROOT/f'artifacts/logs/{model}_confirm128_{folder.name}.log')
 command=[sys.executable,'scripts/score_runs.py','--runs',*map(str,expanded),'--manifest',str(manifest),
          '--reference',str(directory/'bf16'),'--device',a.score_device,'--threads','4']
 score_env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
 if a.score_device=='cpu':score_env['CUDA_VISIBLE_DEVICES']=''
 with (ROOT/f'artifacts/logs/{model}_confirm128_score.log').open('a') as stream:
  subprocess.run(command,cwd=ROOT,check=True,stdout=stream,stderr=subprocess.STDOUT,
   env=score_env)
 confirmed=rank_candidates(survivors,baseline,manifest,'metrics.json','confirm',a.top_k,screening,20261205,10000)
 confirmed['confirmation_scoring_device']=a.score_device
 confirmation.write_text(json.dumps(confirmed,indent=2))
 (output/'expanded_controls.json').write_text(json.dumps([str(f) for f in controls],indent=2))
 print(json.dumps({'model':model,'confirmed':str(confirmation),'chosen':confirmed['chosen_run'],
                   'count':confirmed['sample_count'],'test_used':False}),flush=True)

if __name__=='__main__':main()
