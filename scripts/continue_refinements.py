"""Serial GPU continuation after cross-model initial exploration, not final test."""
import argparse,hashlib,json,time
from pathlib import Path
from campaign import run,ROOT

def active(script):
 for proc in Path('/proc').iterdir():
  if not proc.name.isdigit():continue
  try:args=(proc/'cmdline').read_bytes().split(b'\0')
  except (FileNotFoundError,PermissionError,ProcessLookupError):continue
  if len(args)>1 and args[1].decode(errors='ignore')==script:return True
 return False

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--resume-after-cuda-validation',action='store_true')
args=parser.parse_args()
last=ROOT/'results/sana/search1024/i3_output_mse/nvidia-smi.txt'
while not last.exists() or active('scripts/continue_crossmodels.py'):time.sleep(10)
if args.resume_after_cuda_validation:
 validation=json.loads((ROOT/'results/cuda_metric_validation.json').read_text())
 if validation.get('status')!='ok':raise ValueError('Require completed CUDA metric validation')
 for key,path in [('script_sha256','scripts/validate_cuda_metrics.py'),('evaluation_source_sha256','src/blackwell_quant/evaluation.py')]:
  if validation['provenance'][key]!=hashlib.sha256((ROOT/path).read_bytes()).hexdigest():raise ValueError('CUDA validation source changed')
 from report_search import verified
 canonical={r['id']:r for r in json.loads((ROOT/'artifacts/data/search.json').read_text())}
 for method in ('i2_discrete_text_kv','i2_discrete_ff_out'):
  verified(ROOT/f'results/pixart/search1024/{method}',canonical)
else:
 run(['scripts/diagnose_native_objective.py'],ROOT/'artifacts/logs/native_objective_diagnostic.log')
 for method in ('i2_discrete_text_kv','i2_discrete_ff_out'):
  run(['scripts/run_experiments.py','generate','--model','pixart','--manifest','artifacts/data/search.json',
  '--limit',32,'--resolution',1024,'--state-dir',f'artifacts/calibration/pixart/{method}',
  '--output',f'results/pixart/search1024/{method}'],ROOT/f'artifacts/logs/pixart_search_{method}.log')
 run(['scripts/validate_cuda_metrics.py'],ROOT/'artifacts/logs/cuda_metric_validation.log')
run(['scripts/run_experiments.py','generate','--model','pixart','--manifest','artifacts/data/search.json',
 '--limit',32,'--resolution',1024,'--state-dir','artifacts/calibration/pixart/i5_joint_exact_v2',
 '--output','results/pixart/search1024/i5_joint_exact_v2'],ROOT/'artifacts/logs/pixart_search_i5_joint_exact_v2.log')
run(['scripts/refine_global_phase.py','--baseline','artifacts/calibration/pixart/svd_iter_r32',
 '--activations','artifacts/calibration/pixart/activations','--heldout-activations','artifacts/calibration/pixart/heldout_activations',
 '--output-root','artifacts/calibration/pixart','--device','cuda'],ROOT/'artifacts/logs/pixart_global_phase_calibration.log')
for phase in ('1p125','1p25','1p5','1p75'):
 method='i3_global_phase_'+phase
 run(['scripts/run_experiments.py','generate','--model','pixart','--manifest','artifacts/data/search.json',
 '--limit',32,'--resolution',1024,'--state-dir',f'artifacts/calibration/pixart/{method}',
 '--output',f'results/pixart/search1024/{method}'],ROOT/f'artifacts/logs/pixart_search_{method}.log')
for model in ('sana','flux'):
 run(['scripts/benchmark_batching.py','--model',model],ROOT/f'artifacts/logs/{model}_batching.log')
for model in ('pixart','sana','flux'):
 args=['scripts/run_experiments.py','encode','--model',model,'--manifest','artifacts/data/search.json']
 provenance=json.loads((ROOT/f'artifacts/embeddings/{model}/provenance.json').read_text())
 if provenance.get('encoder_override'):args+=['--encoder-override',provenance['encoder_override']]
 run(args,ROOT/f'artifacts/logs/{model}_encode_search128.log')
print('REFINEMENT SEARCH COMPLETE; choose survivors for search128 next',flush=True)
