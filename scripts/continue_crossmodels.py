"""Continue concrete native cross-model experiments after initial PixArt coverage."""
import time,json
from campaign import run,ROOT
last=ROOT/'results/pixart/search1024/svd_iter_r8/nvidia-smi.txt'
while not last.exists():time.sleep(10)
time.sleep(3)
for method in ('i7_static_mse_mix','i7_combined_ff','i7_combined_outputs','i7_ridge_kv'):
 run(['scripts/run_experiments.py','generate','--model','pixart','--manifest','artifacts/data/search.json',
  '--limit',32,'--resolution',1024,'--backend','native','--state-dir',f'artifacts/calibration/pixart/{method}',
  '--output',f'results/pixart/search1024/{method}'],ROOT/f'artifacts/logs/pixart_search_{method}.log')
# Finish any remaining mixed-source refinement only after the CPU owner exits.
for pid in json.loads((ROOT/"artifacts/ridge_mixed_workers.json").read_text()):
 while True:
  try:active=(__import__("pathlib").Path("/proc")/str(pid)/"cmdline").read_bytes()
  except FileNotFoundError:break
  if b"scripts/refine_ridge_mixed.py" not in active:break
  time.sleep(10)
run(['scripts/refine_ridge_mixed.py','--activations','artifacts/calibration/pixart/activations',
 '--heldout-activations','artifacts/calibration/pixart/heldout_activations','--baseline','artifacts/calibration/pixart/svd_iter_r32',
 '--output','artifacts/calibration/pixart/i2_mixed_selected','--device','cuda'],ROOT/'artifacts/logs/ridge_mixed_final.log')
run(['scripts/run_experiments.py','generate','--model','pixart','--manifest','artifacts/data/search.json',
 '--limit',32,'--resolution',1024,'--backend','native','--state-dir','artifacts/calibration/pixart/i2_mixed_selected',
 '--output','results/pixart/search1024/i2_mixed_selected'],ROOT/'artifacts/logs/pixart_search_i2_mixed_selected.log')
# Validate the newest concrete hypotheses before lengthy model transfer.
for method in ('i2_discrete_probe_v1','i4_token_text_kv','i5_joint_output','i3_mixed_selected','i3_reference_mixed_selected','i2_discrete_mixed','i7_mixed_best'):
 state=ROOT/f'artifacts/calibration/pixart/{method}'
 while len(list(state.glob('*.pt')))!=280:time.sleep(10)
 run(['scripts/run_experiments.py','generate','--model','pixart','--manifest','artifacts/data/search.json',
  '--limit',32,'--resolution',1024,'--backend','native','--state-dir',str(state),
  '--output',f'results/pixart/search1024/{method}'],ROOT/f'artifacts/logs/pixart_search_{method}.log')
run(['scripts/benchmark_batching.py','--model','pixart'],ROOT/'artifacts/logs/pixart_batching.log')
for label in ('activations','heldout_activations'):
 run(['scripts/prepare_flux_groups.py','--source',f'artifacts/calibration/flux/{label}',
      '--output',f'artifacts/calibration/flux_fused/{label}'],ROOT/f'artifacts/logs/flux_prepare_groups_{label}.log')
methods=['svd_iter_r32','i1_combined','i3_output_mse']
run(['scripts/calibrate_layers.py','--activations','artifacts/calibration/flux_fused/activations',
 '--heldout-activations','artifacts/calibration/flux_fused/heldout_activations','--model','flux_fused',
 '--device','cuda','--methods',*methods,'--fail-fast','--compact-artifacts'],ROOT/'artifacts/logs/flux_fused_calibration.log')
run(['scripts/validate_flux_fused.py','numeric','--groups','artifacts/calibration/flux_fused/activations',
 '--holdout','artifacts/calibration/flux_fused/heldout_activations','--states','artifacts/calibration/flux_fused/svd_iter_r32',
 '--all-groups','--output','results/flux_fused_numeric_svd_r32.json'],ROOT/'artifacts/logs/flux_fused_numeric.log')
for method in methods:
 run(['scripts/run_experiments.py','generate','--model','flux','--manifest','artifacts/data/search.json',
 '--limit',32,'--resolution',1024,'--backend','native','--state-dir',f'artifacts/calibration/flux_fused/{method}',
 '--native-checkpoint','artifacts/models/flux_native/svdq-fp4_r32-flux.1-schnell.safetensors',
 '--activation-groups','artifacts/calibration/flux_fused/activations','--output',f'results/flux/search1024/custom_{method}'],
 ROOT/f'artifacts/logs/flux_search_custom_{method}.log')
run(['scripts/calibrate_layers.py','--activations','artifacts/calibration/sana/activations',
 '--heldout-activations','artifacts/calibration/sana/heldout_activations','--model','sana',
 '--device','cuda','--methods','naive',*methods,'--fail-fast','--compact-artifacts'],ROOT/'artifacts/logs/sana_calibration.log')
for method in ['naive',*methods]:
 run(['scripts/run_experiments.py','generate','--model','sana','--manifest','artifacts/data/search.json',
 '--limit',32,'--resolution',1024,'--backend','native','--state-dir',f'artifacts/calibration/sana/{method}',
 '--output',f'results/sana/search1024/{method}'],ROOT/f'artifacts/logs/sana_search_{method}.log')
print('CROSSMODEL SEARCH COMPLETE; evaluate and freeze candidates next',flush=True)
