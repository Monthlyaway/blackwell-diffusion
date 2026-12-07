"""Continue real-model work serially after the already running weighted queue."""
from pathlib import Path
import os,time
from campaign import run,ROOT
weighted=ROOT/'results/pixart/search1024/i2_ridge'
while not (weighted/'nvidia-smi.txt').exists():
 print('WAIT weighted real images',flush=True);time.sleep(10)
time.sleep(3)
run(['scripts/check_scale_vectorization.py','--device','cuda'],ROOT/'artifacts/logs/scale_vectorization_cuda.log')
run(['scripts/prepare_model.py','--model','flux'],ROOT/'artifacts/logs/flux_prepare.log')
for stage in ('scales','online','ranks'):
 run(['scripts/research_queue.py',stage,'--model','pixart','--resolution',1024],ROOT/f'artifacts/logs/pixart_{stage}_queue.log')
for label in ('activations','heldout_activations'):
 run(['scripts/prepare_flux_groups.py','--source',f'artifacts/calibration/flux/{label}',
      '--output',f'artifacts/calibration/flux_fused/{label}'],ROOT/f'artifacts/logs/flux_prepare_groups_{label}.log')
print('EXPLORATION STAGES COMPLETE; evaluate results before next candidates',flush=True)
