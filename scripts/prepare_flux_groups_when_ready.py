import time
from campaign import run,ROOT
while not (ROOT/'results/flux/search1024/bf16/nvidia-smi.txt').exists():time.sleep(5)
for label in ('activations','heldout_activations'):
 run(['scripts/prepare_flux_groups.py','--source',f'artifacts/calibration/flux/{label}',
      '--output',f'artifacts/calibration/flux_fused/{label}'],ROOT/f'artifacts/logs/flux_prepare_groups_{label}.log')
