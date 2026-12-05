"""CPU-only preparation alongside the single owned GPU campaign."""
import time
from campaign import run,ROOT
while len(list((ROOT/'artifacts/calibration/pixart/i6_spatial').glob('*.pt')))<280:time.sleep(10)
run(['scripts/compose_modules.py','--baseline','artifacts/calibration/pixart/svd_iter_r32',
 '--replacement','artifacts/calibration/pixart/i4_token','--layer-regex',r'\.attn2\.to_[kv]$',
 '--output','artifacts/calibration/pixart/i4_token_text_kv'],ROOT/'artifacts/logs/pixart_compose_i4_text.log')
run(['scripts/refine_permutation.py','--states','artifacts/calibration/pixart/i5_magnitude',
 '--activations','artifacts/calibration/pixart/activations',
 '--heldout-activations','artifacts/calibration/pixart/heldout_activations',
 '--output','artifacts/calibration/pixart/i5_joint_output','--device','cpu','--threads','4'],
 ROOT/'artifacts/logs/pixart_i5_joint_output.log')
print('CPU followup candidates complete',flush=True)
