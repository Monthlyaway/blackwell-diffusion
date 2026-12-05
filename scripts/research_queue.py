"""Exploration GPU queue; execution evidence remains in individual stage outputs.

Root can select the next stage after each measurement. This queue never
interprets local reconstruction or synthetic checks as final image quality.
"""
import argparse
from campaign import run, ROOT

METHODS = {
    'baseline': ['naive_unsmoothed', 'naive', 'svd_iter_r32', 'naive_gptq', 'svd_iter_r32+gptq'],
    'weighted': ['i1_activation', 'i1_error', 'i1_combined', 'i2_ridge'],
    'scales': ['i3_four_over_six', 'i3_weight_mse', 'i3_output_mse'],
    'online': ['i4_tensor', 'i4_token', 'i4_group4', 'i4_group', 'i4_group64', 'i5_magnitude', 'i5_temporal', 'i5_correlation', 'i6_spatial'],
    'ranks': ['svd_iter_r16', 'svd_iter_r8'],
}
p=argparse.ArgumentParser()
p.add_argument('stage',choices=list(METHODS))
p.add_argument('--model', choices=['pixart','sana','flux'], default='pixart')
p.add_argument('--count',type=int,default=32)
p.add_argument('--resolution',type=int,default=1024)
p.add_argument('--calibration-only', action='store_true')
a=p.parse_args()
methods=METHODS[a.stage]
log=ROOT/'artifacts/logs'
run(['scripts/calibrate_layers.py','--activations',f'artifacts/calibration/{a.model}/activations',
     '--heldout-activations',f'artifacts/calibration/{a.model}/heldout_activations',
     '--model',a.model,'--device','cuda','--methods',*methods,'--fail-fast','--compact-artifacts'],log/f'{a.model}_calibrate_{a.stage}.log')
if not a.calibration_only:
    for method in methods:
        run(['scripts/run_experiments.py','generate','--model',a.model,'--manifest','artifacts/data/search.json',
             '--limit',a.count,'--resolution',a.resolution,'--backend','native',
             '--state-dir',f'artifacts/calibration/{a.model}/{method}',
             '--output',f'results/{a.model}/search{a.resolution}/{method}'],log/f'{a.model}_search_{method}.log')
