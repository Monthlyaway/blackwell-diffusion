"""Finish search reports and confirm the predeclared survivors on search128.

This driver never reads test scores or starts test generation. It waits for the
single-GPU refinement queue and all prefix32 scorers before expanding runs.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from campaign import ROOT, run
from confirm_survivors import active


def main():
    while active('continue_crossmodels.py') or active('continue_refinements.py'):
        time.sleep(15)
    # A failed queue must not silently turn into an incomplete search campaign.
    phase_names = ['i3_global_phase_' + x for x in ('1p125', '1p25', '1p5', '1p75')]
    required = ['i5_joint_exact_v2', 'i2_discrete_text_kv', 'i2_discrete_ff_out', *phase_names]
    from score_watch import ready
    from blackwell_quant.runtime import encoder_cache_key
    rows = json.loads((ROOT / 'artifacts/data/search.json').read_text())
    for name in required:
        folder = ROOT / 'results/pixart/search1024' / name
        complete, reason = ready(folder, rows[:32])
        if not complete:
            raise ValueError(f'Refinement queue incomplete: {name}: {reason}')
    for model in ('pixart', 'sana', 'flux'):
        if any(not (ROOT / 'artifacts/embeddings' / model / (encoder_cache_key(r) + '.pt')).exists() for r in rows):
            raise ValueError('Search128 encoding incomplete: ' + model)
    # Stop prefix32 watchers before any directory/config is expanded to128.
    (ROOT / 'artifacts/stop_score_watch').touch()
    while active('score_watch.py'):
        time.sleep(5)
    for model in ('pixart', 'sana', 'flux'):
        # One final pass handles candidates completed just before the stop.
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(ROOT / 'src'),
                   OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
        with (ROOT / f'artifacts/logs/{model}_score32_final.log').open('a') as stream:
            subprocess.run([sys.executable, 'scripts/score_watch.py', '--root', f'results/{model}/search1024',
                            '--reference', f'results/{model}/search1024/bf16', '--threads', '4', '--once'],
                           cwd=ROOT, env=env, check=True, stdout=stream, stderr=subprocess.STDOUT)
        baselines = {'pixart': ['svd_iter_r32', 'svd_iter_r32+gptq'],
                     'sana': ['svd_iter_r32', 'naive'],
                     'flux': ['custom_svd_iter_r32', 'official_native_v2']}[model]
        run(['scripts/report_search.py', '--root', f'results/{model}/search1024', '--baselines', *baselines,
             '--output', f'results/reports/{model}_search1024'], ROOT / f'artifacts/logs/{model}_report32_final.log')
    # Declare the breadth before seeing any additional image scores.
    for model, top_k in [('pixart', 8), ('sana', 4), ('flux', 4)]:
        run(['scripts/confirm_survivors.py', '--model', model, '--top-k', top_k],
            ROOT / f'artifacts/logs/{model}_confirmation.log')
    print('SEARCH128 CONFIRMATION COMPLETE; inspect and freeze before test5000', flush=True)


if __name__ == '__main__':
    main()
