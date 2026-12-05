"""Freeze test5000 plans from completed search128 without reading test scores.

Each model keeps BF16, its SVD control, and its I7 winner. Additional controls
are GPTQ (PixArt), rank-zero quantization (SANA), and official weights (FLUX).
The highest-ranked new method is also included if the winner is a control.
PixArt additionally retains full discrete I2: search128 showed improved paired
BF16 fidelity without established preference gain, motivating an independent
FID/fidelity check. This does not change the ImageReward-based I7 choice.
"""
import argparse
import json
from pathlib import Path

from campaign import ROOT, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', choices=['pixart', 'sana', 'flux'], default=['pixart', 'sana', 'flux'])
    a = p.parse_args()
    for model in a.models:
        selection = ROOT / f'results/{model}/selection/confirm128.json'
        selected = json.loads(selection.read_text())
        if selected['stage'] != 'confirm' or selected['sample_count'] != 128 or selected['held_out_test_used_for_selection']:
            raise ValueError('Require original128 confirmation: ' + model)
        base = ROOT / f'results/{model}/search1024'
        control_name = {'pixart': 'svd_iter_r32+gptq', 'sana': 'naive', 'flux': 'official_native_v2'}[model]
        controls = [base / control_name]
        novel = [Path(item['run']) for item in selected['ranking']
                 if Path(item['run']).name.startswith(('i', 'custom_i'))]
        if not novel:
            raise ValueError('Confirmation contains no evaluated new method: ' + model)
        # Ranking comes solely from search128; no test score is inspected here.
        controls.append(novel[0])
        if model == 'pixart':
            controls.append(base / 'i2_discrete_mixed')
        from report_search import verified
        canonical = {r['id']: r for r in json.loads((ROOT / 'artifacts/data/search.json').read_text())}
        for source in [base / 'bf16', *controls]:
            evidence = verified(source, canonical)
            if evidence['metrics']['image_reward']['count'] != 128:
                raise ValueError('Final control lacks complete128 quality evidence: ' + str(source))
        output = ROOT / f'results/{model}/test5000'
        run(['scripts/run_frozen_evaluation.py', '--selection', selection, '--bf16-run', base / 'bf16',
             '--controls', *controls, '--output', output, '--score-device', 'cuda', '--batch-size', 1],
            ROOT / f'artifacts/logs/{model}_freeze_plan.log')
        plan = json.loads((output / 'frozen_plan.json').read_text())
        print(json.dumps({'model': model, 'winner': selected['chosen_run'], 'runs': [x['source_run'] for x in plan['runs']],
                          'test_generated': False, 'policy': __doc__}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
