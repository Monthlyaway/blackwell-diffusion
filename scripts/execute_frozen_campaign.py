"""Serially benchmark and execute already frozen official5000 model plans."""
import argparse
import json
from pathlib import Path

from campaign import ROOT, run
from confirm_survivors import active


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', choices=['pixart', 'sana', 'flux'], default=['sana', 'flux', 'pixart'])
    a = p.parse_args()
    if any(active(s) for s in ['continue_crossmodels.py', 'continue_refinements.py', 'complete_confirmation.py', 'score_watch.py']):
        raise RuntimeError('Finish search generation, confirmation and prefix scorers first')
    plans, benchmarks = [], []
    for model in a.models:
        output = ROOT / f'results/{model}/test5000'
        plan_path = output / 'frozen_plan.json'
        plan = json.loads(plan_path.read_text())
        if plan['model'] != model or plan['count'] != 5000 or plan['test_scores_used_for_selection']:
            raise ValueError('Invalid frozen plan')
        sources = [Path(stage['source_run']) for stage in plan['runs']]
        benchmark = ROOT / f'results/{model}/benchmark_frozen.json'
        # Reuse completed real timing evidence only when its source configs and
        # repetitions are unchanged. Partial timing reports are rerun.
        from batching_evidence import sha
        valid_timing = False
        if benchmark.exists():
            saved = json.loads(benchmark.read_text())
            valid_timing = ({x['source_run'] for x in saved['runs']} == {str(s) for s in sources}
                            and all(x['measured_calls'] >= 10 and x['warmup_calls'] >= 3
                                    and sha(Path(x['source_run']) / 'config.json') == x['source_config_sha256']
                                    for x in saved['runs']))
        if not valid_timing:
            run(['scripts/benchmark_frozen_runs.py', '--runs', *sources, '--output', benchmark],
                ROOT / f'artifacts/logs/{model}_benchmark_frozen.log')
        run(['scripts/run_frozen_evaluation.py', '--selection', plan['selection'], '--bf16-run', sources[0],
             '--controls', *sources[1:], '--output', output, '--score-device', plan['score_device'],
             '--batch-size', plan['batch_size'], '--execute'], ROOT / f'artifacts/logs/{model}_frozen_execution.log')
        plans.append(plan_path)
        benchmarks.append(benchmark)
        run(['scripts/report_final.py', '--plans', *plans, '--benchmarks', *benchmarks,
             '--output', ROOT / 'results/reports/final5000'], ROOT / 'artifacts/logs/final5000_report.log')
        print('COMPLETED actual5000 generation, scoring, timing and report:', model, flush=True)


if __name__ == '__main__':
    main()
