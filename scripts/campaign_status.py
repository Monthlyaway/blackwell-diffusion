"""Read-only progress counts; final scientific validation is performed separately."""
import datetime
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None  # A concurrent metadata write is not a finished record.


def main():
    report = {'time': datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
              'count_note': 'PNG file counts only; complete final results require hash/metric validation.',
              'models': []}
    for model in ('sana', 'flux', 'pixart'):
        directory = ROOT / 'results' / model
        selection = read(directory / 'selection/confirm128.json')
        plan = read(directory / 'test5000/frozen_plan.json')
        status = {'model': model, 'confirmed_count': selection['sample_count'] if selection else 0,
                  'chosen': Path(selection['chosen_run']).name if selection else None,
                  'final_plan_frozen': plan is not None, 'final_runs': []}
        if plan:
            for stage in plan['runs']:
                folder = Path(stage['output'])
                metrics = read(folder / 'metrics.json')
                status['final_runs'].append({'method': folder.name,
                    'png_files': sum(1 for _ in (folder / 'images').glob('*.png')),
                    'target': plan['count'], 'scored_count': metrics.get('count', 0) if metrics else 0})
        report['models'].append(status)
    query = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
                            '--format=csv,noheader,nounits'], capture_output=True, text=True)
    report['gpu_compute_processes'] = query.stdout.strip().splitlines() if query.returncode == 0 else query.stderr.strip()
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
