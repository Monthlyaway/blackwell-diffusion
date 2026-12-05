"""CPU-only search scoring watcher; requires a current full completion snapshot.

Does not score test5000 or incomplete/stale/invalid generation runs. Each run is
scored in an isolated child so models release memory when no score is pending.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def ready(run: Path, rows: list[dict]) -> tuple[bool, str]:
    needed = [run / name for name in ('config.json', 'manifest.json', 'samples.jsonl', 'nvidia-smi.txt')]
    if any(not path.is_file() for path in needed):
        return False, 'missing generation metadata or completion snapshot'
    config = json.loads(needed[0].read_text())
    if config.get('valid_for_quality_comparison') is False:
        return False, 'explicitly invalid generation'
    if config.get('action') != 'generate' or config.get('benchmark_scope') == 'test5000':
        return False, 'not search generation'
    manifest = json.loads(needed[1].read_text())
    registry = {row['filename']: row for row in manifest}
    if len(registry) != len(manifest) or config.get('sample_count') != len(manifest):
        return False, 'generation manifest count mismatch'
    if any(row.get('split') != 'search' for row in manifest):
        return False, 'non-search rows in generation manifest'
    if any(registry.get(row['filename']) != row for row in rows):
        return False, 'canonical search subset mismatch or incomplete registry'
    # Require the whole recorded run complete, not just the requested prefix.
    images = [run / 'images' / (row['filename'] + '.png') for row in manifest]
    if any(not image.is_file() for image in images):
        return False, 'not all registered images exist'
    records = [json.loads(line) for line in needed[2].read_text().splitlines() if line.strip()]
    records_by_name = {row['filename']: row for row in records}
    if len(records_by_name) != len(records) or set(records_by_name) != set(registry):
        return False, 'timing records differ from generation registry'
    if any(records_by_name[name]['seed'] != row['seed'] for name, row in registry.items()):
        return False, 'timing seed mismatch'
    if needed[3].stat().st_mtime_ns < max(path.stat().st_mtime_ns for path in needed[:3] + images):
        return False, 'completion snapshot predates generation outputs'
    return True, 'complete'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--manifest', type=Path, default=ROOT/'artifacts/data/search.json')
    p.add_argument('--limit', type=int, default=32)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--interval', type=float, default=15.)
    p.add_argument('--stop-file', type=Path)
    p.add_argument('--once', action='store_true')
    a = p.parse_args()
    rows = json.loads(a.manifest.read_text())[:a.limit]
    if not rows or any(row.get('split') != 'search' for row in rows):
        raise ValueError('Watcher accepts a nonempty search subset only')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=str(a.threads),
               MKL_NUM_THREADS=str(a.threads), PYTHONPATH=str(ROOT/'src'))
    signatures = {}
    while True:
        for run in sorted(a.root.iterdir()):
            if not run.is_dir():
                continue
            try:
                valid, reason = ready(run, rows)
                reference_ready, reference_reason = ready(a.reference, rows)
                if not valid or not reference_ready:
                    continue
                paths = [run/'config.json', run/'nvidia-smi.txt', a.reference/'config.json',
                         a.reference/'nvidia-smi.txt', ROOT/'src/blackwell_quant/evaluation.py']
                paths += [source/'images'/(row['filename']+'.png') for source in [run,a.reference] for row in rows]
                signature = tuple((path.stat().st_size, path.stat().st_mtime_ns) for path in paths)
                if signatures.get(run) == signature:
                    continue
                command = [sys.executable, str(ROOT/'scripts/score_runs.py'), '--runs', str(run),
                    '--reference', str(a.reference), '--manifest', str(a.manifest), '--limit', str(a.limit),
                    '--device', 'cpu', '--threads', str(a.threads)]
                print('SCORE complete search run', run, flush=True)
                subprocess.run(command, cwd=ROOT, env=env, check=True)
                signatures[run] = signature
            except Exception as error:
                print('REJECT/RETRY', run, type(error).__name__, str(error), flush=True)
        if a.once or (a.stop_file and a.stop_file.exists()):
            break
        time.sleep(a.interval)


if __name__ == '__main__':
    main()
