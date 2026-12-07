"""Describe all MJHQ categories after final evaluation; never select configurations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('image_reward', 'clip_score', 'lpips', 'psnr')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=ROOT / 'results/reports/final5000/report.json')
    parser.add_argument('--model', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    manifest = ROOT / 'artifacts/data/test5000.json'
    rows = json.loads(manifest.read_text())
    ids = [row['id'] for row in rows]
    if len(ids) != 5000 or len(set(ids)) != 5000:
        raise ValueError('Require complete unique final5000 manifest')
    plan_record = next(p for p in report['plans'] if p['model'] == args.model)
    plan = json.loads(Path(plan_record['path']).read_text())
    if sha(plan_record['path']) != plan_record['sha256'] or sha(manifest) != plan['test_manifest_sha256']:
        raise ValueError('Frozen plan or manifest changed')
    sources, values = {}, {}
    for label in (args.candidate, args.baseline):
        record = next(r for r in report['records'] if r['model'] == args.model and r['label'] == label)
        path = Path(record['run']) / 'metrics.json'
        if record['quality_count'] != 5000 or sha(path) != record['metrics_sha256']:
            raise ValueError('Final metric artifact differs from validated report')
        data = json.loads(path.read_text())
        if data['scoring_request']['rows'] != rows:
            raise ValueError('Different final sample order or protocol')
        values[label] = {}
        for name in METRICS:
            metric = data['metrics'][name]
            samples = metric['per_sample']
            mapping = {sample['id']: float(sample['value']) for sample in samples}
            if metric['status'] != 'ok' or metric['count'] != 5000 or len(samples) != 5000 or set(mapping) != set(ids):
                raise ValueError('Incomplete paired metric')
            array = np.array([mapping[sample_id] for sample_id in ids], dtype=np.float64)
            if not np.isfinite(array).all():
                raise ValueError('Require finite native/native metrics; BF16 self-PSNR is infinite')
            if not np.isclose(array.mean(), float(metric['mean']), rtol=0, atol=1e-12):
                raise ValueError('Per-image mean mismatch')
            values[label][name] = array
        sources[label] = {'path': str(path), 'sha256': sha(path)}
    categories = sorted({row['category'] for row in rows})
    indices = {category: np.array([i for i, row in enumerate(rows) if row['category'] == category])
               for category in categories}
    if sum(len(index) for index in indices.values()) != 5000:
        raise ValueError('Categories must partition all final samples')
    records, overall = [], {}
    for name in METRICS:
        candidate, baseline = values[args.candidate][name], values[args.baseline][name]
        difference = candidate - baseline
        preferred_sign = -1 if name == 'lpips' else 1
        overall[name] = float(difference.mean())
        for category, index in indices.items():
            delta = difference[index]
            records.append({'category': category, 'metric': name, 'count': len(index),
                'candidate_mean': float(candidate[index].mean()), 'baseline_mean': float(baseline[index].mean()),
                'mean_difference': float(delta.mean()), 'sample_sd_difference': float(delta.std(ddof=1)),
                'weighted_contribution_to_overall_difference': float(delta.sum() / 5000),
                'paired_win_rate': float(np.mean(preferred_sign * delta > 0)),
                'preferred_direction': 'lower' if preferred_sign < 0 else 'higher'})
        reconstructed = sum(r['weighted_contribution_to_overall_difference'] for r in records if r['metric'] == name)
        if not np.isclose(reconstructed, overall[name], rtol=0, atol=1e-12):
            raise ValueError('Category contributions do not reconstruct overall difference')
    args.output.mkdir(parents=True, exist_ok=True)
    result = {'scope': 'Post-hoc descriptive analysis of all existing MJHQ categories; no selection or retuning',
        'model': args.model, 'candidate': args.candidate, 'baseline': args.baseline,
        'source_report': {'path': str(args.report), 'sha256': sha(args.report)},
        'manifest_sha256': sha(manifest), 'sources': sources, 'overall_differences': overall,
        'limitations': ['No category-level confidence intervals or significance claims.',
            'LPIPS/PSNR measure paired BF16 fidelity, not independent generation quality.',
            'No subgroup FID: overall FID is not an average of category FIDs.',
            'Category patterns do not identify a causal mechanism or alter frozen configurations.'],
        'checks': {'exact5000_partition': True, 'weighted_reconstruction': True,
                   'source_metrics_match_validated_report': True}, 'records': records}
    (args.output / 'categories.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    with (args.output / 'categories.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.5), sharey=True)
    for axis, name in zip(axes, METRICS):
        selected = [r for r in records if r['metric'] == name]
        delta = np.array([r['mean_difference'] for r in selected])
        direction = -1 if name == 'lpips' else 1
        colors = ['#0072b2' if direction * value >= 0 else '#d55e00' for value in delta]
        axis.barh(np.arange(len(categories)), delta, color=colors)
        axis.axvline(0, color='0.25', linewidth=.8)
        axis.set_title(name + (' ↓' if direction < 0 else ' ↑'))
        axis.set_xlabel('Candidate − baseline')
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.grid(axis='x', alpha=.2)
        axis.set_axisbelow(True)
    axes[0].set_yticks(np.arange(len(categories)), [f'{c} (n={len(indices[c])})' for c in categories])
    axes[0].invert_yaxis()
    fig.suptitle(f'{args.model}: {args.candidate} − {args.baseline} · all 5,000 test images', fontsize=13)
    fig.text(.5, .035, 'Post-hoc descriptive means; no category-level significance claim. Each panel uses its own metric units.\n'
             'Blue: direction preferred by the metric; orange: opposite. LPIPS/PSNR refer to BF16 fidelity.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .10, 1, .94))
    for suffix in ('png', 'pdf'):
        fig.savefig(args.output / f'categories.{suffix}', dpi=180)
    plt.close(fig)
    print(json.dumps({'output': str(args.output), 'categories': len(categories), 'count': len(rows),
                      'overall_differences': overall, 'checks': result['checks']}, indent=2))


if __name__ == '__main__':
    main()
