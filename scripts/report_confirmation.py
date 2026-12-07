"""Describe search128 confirmation and its newly generated96 prompts.

This report does not choose a model. The predeclared full128 selection remains
authoritative, and neither subset is the independent final test.
"""
import argparse
import hashlib
import json
from pathlib import Path

from blackwell_quant.evaluation import paired_score_difference
from campaign import ROOT


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', choices=['pixart', 'sana', 'flux'], default=['pixart', 'sana', 'flux'])
    a = p.parse_args()
    for model in a.models:
        folder = ROOT / f'results/{model}/selection'
        selection = json.loads((folder / 'confirm128.json').read_text())
        evidence = selection['screening_evidence']
        if sha(evidence['path']) != evidence['sha256']:
            raise ValueError('Screening evidence changed')
        screen = json.loads(Path(evidence['path']).read_text())
        old_ids = set(screen['evaluated_ids'])
        new_ids = sorted(set(selection['evaluated_ids']) - old_ids)
        if len(old_ids) != 32 or len(new_ids) != 96:
            raise ValueError('Require original32 to128 expansion')
        scores = {}
        for item in selection['ranking']:
            if sha(item['metrics_path']) != item['metrics_sha256']:
                raise ValueError('Confirmed scores changed')
            data = json.loads(Path(item['metrics_path']).read_text())
            scores[item['run']] = {x['id']: x['value'] for x in data['metrics']['image_reward']['per_sample']}
        baseline = scores[selection['baseline_run']]
        original = {x['run']: x for x in screen['ranking']}
        records = []
        for item in selection['ranking']:
            run = item['run']
            records.append({'method': Path(run).name, 'mean_screen32': original[run]['mean_image_reward'],
                            'mean_confirm128': item['mean_image_reward'],
                            'mean_new96': sum(scores[run][i] for i in new_ids) / 96,
                            'new96_paired_vs_svd': paired_score_difference([scores[run][i] for i in new_ids],
                                                                         [baseline[i] for i in new_ids]),
                            'chosen_by_full128': run == selection['chosen_run']})
        # BF16 and mandatory controls can sit outside the screened survivor
        # ranking. Show them on the same prompts without changing selection.
        from report_search import verified
        canonical = {r['id']: r for r in json.loads(Path(selection['search_manifest']).read_text())}
        controls = []
        for run_string in json.loads((folder / 'expanded_controls.json').read_text()):
            run = Path(run_string)
            data = verified(run, canonical)
            reward = data['metrics']['image_reward']
            values = {x['id']: x['value'] for x in reward['per_sample']}
            if reward['count'] != 128 or set(values) != set(selection['evaluated_ids']):
                raise ValueError('Control lacks matched full128 scores')
            original_metrics = json.loads((folder / 'screen32_metadata' / run.name / 'metrics.json').read_text())
            controls.append({'method': run.name,
                             'mean_screen32': original_metrics['metrics']['image_reward']['mean'],
                             'mean_confirm128': reward['mean'],
                             'mean_new96': sum(values[i] for i in new_ids) / 96,
                             'new96_paired_vs_svd': paired_score_difference([values[i] for i in new_ids],
                                                                          [baseline[i] for i in new_ids]),
                             'metrics_sha256': sha(run / 'metrics.json')})
        report = {'model': model, 'selection_sha256': sha(folder / 'confirm128.json'),
                  'selection_rule_unchanged': True, 'test_used': False, 'new_ids': new_ids, 'records': records,
                  'controls': controls,
                  'interpretation': 'Descriptive confirmation subset; configuration chosen on full128; independent5000 remains required.'}
        (folder / 'confirmation_report.json').write_text(json.dumps(report, indent=2))
        lines = ['# Search128 confirmation', '',
                 '| Method | Screen32 IR | Full128 IR | New96 IR | New96 difference vs SVD |',
                 '| --- | ---: | ---: | ---: | ---: |']
        for r in records:
            lines.append(f"| {r['method']} | {r['mean_screen32']:.5f} | {r['mean_confirm128']:.5f} | {r['mean_new96']:.5f} | {r['new96_paired_vs_svd']['mean_difference']:+.5f} |")
        lines += ['', 'Matched controls (selection rule unchanged):', '',
                  '| Control | Screen32 IR | Full128 IR | New96 IR | New96 difference vs SVD |',
                  '| --- | ---: | ---: | ---: | ---: |']
        for r in controls:
            lines.append(f"| {r['method']} | {r['mean_screen32']:.5f} | {r['mean_confirm128']:.5f} | {r['mean_new96']:.5f} | {r['new96_paired_vs_svd']['mean_difference']:+.5f} |")
        lines += ['', report['interpretation'], '', 'Frozen choice: ' + Path(selection['chosen_run']).name]
        (folder / 'confirmation_report.md').write_text('\n'.join(lines) + '\n')
        print(json.dumps({'model': model, 'chosen': selection['chosen_run'], 'records': records}), flush=True)


if __name__ == '__main__':
    main()
