"""Verified search quality/latency table and paired uncertainty, not held-out claims."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from blackwell_quant.evaluation import paired_score_difference
from plot_campaign import collect, plot_campaign
from score_watch import ready

PROTOCOL = ('model','resolution','denoising_steps','encoder_provenance','torch','diffusers','runtime_sha256','timing_scope')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified(run, canonical, metrics_filename="metrics.json"):
    data = json.loads((run/metrics_filename).read_text())
    request = data.get('scoring_request')
    if not request:
        raise ValueError('missing scoring request provenance')
    rows = request['rows']
    if any(canonical.get(row['id']) != row for row in rows):
        raise ValueError('scoring rows do not match canonical search manifest')
    complete, reason = ready(run, rows)
    if not complete:
        raise ValueError(reason)
    for source in request['sources']:
        folder = Path(source['run'])
        if sha(folder/'config.json') != source['config_sha256']:
            raise ValueError('scoring config fingerprint is stale: '+str(folder))
        for name, expected in source['images'].items():
            if sha(folder/'images'/(name+'.png')) != expected:
                raise ValueError('scoring image fingerprint is stale: '+name)
    if request['evaluation_source_sha256'] != sha(ROOT/'src/blackwell_quant/evaluation.py'):
        raise ValueError('evaluation implementation fingerprint differs')
    required = ('image_reward','clip_score')
    for name in required:
        metric=data['metrics'][name]
        if metric['status'] != 'ok' or metric['count'] != len(rows):
            raise ValueError('incomplete quality metric '+name)
        if {sample['id'] for sample in metric['per_sample']} != {row['id'] for row in rows}:
            raise ValueError('quality metric IDs mismatch')
    return data


def paired_plot(records, output, baseline):
    import matplotlib.pyplot as plt
    eligible=[row for row in records if 'mean_difference' in row['paired'].get(baseline,{})]
    if not eligible:return
    figure,axis=plt.subplots(figsize=(10,max(4,0.32*len(eligible)+1.7)),constrained_layout=True)
    for i,row in enumerate(eligible):
        d=row['paired'][baseline];mean=d['mean_difference'];lo,hi=d['ci95']
        color='#64748b' if d['protocol_mismatch'] else '#2563eb'
        axis.errorbar(mean,i,xerr=[[mean-lo],[hi-mean]],fmt='o',color=color,capsize=3,markersize=4)
    axis.set_yticks(range(len(eligible)),[row['label'] for row in eligible]);axis.invert_yaxis()
    axis.axvline(0,color='#9ca3af',linestyle='--',linewidth=1)
    axis.set(xlabel='Paired ImageReward difference (bootstrap 95% interval)',
             title=f"Exploratory search n={eligible[0]['quality_count']}, baseline={baseline}\nNo adjustment for adaptive search or multiple comparisons")
    axis.grid(axis='x',alpha=.2)
    for extension in ('png','pdf'):
        figure.savefig(output/f'paired_vs_{baseline}.{extension}',dpi=180)
    plt.close(figure)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'results/pixart/search1024')
    p.add_argument('--manifest',type=Path,default=ROOT/'artifacts/data/search.json')
    p.add_argument('--baselines',nargs='+',default=['svd_iter_r32','svd_iter_r32+gptq'])
    p.add_argument('--output',type=Path,default=ROOT/'results/reports/pixart_search1024')
    a=p.parse_args()
    canonical={row['id']:row for row in json.loads(a.manifest.read_text())}
    if any(row['split']!='search' for row in canonical.values()):
        raise ValueError('search reporting only')
    records=[]; rejected=[]; config={}; scores={}
    for run in sorted(a.root.iterdir()):
        if not run.is_dir() or not (run/'metrics.json').exists():
            continue
        try:
            data=verified(run,canonical)
            record=collect(run,'image_reward','metrics.json')
            for metric in ('clip_score','lpips','psnr'):
                record[metric]=data['metrics'].get(metric,{}).get('mean')
            record['metrics_sha256']=sha(run/'metrics.json')
            config[run.name]=json.loads((run/'config.json').read_text())
            scores[run.name]={row['id']:row['value'] for row in data['metrics']['image_reward']['per_sample']}
            record['runtime_sha256']=config[run.name]['runtime_sha256']
            records.append(record)
        except Exception as error:
            rejected.append({'run':str(run),'reason':str(error)})
    for record in records:
        label=record['label']
        record['paired']={}
        for base in a.baselines:
            if base not in scores:
                continue
            diffs=[key for key in PROTOCOL if config[label].get(key)!=config[base].get(key)]
            same_ids=set(scores[label])==set(scores[base])
            paired={'protocol_mismatch':diffs,'identical_scored_ids':same_ids}
            if same_ids:
                ids=sorted(scores[base])
                paired.update(paired_score_difference([scores[label][key] for key in ids],
                    [scores[base][key] for key in ids]))
            paired['interpretation']='descriptive paired search comparison; source mismatch must be audited before formal selection' if diffs else 'matched search comparison; not held-out evidence'
            record['paired'][base]=paired
    records.sort(key=lambda row:-row['quality'])
    a.output.mkdir(parents=True,exist_ok=True)
    result={'scope':'exploratory search only','search_manifest_sha256':sha(a.manifest),
            'selection_warning':'Repeated adaptive search and confidence intervals do not establish held-out improvement.',
            'records':records,'rejected':rejected}
    (a.output/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    fields=['label','quality_count','quality','clip_score','lpips','psnr','latency_median_seconds','peak_allocated_gib']
    with (a.output/'table.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        writer.writerows({key:r[key] for key in fields} for r in records)
    lines=['# Measured search results','', 'Exploratory, fixed prompt/seed pairs. No test5000 result enters this report.','',
           '| Run | n | ImageReward | CLIPScore | LPIPS vs BF16 | Median seconds |',
           '| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in records:
        lpips=f"{r['lpips']:.4f}" if r['lpips'] is not None else '—'
        lines.append(f"| {r['label']} | {r['quality_count']} | {r['quality']:.5f} | {r['clip_score']:.4f} | {lpips} | {r['latency_median_seconds']:.4f} |")
    lines += ['', '## Paired ImageReward differences', '', '| Run | Baseline | Mean difference | Bootstrap 95% CI | Win rate | Protocol differences |',
              '| --- | --- | ---: | --- | ---: | --- |']
    for r in records:
        for base,d in r['paired'].items():
            if 'mean_difference' in d:
                lines.append(f"| {r['label']} | {base} | {d['mean_difference']:+.5f} | [{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}] | {d['paired_win_rate']:.1%} | {', '.join(d['protocol_mismatch']) or 'none'} |")
    lines += ['', 'Confidence intervals are descriptive paired bootstrap intervals on the search subset; no correction for adaptive search or multiple comparisons. Runtime differences are shown explicitly and never waived for I7 selection.','']
    for r in rejected:
        lines.append('Excluded: '+r['run']+' — '+r['reason'])
    (a.output/'report.md').write_text('\n'.join(lines)+'\n')
    if records:
        plot_campaign(records,a.output/'plots','image_reward')
        for baseline in a.baselines:paired_plot(records,a.output/'plots',baseline)
    print(json.dumps({'verified_runs':len(records),'excluded':rejected,'report':str(a.output/'report.md')},indent=2))

if __name__=='__main__':main()
