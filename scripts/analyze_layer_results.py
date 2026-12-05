#!/usr/bin/env python3
"""CPU-only snapshot audit of layer manifests and paired exploratory image scores."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import statistics


def quantile(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] * (hi - pos) + values[hi] * (pos - lo) if lo != hi else values[lo]


def ratios(rows, base):
    result = {'layers': len(rows)}
    for split in ('calibration', 'heldout'):
        pairs = [(x['metrics'][split], base[x['layer']]['metrics'][split]) for x in rows]
        rr = [x['mse'] / max(b['mse'], 1e-30) for x, b in pairs]
        # Descriptive ratios only: layers are neither independent nor equal causal units.
        result[split] = {'median_mse_ratio': statistics.median(rr), 'p10_ratio': quantile(rr, .1),
                        'p90_ratio': quantile(rr, .9), 'improving_layers': sum(v < 1 for v in rr),
                        'sum_mse_ratio': sum(x['mse'] for x,b in pairs) / sum(b['mse'] for x,b in pairs),
                        'mean_relative_mse': statistics.mean(x['relative_mse'] for x,b in pairs)}
    return result


def paired(metric, reference, seed=20261206, draws=10000):
    a = {x['id']: x['value'] for x in metric.get('per_sample', [])}
    b = {x['id']: x['value'] for x in reference.get('per_sample', [])}
    keys = sorted(a.keys() & b.keys())
    if not keys:
        return None
    delta = [a[k]-b[k] for k in keys]
    rng = random.Random(seed)
    boots = [statistics.mean(rng.choices(delta, k=len(delta))) for _ in range(draws)]
    return {'matched_samples':len(keys), 'candidate_samples':len(a), 'reference_samples':len(b),
            'mean_difference':statistics.mean(delta),
            'standard_error_of_difference':statistics.stdev(delta)/math.sqrt(len(delta)) if len(delta)>1 else None,
            'paired_bootstrap_95_percentile':[quantile(boots,.025),quantile(boots,.975)],
            'positive_difference_samples':sum(d>0 for d in delta),
            'interpretation':'Exploratory pointwise interval, not corrected for selecting among candidates; same fixed prompt/seed only.'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,default=Path('artifacts/calibration/pixart/calibration_manifest.jsonl'))
    p.add_argument('--image-root',type=Path,default=Path('results/pixart/search1024'))
    p.add_argument('--baseline',default='svd_iter_r32')
    p.add_argument('--output',type=Path,default=Path('results/audit_layer_snapshot.json'))
    args=p.parse_args()
    rows={}; incomplete=0
    for line in args.manifest.read_text().splitlines():
        try: x=json.loads(line)
        except json.JSONDecodeError:
            incomplete+=1;continue
        rows[x['method'],x['layer']]=x
    base={layer:x for (method,layer),x in rows.items() if method==args.baseline}
    report={'created_at':datetime.now(timezone.utc).isoformat(),'baseline':args.baseline,
            'manifest':str(args.manifest),'ignored_incomplete_lines':incomplete,
            'coverage':dict(Counter(method for method,layer in rows)), 'methods':{},'image_metrics':{},'paired_images':{},
            'caveats':['Snapshot can be partial during ongoing calibration.',
                       'Layer heldout metrics describe teacher-input reconstruction, not autoregressive denoising trajectories.',
                       'sum_mse_ratio is a descriptive layer sum, not network output error or a task score.',
                       'Heldout prompts used to choose a candidate become validation prompts.']}
    for method in sorted(report['coverage']):
        candidates=[x for (m,l),x in rows.items() if m==method and l in base]
        if not candidates:continue
        grouped=defaultdict(list)
        for x in candidates:grouped[x['layer'].split('.',2)[-1]].append(x)
        report['methods'][method]=ratios(candidates,base)
        report['methods'][method]['by_module_type']={k:ratios(v,base) for k,v in sorted(grouped.items())}
    metrics={}
    for f in sorted(args.image_root.glob('*/metrics.json')):
        value=json.loads(f.read_text()); metrics[f.parent.name]=value['metrics']
        report['image_metrics'][f.parent.name]={k:{a:v.get(a) for a in ['mean','count','standard_error','status']} for k,v in value['metrics'].items()}
    for reference in ['bf16',args.baseline]:
        if reference not in metrics:continue
        for method,ms in metrics.items():
            if method==reference:continue
            for name in ('image_reward','clip_score','lpips','psnr'):
                if name not in ms or name not in metrics[reference]:continue
                result=paired(ms[name],metrics[reference][name])
                if result:report['paired_images'][f'{method} minus {reference}: {name}']=result
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:report[k] for k in ['created_at','coverage','image_metrics','paired_images']},indent=2))

if __name__=='__main__':main()
