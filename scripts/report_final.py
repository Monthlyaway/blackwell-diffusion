"""Build final5000 quality/latency figures from immutable plans and real scores."""
import argparse,csv,hashlib,json,math,subprocess,sys
from pathlib import Path
from blackwell_quant.evaluation import paired_score_difference
from batching_evidence import identity
from campaign import ROOT
from plot_campaign import collect,plot_campaign


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--plans',type=Path,nargs='+',required=True)
 p.add_argument('--benchmarks',type=Path,nargs='+',required=True)
 p.add_argument('--output',type=Path,default=ROOT/'results/reports/final5000')
 a=p.parse_args()
 if len(a.plans)!=len(a.benchmarks):raise ValueError('One dedicated benchmark per frozen model plan')
 cache={}
 def sha(path):
  path=Path(path).resolve()
  if path not in cache:cache[path]=hashlib.sha256(path.read_bytes()).hexdigest()
  return cache[path]
 manifest=ROOT/'artifacts/data/test5000.json';rows=json.loads(manifest.read_text());ids=[r['id'] for r in rows]
 if len(ids)!=5000 or len(set(ids))!=5000:raise ValueError('Require full unique official5000')
 records=[];figures=[];plans=[]
 for plan_path,benchmark in zip(a.plans,a.benchmarks):
  plan=json.loads(plan_path.read_text());selection=json.loads(Path(plan['selection']).read_text())
  if (plan['count']!=5000 or plan['test_scores_used_for_selection'] or
      sha(manifest)!=plan['test_manifest_sha256'] or sha(plan['selection'])!=plan['selection_sha256']):
   raise ValueError('Frozen selection or manifest changed')
  if plan['score_device']=='cuda':
   evidence=plan['cuda_metric_validation']
   if sha(evidence['path'])!=evidence['sha256'] or sha(ROOT/'scripts/score_runs.py')!=evidence['score_runner_sha256']:
    raise ValueError('Frozen CUDA scoring evidence changed')
  original_baseline=Path(selection['baseline_run']).resolve();baseline=None;model_records=[];scores={}
  for stage in plan['runs']:
   run=Path(stage['output']);config=json.loads((run/'config.json').read_text());metrics=json.loads((run/'metrics.json').read_text())
   if identity(config)!=identity(stage['config']) or config.get('generation_batch_size',1)!=plan.get('batch_size',1):
    raise ValueError('Final inference differs from frozen plan')
   request=metrics['scoring_request']
   if request['device']!=plan['score_device'] or request['metrics']!=plan['metrics']:
    raise ValueError('Scoring device or requested metrics differ from frozen plan')
   if plan['score_device']=='cuda' and request.get('numeric_policy')!={'float32':'IEEE FP32; TF32 disabled',
     'cuda_matmul_allow_tf32':False,'cudnn_allow_tf32':False}:
    raise ValueError('CUDA scoring did not use validated IEEE FP32 policy')
   if request['rows']!=rows or request['evaluation_source_sha256']!=sha(ROOT/'src/blackwell_quant/evaluation.py'):
    raise ValueError('Final scoring protocol differs')
   if {Path(s['run']).resolve() for s in request['sources']}!={run.resolve(),Path(plan['runs'][0]['output']).resolve()}:
    raise ValueError('Scoring sources do not identify this run and paired BF16')
   for source in request['sources']:
    directory=Path(source['run'])
    if sha(directory/'config.json')!=source['config_sha256']:raise ValueError('Stale scoring config')
    if set(source['images'])!={r['filename'] for r in rows}:raise ValueError('Incomplete scored image fingerprints')
    for filename,digest in source['images'].items():
     if sha(directory/'images'/(filename+'.png'))!=digest:raise ValueError('Scored image changed')
   for name in plan['metrics']:
    metric=metrics['metrics'][name]
    if metric['status']!='ok' or metric['count']!=5000:raise ValueError('Incomplete final metric '+name)
    if name!='fid' and ({x['id'] for x in metric['per_sample']}!=set(ids) or len(metric['per_sample'])!=5000):
     raise ValueError('Final per-image IDs mismatch')
   record=collect(run,'image_reward','metrics.json',benchmark)
   record.update({name:metrics['metrics'][name]['mean'] for name in plan['metrics']})
   record['metrics_sha256']=sha(run/'metrics.json');record['frozen_plan_sha256']=sha(plan_path)
   record['latency_benchmark_sha256']=sha(benchmark)
   model_records.append(record)
   scores[run.name]={name:{r['id']:float(r['value']) for r in metrics['metrics'][name]['per_sample']}
                    for name in ['image_reward','clip_score','lpips','psnr']}
   if Path(stage['source_run']).resolve()==original_baseline:baseline=run.name
  if baseline is None:raise ValueError('Frozen quantized baseline missing')
  bf16=next(r for r in model_records if r['execution_kind']=='bf16')
  strong_control={'pixart':'svd_iter_r32+gptq','sana':'naive','flux':'official_native_v2'}[plan['model']]
  if strong_control not in scores:raise ValueError('Frozen strong control missing: '+strong_control)
  comparison_baselines=list(dict.fromkeys([baseline,strong_control,bf16['label']]))
  for record in model_records:
   record['paired_baseline']=baseline
   record['paired_by_baseline']={}
   for control in comparison_baselines:
    comparisons={}
    for name in ['image_reward','clip_score','lpips','psnr']:
     candidate=[scores[record['label']][name][i] for i in ids]
     reference=[scores[control][name][i] for i in ids]
     # BF16 self-PSNR is legitimately infinite, so no finite-difference CI
     # exists for those pairs. Native/native fidelity comparisons remain.
     if not all(math.isfinite(value) for value in candidate+reference):continue
     difference=paired_score_difference(candidate,reference)
     difference['preferred_direction']='lower' if name=='lpips' else 'higher'
     if name=='lpips':difference['paired_win_rate']=sum(x<y for x,y in zip(candidate,reference))/len(ids)
     comparisons[name]=difference
    record['paired_by_baseline'][control]=comparisons
   record['paired']=record['paired_by_baseline'][baseline]
   record['speedup_vs_bf16']=bf16['latency_median_seconds']/record['latency_median_seconds']
   record['memory_ratio_vs_bf16']=record['peak_allocated_gib']/bf16['peak_allocated_gib']
  for metric in ['image_reward','clip_score','fid']:
   points=[dict(r,quality=r[metric],quality_metric=metric) for r in model_records]
   figures+=plot_campaign(points,a.output/plan['model']/metric,metric)
  records+=model_records;plans.append({'path':str(plan_path),'sha256':sha(plan_path),'model':plan['model']})
 a.output.mkdir(parents=True,exist_ok=True)
 example_policy=ROOT/'results/final_visual_examples_policy.json'
 examples=[]
 for plan_info in plans:
  plan=json.loads(Path(plan_info['path']).read_text())
  output=a.output/plan['model']/'fixed_first6.png'
  subprocess.run([sys.executable,str(ROOT/'scripts/render_comparison.py'),'--runs',
   *[stage['output'] for stage in plan['runs']],'--manifest',str(manifest),
   '--indices','0','1','2','3','4','5','--selection-policy',str(example_policy),
   '--output',str(output)],cwd=ROOT,check=True)
  examples.append({'model':plan['model'],'image':str(output),'provenance':str(output.with_suffix('.json'))})
 implementation_notes=[]
 if any(r['model']=='sana' and r['label']=='naive' for r in records):
  implementation_notes.append('SANA naive is smoothed NVFP4 with logical rank 0 (full39 smoothing). It has no mathematical low-rank compensation, but the current native implementation pads an all-zero low-rank branch to physical rank 16. Its measured cost reflects this implementation, not an optimized native rank-0 path.')
 report={'scope':'frozen official5000; no test-score configuration selection','plans':plans,'records':records,
         'intervals':'Paired percentile bootstrap95% intervals; individual comparisons, no multiple-comparison adjustment',
         'timing':'Separate quiet-host single-image benchmark; batch throughput is never substituted','figures':figures,
         'implementation_notes':implementation_notes,
         'qualitative_examples':examples,'example_selection_policy':{'path':str(example_policy),'sha256':sha(example_policy)},
         'summary_figures':[str(a.output/f'quality_latency_summary.{suffix}') for suffix in ['png','pdf']]}
 (a.output/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))
 fields=['model','label','quality_count','image_reward','clip_score','fid','lpips','psnr','latency_median_seconds','peak_allocated_gib','speedup_vs_bf16']
 with (a.output/'table.csv').open('w') as stream:
  writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows({k:r[k] for k in fields} for r in records)
 comparison_fields=['model','method','baseline','metric','preferred_direction','count','mean_difference','ci95_lower','ci95_upper','paired_win_rate']
 with (a.output/'paired_comparisons.csv').open('w') as stream:
  writer=csv.DictWriter(stream,fieldnames=comparison_fields);writer.writeheader()
  for record in records:
   for control,metrics in record['paired_by_baseline'].items():
    if record['label']==control:continue
    for name,difference in metrics.items():
     writer.writerow({'model':record['model'],'method':record['label'],'baseline':control,'metric':name,
      'preferred_direction':difference['preferred_direction'],
      'count':difference['count'],'mean_difference':difference['mean_difference'],
      'ci95_lower':difference['ci95'][0],'ci95_upper':difference['ci95'][1],
      'paired_win_rate':difference['paired_win_rate']})
 lines=['# Frozen MJHQ5000 results','','All configurations were selected without these test scores. Latency is measured separately with one image per call. Memory is Torch peak allocated; raw before/after nvidia-smi snapshots and Torch reserved peaks are retained in the benchmark evidence.','',
        '| Model | Method | ImageReward | CLIP | FID ↓ | Single-image seconds | Torch peak allocated GiB | Speedup vs BF16 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
 for r in records:
  lines.append(f"| {r['model']} | {r['label']} | {r['image_reward']:.5f} | {r['clip_score']:.4f} | {r['fid']:.4f} | {r['latency_median_seconds']:.4f} | {r['peak_allocated_gib']:.3f} | {r['speedup_vs_bf16']:.3f}× |")
 if implementation_notes:lines+=['',*implementation_notes]
 lines+=['','Paired comparisons include SVD, the model-specific strong control, and BF16. Intervals are unadjusted individual comparisons; statistical claims must identify the baseline. The CSV also includes CLIP, LPIPS and finite PSNR differences; BF16 self-PSNR is infinite and is excluded from difference intervals.',
         '', '| Model / method | Baseline | Paired ImageReward difference | Unadjusted95% interval |','| --- | --- | ---: | --- |']
 for r in records:
  for control,metrics in r['paired_by_baseline'].items():
   if r['label']==control:continue
   d=metrics['image_reward'];lines.append(f"| {r['model']} / {r['label']} | {control} | {d['mean_difference']:+.5f} | [{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}] |")
 lines+=['','Qualitative examples use the first six canonical test prompts, fixed before final scoring. They illustrate individual outcomes and do not determine the aggregate ranking.']
 for item in examples:
  lines.append(f"- [{item['model']} fixed examples]({Path(item['image']).relative_to(a.output)})")
 lines+=['','[Combined quality–latency figure](quality_latency_summary.png) · [PDF](quality_latency_summary.pdf). Horizontal ranges show observed min–max over ten single-image timing calls, not confidence intervals.']
 (a.output/'report.md').write_text('\n'.join(lines)+'\n')
 subprocess.run([sys.executable,str(ROOT/'scripts/plot_final_summary.py'),
  '--report',str(a.output/'report.json'),'--output',str(a.output)],cwd=ROOT,check=True)
 print(json.dumps({'report':str(a.output/'report.md'),'models':len(plans),'real_runs':len(records)}),flush=True)

if __name__=='__main__':main()
