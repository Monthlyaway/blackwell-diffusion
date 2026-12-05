"""Refresh a descriptive expansion shortlist from verified measured reports.

Does not freeze a winner, launch experiments, or inspect held-out scores.
"""
import json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
expected={
 'pixart':['i4_tensor','i4_token','i4_group4','i4_group','i4_group64','i5_magnitude','i5_temporal','i5_correlation','i6_spatial','svd_iter_r16','svd_iter_r8','i2_mixed_selected','i7_static_mse_mix','i7_combined_ff','i7_combined_outputs','i7_ridge_kv'],
 'flux':['custom_svd_iter_r32','custom_i1_combined','custom_i3_output_mse'],
 'sana':['naive','svd_iter_r32','i1_combined','i3_output_mse']}
controls={'pixart':'svd_iter_r32','flux':'official_native_v2','sana':'svd_iter_r32'}
seen=None
while not (ROOT/'artifacts/stop_score_watch').exists():
 paths=[ROOT/f'results/reports/{model}_search1024/report.json' for model in expected]
 signature=tuple((str(path),path.stat().st_mtime_ns) for path in paths if path.exists())
 if signature!=seen:
  try:
   lines=['# Live expansion shortlist (provisional)', '',
    'Descriptive recommendations from verified search32 results only. Current top-two new configurations plus the matched native baseline merit independent128 confirmation. This ranking does not claim significant improvement and does not freeze the final candidates while expected runs remain missing.', '',
    'The fresh first128/256 pool is artifacts/data/search_confirm256.json; it excludes the entire old search128, calibration128 and official test5000. Use BF16 alongside the native control. Current scores and intervals cannot substitute for fresh confirmation.', '']
   for model,path in zip(expected,paths):
    if not path.exists():continue
    records=json.loads(path.read_text())['records'];by_name={r['label']:r for r in records};control=controls[model]
    quant=[r for r in records if r['execution_kind']=='native']
    choices=[r for r in quant if r['label']!=control][:2]
    if control in by_name:choices.insert(0,by_name[control])
    lines += ['## '+model, '', '| Candidate | ImageReward | Median seconds | Paired IR difference vs '+control+' (95% CI) |',
     '| --- | ---: | ---: | --- |']
    for row in choices:
     d=row['paired'].get(control,{})
     delta=f"{d['mean_difference']:+.5f} [{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}]" if 'mean_difference' in d else 'control pending'
     lines.append(f"| {row['label']} | {row['quality']:.5f} | {row['latency_median_seconds']:.4f} | {delta} |")
    missing=[method for method in expected[model] if method not in by_name]
    lines += ['', 'Still missing measured image scores: '+(', '.join(missing) if missing else 'none in the currently queued initial matrix')+'.','']
    slow=[r for r in quant if 'bf16' in by_name and r['latency_median_seconds']>by_name['bf16']['latency_median_seconds']]
    if slow:
     lines += ['Candidates slower than BF16 in the measured pipeline: '+', '.join(r['label'] for r in slow)+'. Keep their quality evidence, but do not describe them as an inference speedup.','']
   lines += ['## Formal test readiness', '',
    'All5000 official reference JPEGs fully decoded and all local evaluation asset hashes verified. Test embeddings remain a root-owned GPU prerequisite; final_readiness.json recorded0/5000 cached for each model. Freeze configurations before test generation. No held-out score participates here.','']
   out=ROOT/'notes/eval_live_candidates.md';temporary=out.with_suffix('.md.tmp');temporary.write_text('\n'.join(lines));temporary.replace(out)
   seen=signature
  except (ValueError,KeyError,OSError) as error:print('RETRY report snapshot',str(error),flush=True)
 time.sleep(30)
