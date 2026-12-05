"""Validate CUDA metric execution against existing real CPU search scores."""
import json,time
from pathlib import Path
import numpy as np
import torch
from blackwell_quant.evaluation import ImageEvaluator
from campaign import ROOT


def main():
 torch.set_num_threads(4)
 run=ROOT/'results/pixart/search1024/svd_iter_r32';reference=run.parent/'bf16'
 data=json.loads((run/'metrics.json').read_text());rows=data['scoring_request']['rows'][:8]
 paths=[run/'images'/(row['filename']+'.png') for row in rows]
 evaluator=ImageEvaluator(device='cuda');start=time.perf_counter()
 measured=evaluator.evaluate(rows,run/'images',reference/'images',['clip_score','image_reward','lpips','psnr'])
 tolerance={'clip_score':1e-3,'image_reward':1e-4,'lpips':1e-5,'psnr':1e-9}
 errors={}
 for name in tolerance:
  cpu={r['id']:r['value'] for r in data['metrics'][name]['per_sample']}
  difference=max(abs(float(item['value'])-float(cpu[item['id']])) for item in measured['metrics'][name]['per_sample'])
  errors[name]=difference
  if difference>tolerance[name]:raise AssertionError((name,difference,tolerance[name]))
 # Feature-level CPU/CUDA agreement checks the separate FID execution path on
 # existing search images, without making an undersampled FID quality claim.
 cpu=ImageEvaluator(device='cpu');a=cpu.fid_features(paths[:2]);b=evaluator.fid_features(paths[:2])
 feature_max=float(np.max(np.abs(a-b)));feature_relative=float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30))
 if feature_relative>1e-4:raise AssertionError(('inception relative L2',feature_relative))
 report={'search_only':True,'test_set_scored':False,'count':len(rows),'max_absolute_difference':errors,
  'tolerances':tolerance,'inception_feature_max_abs':feature_max,'inception_feature_relative_l2':feature_relative,
  'seconds':time.perf_counter()-start,'status':'ok'}
 output=ROOT/'results/cuda_metric_validation.json';output.write_text(json.dumps(report,indent=2));print(report,flush=True)

if __name__=='__main__':main()
