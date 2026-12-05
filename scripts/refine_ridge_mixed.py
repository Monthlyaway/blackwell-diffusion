"""Validation-selected I2 with frozen SVD factors and mixed calibration views.

Each layer fits on a mixture of complete-frame sampled tokens and all-call
captured tokens. Select ridge/blend using TWO independent-prompt validation
views and keep the baseline unless both views improve. These validation
metrics are selection data; only separate image search/test measures quality.
"""
import argparse,copy,hashlib,json,time
from pathlib import Path
import torch
from blackwell_quant.artifacts import load_state,compact_state
from blackwell_quant.calibration import ridge_residual_compensation
from blackwell_quant.quantizer import nvfp4
from calibrate_layers import prepare_data,_metrics


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--activations',type=Path,required=True)
 p.add_argument('--heldout-activations',type=Path,required=True)
 p.add_argument('--baseline',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--device',default='cuda')
 p.add_argument('--limit',type=int)
 p.add_argument('--threads',type=int,default=4)
 p.add_argument('--ridges',nargs='+',type=float,default=[.001,.01,.1,1.])
 p.add_argument('--blends',nargs='+',type=float,default=[.25,1.])
 a=p.parse_args();torch.set_num_threads(a.threads);device=torch.device(a.device)
 a.output.mkdir(parents=True,exist_ok=True)
 request={'baseline':str(a.baseline.resolve()),'activations':str(a.activations.resolve()),
  'heldout':str(a.heldout_activations.resolve()),'ridges':a.ridges,'blends':a.blends,
  'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
  'selection':'minimize max relative validation MSE across independent-prompt spatial and all-call views; baseline included'}
 rp=a.output/'refinement_request.json'
 if rp.exists() and json.loads(rp.read_text())!=request:raise ValueError('Existing output request differs')
 rp.write_text(json.dumps(request,indent=2))
 files=sorted(a.baseline.glob('*.pt'))
 if a.limit:files=files[:a.limit]
 for f in files:
  dst=a.output/f.name
  if dst.exists():print('SKIP',f.name,flush=True);continue
  started=time.perf_counter();base=load_state(f)
  if base.get('permutation') is not None or base['config']['activation_outer']!='unit' or base['config'].get('spatial'):
   raise ValueError('Requires ordinary static SVD baseline')
  record=torch.load(a.activations/f.name,map_location='cpu',weights_only=True)
  heldout=torch.load(a.heldout_activations/f.name,map_location='cpu',weights_only=True)
  data=prepare_data(record,heldout,2048,512,base['split']['split_seed'])
  smooth=base['smooth'].to(device);down=base['down'].to(device);up=base['up'].to(device)
  W=record['weight'].to(device=device,dtype=torch.float32)*smooth
  R=W-up@down
  x_spatial=data.training().float()
  x_all=record['x'].reshape(-1,W.shape[1]).float()
  # Deterministic bounded mixture; do not create a false spatial grid.
  generator=torch.Generator().manual_seed(103)
  def sample_indices(x,n=2048):
   return torch.arange(len(x)) if len(x)<=n else torch.randperm(len(x),generator=generator)[:n]
  spatial_indices=sample_indices(x_spatial);allcall_indices=sample_indices(x_all)
  train=torch.cat([x_spatial[spatial_indices],x_all[allcall_indices]]).to(device)/smooth
  validation1=data.test_source.reshape(-1,W.shape[1])[data.test_indices].to(device=device,dtype=torch.float32)/smooth
  heldout_all=heldout['x'].reshape(-1,W.shape[1]).float()
  allcall_heldout_indices=sample_indices(heldout_all)
  validation2=heldout_all[allcall_heldout_indices].to(device)/smooth
  xs=[train,validation1,validation2]
  xqs=[nvfp4(x,outer='unit',round_scale_first=False) for x in xs]
  bias=record.get('bias');bias=None if bias is None else bias.to(device=device,dtype=torch.float32)
  def losses(q):return [_metrics(x,xq,W,q,down,up,bias) for x,xq in zip(xs,xqs)]
  baseline_losses=losses(base['residual'].to(device));best_loss=1.;best=None;history=[]
  for ridge in a.ridges:
   fitted=ridge_residual_compensation(R,train,xqs[0],ridge=ridge,blend=1.,mode='auto',max_full_dim=2048,block_size=256,sweeps=2)
   for blend in a.blends:
    candidate=nvfp4(R+blend*(fitted-R),outer='tensor',round_scale_first=True,return_metadata=True)
    measured=losses(candidate.values)
    ratios=[m['mse']/max(b['mse'],1e-30) for m,b in zip(measured,baseline_losses)]
    score=max(ratios[1:]);history.append(dict(ridge=ridge,blend=blend,ratios=ratios,selection_score=score))
    if score<best_loss:
     best_loss=score;best=(candidate.values.cpu(),candidate.block_scale.float().squeeze(-1).cpu(),candidate.outer_scale.cpu(),copy.deepcopy(measured),ridge,blend)
  state=base
  if best:
   state.update(residual=best[0],scales=best[1],global_scale=best[2])
   state['metrics']['calibration']=best[3][0];state['metrics']['heldout']=best[3][1]
   allcall_metric=best[3][2]
  else:
   state['metrics']['calibration']=baseline_losses[0];state['metrics']['heldout']=baseline_losses[1];allcall_metric=baseline_losses[2]
  state['config']=dict(state['config'],method=a.output.name,ridge_mixed_refinement=True,
   ridge_selected=None if best is None else best[4],ridge_blend_selected=None if best is None else best[5])
  state['method']=a.output.name
  spatial_source_tokens=data.train_source.numel()//W.shape[1]
  state['split']=dict(state['split'],type='mixed_frame_and_allcall_train_two_independent_prompt_validation_views',
   train_tokens=len(train),source_shape=[spatial_source_tokens+len(x_all),W.shape[1]],spatial=False,
   allcall_heldout_tokens=len(validation2),validation_used_for_selection=True)
  state['calibration_indices']=torch.cat([data.train_indices[spatial_indices],spatial_source_tokens+allcall_indices])
  state['allcall_heldout_indices']=allcall_heldout_indices
  state['requested_config']=dict(state['requested_config'],mixed_refinement_request=request)

  state['metrics']['heldout_allcall_selection']=allcall_metric
  state['refinement']={'request':request,'baseline_artifact':str(f.resolve()),'baseline_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),
   'train_tokens':len(train),'validation_tokens':[len(validation1),len(validation2)],'candidates':history,
   'selected_score':best_loss,'baseline_fallback':best is None,'seconds':time.perf_counter()-started,
   'validation_used_for_selection':True,'image_search_or_test_used':False}
  temp=dst.with_suffix('.pt.tmp');torch.save(compact_state(state),temp);temp.replace(dst)
  with (a.output/'refinement.jsonl').open('a') as stream:stream.write(json.dumps(dict(layer=state['layer'],**state['refinement']))+'\n')
  print(json.dumps(dict(layer=state['layer'],selected_score=best_loss,baseline_fallback=best is None,seconds=time.perf_counter()-started)),flush=True)

if __name__=='__main__':main()
