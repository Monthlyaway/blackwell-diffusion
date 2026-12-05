"""I3 on mixed frame/all-call calibration, with two-view layer validation.

Freeze the SVD decomposition and smoothing. Output-MSE scale search uses the
real Xq on mixed calibration samples. Record proposal metrics and retain the
baseline unless both validation views improve. No image score or final test
prompt enters this operation.
"""
import argparse, copy, hashlib, json, time
from pathlib import Path
import torch
from blackwell_quant.artifacts import load_state, compact_state
from blackwell_quant.calibration import search_block_scales
from blackwell_quant.quantizer import nvfp4
from calibrate_layers import prepare_data, _metrics


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--activations',type=Path,required=True)
 p.add_argument('--heldout-activations',type=Path,required=True)
 p.add_argument('--baseline',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--device',default='cuda')
 p.add_argument('--threads',type=int,default=4)
 p.add_argument('--limit',type=int)
 p.add_argument('--passes',type=int,default=1)
 p.add_argument('--activation',choices=['quantized','reference'],default='quantized')
 a=p.parse_args();torch.set_num_threads(a.threads);device=torch.device(a.device)
 request={k:str(v.resolve()) for k,v in vars(a).items() if isinstance(v,Path)}
 request.update(passes=a.passes,activation=a.activation,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
  selection='baseline retained unless both independent-prompt layer validation views improve; no image selection')
 a.output.mkdir(parents=True,exist_ok=True);rp=a.output/'refinement_request.json'
 if rp.exists() and json.loads(rp.read_text())!=request:raise ValueError('Existing request differs')
 rp.write_text(json.dumps(request,indent=2))
 files=sorted(a.baseline.glob('*.pt'));files=files[:a.limit] if a.limit else files
 for f in files:
  dst=a.output/f.name
  if dst.exists():print('SKIP',f.name,flush=True);continue
  started=time.perf_counter();base=load_state(f)
  if base.get('permutation') is not None or base['config']['activation_outer']!='unit' or base['config'].get('spatial'):
   raise ValueError('Requires static SVD baseline')
  paths=[a.activations/f.name,a.heldout_activations/f.name]
  for path,source in zip(paths,base['source_signature']):
   stat=path.stat()
   if source!={'path':str(path.resolve()),'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}:
    raise ValueError(f'Input does not match baseline source: {path}')
  record,heldout=[torch.load(path,map_location='cpu',weights_only=True) for path in paths]
  data=prepare_data(record,heldout,2048,512,base['split']['split_seed'])
  smooth=base['smooth'].to(device);down=base['down'].to(device);up=base['up'].to(device)
  W=record['weight'].to(device=device,dtype=torch.float32)*smooth;R=W-up@down
  generator=torch.Generator().manual_seed(103)
  def indices(x,n=2048):return torch.arange(len(x)) if len(x)<=n else torch.randperm(len(x),generator=generator)[:n]
  spatial=data.training().float();allcall=record['x'].reshape(-1,W.shape[1]).float()
  spatial_indices=indices(spatial);allcall_indices=indices(allcall)
  train=torch.cat([spatial[spatial_indices],allcall[allcall_indices]]).to(device)/smooth
  val1=data.test_source.reshape(-1,W.shape[1])[data.test_indices].to(device=device,dtype=torch.float32)/smooth
  heldout_all=heldout['x'].reshape(-1,W.shape[1]).float();heldout_indices=indices(heldout_all)
  val2=heldout_all[heldout_indices].to(device)/smooth
  xs=[train,val1,val2];xqs=[nvfp4(x,outer='unit',round_scale_first=False) for x in xs]
  bias=record.get('bias');bias=None if bias is None else bias.to(device=device,dtype=torch.float32)
  def losses(q):return [_metrics(x,xq,W,q,down,up,bias) for x,xq in zip(xs,xqs)]
  reference=losses(base['residual'].to(device))
  candidate=search_block_scales(R,train,xqs[0] if a.activation=='quantized' else train,method='output_mse',passes=a.passes)
  measured=losses(candidate.weight);ratios=[v['mse']/max(b['mse'],1e-30) for v,b in zip(measured,reference)]
  select=max(ratios[1:])<1
  state=base
  if select:state.update(residual=candidate.weight.cpu(),scales=candidate.scales.cpu(),global_scale=candidate.global_scale.cpu())
  selected_metrics=measured if select else reference
  state['method']=a.output.name;state['config']=dict(state['config'],method=a.output.name,scale_mixed_refinement=True)
  state['metrics']=dict(calibration=selected_metrics[0],heldout=selected_metrics[1],heldout_allcall_selection=selected_metrics[2])
  count=data.train_source.numel()//W.shape[1]
  state['split']=dict(state['split'],type='mixed_frame_and_allcall_train_two_independent_prompt_validation_views',train_tokens=len(train),
   source_shape=[count+len(allcall),W.shape[1]],spatial=False,allcall_heldout_tokens=len(val2),validation_used_for_selection=True)
  state['calibration_indices']=torch.cat([data.train_indices[spatial_indices],count+allcall_indices]);state['allcall_heldout_indices']=heldout_indices
  state['requested_config']=dict(state['requested_config'],scale_mixed_refinement_request=request)
  state['refinement']=dict(request=request,baseline_artifact=str(f.resolve()),baseline_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
   proposal_ratios=ratios,baseline_metrics=reference,proposal_metrics=measured,search_objective_errors=candidate.errors,baseline_fallback=not select,
   seconds=time.perf_counter()-started,validation_used_for_selection=True,image_search_or_test_used=False)
  temp=dst.with_suffix('.pt.tmp');torch.save(compact_state(state),temp);temp.replace(dst)
  report=dict(layer=state['layer'],**state['refinement'])
  with (a.output/'refinement.jsonl').open('a') as stream:stream.write(json.dumps(report)+'\n')
  print(json.dumps(dict(layer=state['layer'],ratios=ratios,baseline_fallback=not select,seconds=state['refinement']['seconds'])),flush=True)

if __name__=='__main__':main()
