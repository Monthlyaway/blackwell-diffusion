"""I3/I7: fixed model-wide phase of the E4M3 weight-scale grid.

Keep the original SVD/smoothing frozen. Increase each FP32 outer scale by one
predeclared shared multiplier and re-encode actual residual weights/scales.
Per-layer errors are recorded, never used to choose a multiplier. Selection is
by later real search-image scores. No inference module changes are needed.
"""
import argparse,copy,hashlib,json,time
from pathlib import Path
import torch
from blackwell_quant.artifacts import load_state,compact_state
from blackwell_quant.calibration import _scaled_fp4,_fp8_scales
from blackwell_quant.quantizer import nvfp4
from calibrate_layers import _metrics


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@torch.inference_mode()
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--baseline',type=Path,required=True);p.add_argument('--activations',type=Path,required=True)
 p.add_argument('--heldout-activations',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True)
 p.add_argument('--phases',type=float,nargs='+',default=[1.125,1.25,1.5,1.75]);p.add_argument('--device',default='cuda')
 p.add_argument('--layers',nargs='*')
 a=p.parse_args();torch.set_num_threads(4);device=torch.device(a.device)
 if any(v<=1 or v>=2 for v in a.phases):raise ValueError('Phase multipliers must be in (1,2)')
 requests={}
 for phase in a.phases:
  label='i3_global_phase_'+str(phase).replace('.','p');folder=a.output_root/label;folder.mkdir(parents=True,exist_ok=True)
  request={'baseline':str(a.baseline.resolve()),'phase':phase,'script_sha256':sha(__file__),'layers':a.layers,'device':str(device),
           'selection':'One model-wide multiplier, chosen later on image search; no layer validation selection',
           'heldout_test_used':False}
  rp=folder/'phase_request.json'
  if rp.exists() and json.loads(rp.read_text())!=request:raise ValueError('Existing phase request changed')
  rp.write_text(json.dumps(request,indent=2));requests[phase]=(label,folder,request)
 for file in sorted(a.baseline.glob('*.pt')):
  if a.layers and file.stem not in a.layers:continue
  if all((folder/file.name).exists() for _,folder,_ in requests.values()):continue
  state=load_state(file)
  if state.get('permutation') is not None or state['config']['activation_outer']!='unit':raise ValueError('Require static ordinary SVD parent')
  captured=torch.load(a.activations/file.name,map_location='cpu',weights_only=True)
  heldout=torch.load(a.heldout_activations/file.name,map_location='cpu',weights_only=True)
  for path in [a.activations/file.name,a.heldout_activations/file.name]:
   st=path.stat();expected={'path':str(path.resolve()),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns}
   if expected not in state['source_signature']:raise ValueError('Source provenance changed')
  source='spatial_x' if state['split']['spatial'] else 'x';width=captured['weight'].shape[1]
  smooth=state['smooth'].to(device);down=state['down'].to(device);up=state['up'].to(device)
  W=captured['weight'].to(device=device,dtype=torch.float32)*smooth;R=W-up@down
  xs=[captured[source].reshape(-1,width)[state['calibration_indices']].to(device=device,dtype=torch.float32)/smooth,
      heldout[source].reshape(-1,width)[state['heldout_indices']].to(device=device,dtype=torch.float32)/smooth]
  xqs=[nvfp4(x,outer='unit',round_scale_first=False) for x in xs]
  bias=captured.get('bias');bias=None if bias is None else bias.to(device=device,dtype=torch.float32)
  blocks=R.reshape(R.shape[0],-1,16);oldg=state['global_scale'].to(device)
  control_scales=_fp8_scales(blocks.abs().amax(-1)/(6*oldg));control=_scaled_fp4(blocks,control_scales,oldg).reshape_as(R)
  control_delta=(control-state['residual'].to(device)).abs()
  for phase,(label,folder,request) in requests.items():
   destination=folder/file.name
   if destination.exists():continue
   start=time.perf_counter();g=oldg*phase;s=_fp8_scales(blocks.abs().amax(-1)/(6*g));q=_scaled_fp4(blocks,s,g).reshape_as(R)
   measured=[_metrics(x,xq,W,q,down,up,bias) for x,xq in zip(xs,xqs)]
   output=copy.deepcopy(state);output.update(method=label,residual=q.cpu(),scales=s.cpu(),global_scale=g.cpu())
   output['config']=dict(output['config'],method=label,weight_global_phase=phase)
   output['requested_config']=dict(output['requested_config'],global_phase_request=request)
   output['metrics']=dict(output['metrics'],calibration=measured[0],heldout=measured[1])
   output['refinement']={'baseline_artifact':str(file.resolve()),'baseline_sha256':sha(file),'phase':phase,
     'parent_scale1_reencode_exact':bool(torch.equal(control,state['residual'].to(device))),
     'parent_scale1_reencode_max_abs':float(control_delta.max()),'validation_used_for_selection':False,
     'image_or_test_scores_used':False,'seconds':time.perf_counter()-start}
   temporary=destination.with_suffix('.pt.tmp');torch.save(compact_state(output),temporary);temporary.replace(destination)
   print(json.dumps({'layer':file.stem,'phase':phase,'heldout_mse':measured[1]['mse'],
      'parent_reencode_exact':output['refinement']['parent_scale1_reencode_exact']}),flush=True)
 print('GLOBAL PHASE CANDIDATES COMPLETE',flush=True)

if __name__=='__main__':main()
