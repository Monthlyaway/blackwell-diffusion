"""Measure proxy-vs-native error ranking on the actual I7 disagreement layer.

Uses saved heldout calibration activations only, not search/test images.
"""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from blackwell_quant.artifacts import load_state
from blackwell_quant.native import build_native
from campaign import ROOT


@torch.inference_mode()
def main():
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
 layer='transformer_blocks.2.attn1.to_out.0';base=ROOT/'artifacts/calibration/pixart'
 anchor=load_state(base/'i2_discrete_mixed'/(layer+'.pt'))
 heldout=torch.load(base/'heldout_activations'/(layer+'.pt'),map_location='cpu',weights_only=True)
 original=load_state(base/'svd_iter_r32'/(layer+'.pt'))
 source='spatial_x' if original['split']['spatial'] else 'x'
 width=heldout['weight'].shape[1]
 views={'heldout':heldout[source].reshape(-1,width)[anchor['heldout_indices']],
        'heldout_allcall_selection':heldout['x'].reshape(-1,width)[anchor['allcall_heldout_indices']]}
 W=heldout['weight'].cuda().bfloat16();bias=heldout.get('bias');bias=None if bias is None else bias.cuda().bfloat16()
 results=[]
 for name in ['svd_iter_r32','i2_discrete_mixed','i3_reference_mixed_selected']:
  state=load_state(base/name/(layer+'.pt'))
  params={key:state[key].cuda() if isinstance(state.get(key),torch.Tensor) else state.get(key)
          for key in ['residual','down','up','smooth','permutation','scales','global_scale']}
  module=build_native(**params,bias=bias,outer='unit')
  entry={'method':name,'views':{}}
  for view,raw in views.items():
   x=raw.cuda().bfloat16();reference=F.linear(x,W,bias);actual=module(x)
   error=(actual.float()-reference.float()).square().mean()
   entry['views'][view]={'native_vs_bf16_mse':float(error),'saved_float32_proxy_mse':state['metrics'].get(view,{}).get('mse'),
                        'tokens':len(x)}
  x=views['heldout_allcall_selection'][:480].cuda().bfloat16()
  together=module(x);separate=torch.cat([module(x[:240]),module(x[240:])])
  entry['partition_240plus240']={'exact':bool(torch.equal(together,separate)),
   'max_abs':float((together.float()-separate.float()).abs().max()),
   'mse':float((together.float()-separate.float()).square().mean())}
  results.append(entry);del module
 report={'layer':layer,'calibration_validation_only':True,'search_or_test_images_used':False,
         'reference':'BF16 F.linear on the same raw captured input, original weights and bias',
         'results':results,'inference_states_unchanged':True}
 path=ROOT/'results/native_objective_diagnostic.json';path.write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

if __name__=='__main__':main()
