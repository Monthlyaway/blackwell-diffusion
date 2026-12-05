"""Real-layer I4 diagnostic with fixed SVD weights; no GPU or image claims."""
import json
from pathlib import Path
import torch
from blackwell_quant.artifacts import load_state
from blackwell_quant.quantizer import nvfp4
from calibrate_layers import _metrics

torch.set_num_threads(2)
root=Path('artifacts/calibration/pixart');result=[]
for block in (0,13,27):
 for suffix in ('attn1.to_q','attn2.to_k','ff.net.2'):
  name=f'transformer_blocks.{block}.{suffix}'
  r=torch.load(root/'heldout_activations'/(name+'.pt'),map_location='cpu',weights_only=True)
  s=load_state(root/'svd_iter_r32'/(name+'.pt'))
  # Row-local unit and token quantizers can be measured without inventing context.
  original=r['x'].float();indices=torch.linspace(0,len(original)-1,min(512,len(original))).long()
  x=original[indices]/s['smooth'];w=r['weight'].float()*s['smooth']
  raw=x.reshape(x.shape[0],-1,16).abs().amax(-1)/6
  q0=nvfp4(x,outer='unit',round_scale_first=False,return_metadata=True)
  q1=nvfp4(x,outer='token',round_scale_first=False,return_metadata=True)
  metrics={mode:_metrics(x,q.values,w,s['residual'],s['down'],s['up'],r.get('bias'))
           for mode,q in [('unit',q0),('token',q1)]}
  row={'layer':name,'sampled_tokens':len(x),'unit_fp8_scale_zero_fraction':float((q0.block_scale==0).float().mean()),
       'unit_raw_scale_overflow_fraction':float((raw>448).float().mean()),
       'token_fp8_scale_zero_fraction':float((q1.block_scale==0).float().mean()),
       'raw_scale_quantiles':torch.quantile(raw.flatten(),torch.tensor([0.,.01,.5,.99,1.])).tolist(),
       'activation_relative_mse_unit':float((q0.values-x).square().sum()/x.square().sum()),
       'activation_relative_mse_token':float((q1.values-x).square().sum()/x.square().sum()),
       'fixed_svd_output_metrics':metrics,'token_over_unit_output_mse':metrics['token']['mse']/metrics['unit']['mse']}
  result.append(row);print(name,'output ratio',row['token_over_unit_output_mse'],'zeros',row['unit_fp8_scale_zero_fraction'],flush=True)
Path('results/outer_scale_real_layer_diagnostic.json').write_text(json.dumps({'device':'cpu','scope':'heldout real activations; fixed SVD weights/factors; diagnostic only','layers':result},indent=2))
