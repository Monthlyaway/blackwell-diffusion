#!/usr/bin/env python3
"""CPU-only I2 diagnostic on existing real PixArt layers; never changes states.

Fit on saved spatial rows versus already captured all-call rows while freezing
smoothing and rank-32 factors. Report continuous and genuinely requantized
weights on both existing heldout row sets. Selection would turn these holdouts
into validation data. Full-layer NVFP4 tensor scale is retained.
"""
import json
from pathlib import Path
import time
import torch
from blackwell_quant.artifacts import load_state
from blackwell_quant.calibration import ridge_residual_compensation
from blackwell_quant.quantizer import nvfp4

torch.set_num_threads(4)
ROOT=Path('artifacts/calibration/pixart')
LAYERS=['transformer_blocks.0.attn1.to_q','transformer_blocks.10.attn1.to_out.0',
        'transformer_blocks.10.attn2.to_out.0','transformer_blocks.10.attn2.to_k']
OUT=Path('results/audit_ridge_probe.json')
report={'device':'cpu','layers':[], 'caveats':['All factors and smoothing frozen to svd_iter_r32.',
    'This is a real-layer diagnostic, not image-quality or deployment validation.',
    'These heldout records are validation data if results guide method selection.',
    'Continuous error is measured before NVFP4; quantized error includes the entire layer outer scale.']}

@torch.no_grad()
def mse(xq, w, target):
    acc=0.
    for first in range(0,len(xq),256):
        acc+=float((xq[first:first+256]@w.T-target[first:first+256]).square().sum())
    return acc/target.numel()

with torch.no_grad():
 for layer in LAYERS:
    began=time.time(); filename=layer+'.pt'
    rec=torch.load(ROOT/'activations'/filename,map_location='cpu',weights_only=True)
    held=torch.load(ROOT/'heldout_activations'/filename,map_location='cpu',weights_only=True)
    state=load_state(ROOT/'svd_iter_r32'/filename)
    smooth=state['smooth']; W=rec['weight'].float()*smooth
    R=W-state['up']@state['down']
    source='spatial_x' if state['split']['spatial'] else 'x'
    source_train=rec[source].reshape(-1,W.shape[1])[state['calibration_indices']].float()/smooth
    source_test=held[source].reshape(-1,W.shape[1])[state['heldout_indices']].float()/smooth
    broad_train=rec['x'].float()/smooth
    broad_test=held['x'].float()/smooth
    datasets={'saved_train':source_train,'saved_heldout':source_test,'allcall_train':broad_train,'allcall_heldout':broad_test,
              'mixed_train':torch.cat((source_train,broad_train))}
    data={k:(nvfp4(x,outer='unit',round_scale_first=False),x@R.T) for k,x in datasets.items()}
    baseline={k:mse(xq,state['residual'],target) for k,(xq,target) in data.items()}
    row={'layer':layer,'source':source,'weight_shape':list(W.shape),'rows':{k:len(x) for k,x in datasets.items()},
         'baseline_mse':baseline,'saved_baseline_mse':{s:state['metrics'][s]['mse'] for s in ['calibration','heldout']},'candidates':[]}
    for source_name in ('saved_train','allcall_train','mixed_train'):
      if source_name in ('allcall_train','mixed_train') and source=='x':continue
      x=datasets[source_name];xq=data[source_name][0]
      for solver,ridge in [('full',r) for r in (1e-3,.1,1.)]+[('block16',.001),('block64',.001)]:
        options={'mode':'full','max_full_dim':2048} if solver=='full' else {'mode':'block','block_size':int(solver[5:]),'sweeps':1}
        fitted=ridge_residual_compensation(R,x,xq,ridge=ridge,**options)
        for blend in (.1,.25,1.):
          weight=R+blend*(fitted-R)
          quant=nvfp4(weight,outer='tensor',round_scale_first=True)
          continuous={k:mse(q,weight,t) for k,(q,t) in data.items()}
          quantized={k:mse(q,quant,t) for k,(q,t) in data.items()}
          row['candidates'].append({'fit_source':source_name,'solver':solver,'ridge':ridge,'blend':blend,
             'continuous_mse':continuous,'quantized_mse':quantized,
             'quantized_mse_ratio':{k:v/baseline[k] for k,v in quantized.items()}})
    row['seconds']=time.time()-began
    report['layers'].append(row);OUT.write_text(json.dumps(report,indent=2))
    best=min(row['candidates'],key=lambda c:c['quantized_mse_ratio']['saved_heldout'])
    default=next(c for c in row['candidates'] if c['fit_source']=='saved_train' and c['solver']=='full' and c['ridge']==.001 and c['blend']==1.)
    print(json.dumps({'layer':layer,'seconds':row['seconds'],'default':default,'best_validation':best}),flush=True)
