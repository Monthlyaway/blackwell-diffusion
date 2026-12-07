import json
from pathlib import Path
import torch
from nunchaku.models.linear import SVDQW4A4Linear
from deepcompressor.backend.nunchaku.convert import convert_to_nunchaku_w4x4y16_linear_state_dict
from blackwell_quant.quantizer import nvfp4

torch.manual_seed(0)
w=torch.randn(256,256,device='cuda',dtype=torch.bfloat16)*.01
r=nvfp4(w,return_metadata=True)
sd=convert_to_nunchaku_w4x4y16_linear_state_dict(r.values,scale=r.outer_scale,subscale=r.block_scale.reshape(256,1,-1,1),lora=(torch.zeros(32,256,device='cuda',dtype=w.dtype),torch.zeros(256,32,device='cuda',dtype=w.dtype)),float_point=True)
mod=SVDQW4A4Linear(256,256,rank=32,precision='nvfp4',device='cuda')
mp={'smooth':'smooth_factor','smooth_orig':'smooth_factor_orig','lora_down':'proj_down','lora_up':'proj_up'}
for k,v in sd.items():
 if k=='wtscale':mod.wtscale=v.item()
 else:getattr(mod,mp.get(k,k)).data.copy_(v)
x=torch.randn(1,256,256,device='cuda',dtype=w.dtype)
y=mod(x)
report={}
for first in [True,False]:
 ref=nvfp4(x,outer='unit',round_scale_first=first)@r.values.T
 report[str(first)]=((y.float()-ref.float()).square().mean()/ref.float().square().mean()).item()
print(report)
Path('results/native_alignment.json').write_text(json.dumps(report,indent=2))
