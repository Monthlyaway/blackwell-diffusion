"""Exact original-context oracle for faster calibration token selection."""
import argparse,importlib.util,sys,json,time,hashlib
from pathlib import Path
import torch
from calibrate_layers import _activation,method_config
p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');a=p.parse_args()
path=Path('artifacts/reference/calibrate_layers_before_context_selection.py')
spec=importlib.util.spec_from_file_location('old_context_calibration',path);old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
torch.set_num_threads(2);torch.manual_seed(214);device=torch.device(a.device)
source=torch.randn(4,256,64,dtype=torch.bfloat16);source[0,1]*=10;source[2,5]*=40
indices=torch.randperm(1024)[:77].sort().values
smooth=torch.rand(64,device=device)*2+.1;permutation=torch.randperm(64,device=device)
reports=[]
for method in ['i4_tensor','i4_group4','i4_group','i4_group64','i6_spatial']:
 for perm in [None,permutation]:
  config=method_config(method);config['activation_tensor_batch_size']=2
  spatial=method=='i6_spatial'
  before=old._activation(source,indices,smooth,perm,config,device,spatial)
  after=_activation(source,indices,smooth,perm,config,device,spatial)
  assert torch.equal(before[0],after[0]),method
  assert torch.equal(before[1],after[1]),(method,float((before[1]-after[1]).abs().max()))
  reports.append(dict(method=method,permutation=perm is not None,transformed_exact=True,quantized_exact=True))
Path(f'results/context_selection_{a.device}.json').write_text(json.dumps(dict(device=a.device,reference_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),cases=reports),indent=2))
print('PASS',len(reports),'complete-context versus selected-context cases')
