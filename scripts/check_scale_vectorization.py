"""Compare optimized coordinate search with the preserved sequential implementation."""
import importlib.util,sys,time,json,argparse,hashlib
from pathlib import Path
import torch
from blackwell_quant.calibration import search_block_scales
p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');a=p.parse_args()
path=Path('artifacts/reference/calibration_pre_vectorization.py')
spec=importlib.util.spec_from_file_location('sequential_calibration',path);old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
torch.set_num_threads(4);torch.manual_seed(17)
results=[]
def sync():
 if a.device=='cuda':torch.cuda.synchronize()
shapes=[(7,32),(133,128)] if a.device=='cpu' else [(128,128),(1152,1152)]
for shape in shapes:
 w=torch.randn(*shape,device=a.device);x=torch.randn(256,shape[1],device=a.device);xq=x+.1*torch.randn_like(x)
 for method in ('four_over_six','weight_mse','output_mse'):
  sync();t=time.perf_counter();before=old.search_block_scales(w,x,xq,method=method);sync();seconds_old=time.perf_counter()-t
  t=time.perf_counter();after=search_block_scales(w,x,xq,method=method);sync();seconds_new=time.perf_counter()-t
  relative=float((after.weight-before.weight).square().mean()/before.weight.square().mean())
  assert torch.equal(before.scales,after.scales),(shape,method,relative)
  assert torch.equal(before.weight,after.weight),(shape,method,relative)
  row=dict(shape=shape,method=method,weight_exact=True,scales_exact=True,seconds_sequential=seconds_old,seconds_vectorized=seconds_new,relative_weight_error=relative)
  print(json.dumps(row),flush=True);results.append(row)
report=dict(device=a.device,reference_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),results=results)
Path(f'results/scale_search_vectorization_{a.device}.json').write_text(json.dumps(report,indent=2))
