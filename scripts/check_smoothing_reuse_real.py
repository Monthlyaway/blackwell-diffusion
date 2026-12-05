"""Real-layer full-grid parity for reuse of activation-independent SVD branches."""
from pathlib import Path
import importlib.util,sys,torch,json,time
import calibrate_layers as new
p=Path('artifacts/reference/calibrate_layers_before_smoothing_reuse.py');sp=importlib.util.spec_from_file_location('old_smooth',p);old=importlib.util.module_from_spec(sp);sys.modules[sp.name]=old;sp.loader.exec_module(old)
torch.set_num_threads(4);name='transformer_blocks.0.attn1.to_q.pt';folder=Path('artifacts/calibration/pixart')
r=torch.load(folder/'activations'/name,map_location='cpu',weights_only=True);h=torch.load(folder/'heldout_activations'/name,map_location='cpu',weights_only=True)
d=old.prepare_data(r,h,2048,512,0);cache={};results=[]
d_cuda=new.CalibrationData(d.train_source.cuda(),d.train_indices,d.test_source.cuda(),d.test_indices,d.spatial,d.split)
for m in ['i4_tensor','i4_token','i4_group','i6_spatial']:
 c=old.method_config(m)
 torch.cuda.synchronize();t=time.perf_counter();a=old.calibrate_layer(r,d,c,torch.device('cuda'),{});torch.cuda.synchronize();old_seconds=time.perf_counter()-t
 t=time.perf_counter();b=new.calibrate_layer(r,d_cuda,c,torch.device('cuda'),cache);torch.cuda.synchronize();new_seconds=time.perf_counter()-t
 for k in ['residual','down','up','smooth','scales','global_scale']:assert torch.equal(a[k],b[k]),(m,k,float((a[k]-b[k]).abs().max()))
 assert a['metrics']==b['metrics']
 row={'method':m,'all_state_tensors_equal':True,'all_metrics_equal':True,'bounded_sources_preloaded_to_cuda':True,'reused_provisional_candidates':b['smoothing_search']['shared_provisional_candidates_reused'],'old_seconds':old_seconds,'new_seconds':new_seconds};results.append(row);print(json.dumps(row),flush=True)
Path('results/smoothing_provisional_reuse_real_cuda.json').write_text(json.dumps(results,indent=2))
