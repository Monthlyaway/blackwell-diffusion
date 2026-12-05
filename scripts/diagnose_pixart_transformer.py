import json,gc,time
from pathlib import Path
import torch
from diffusers import PixArtSigmaPipeline,PixArtTransformer2DModel,Transformer2DModel
from blackwell_quant.runtime import encoder_cache_key,ROOT
from torch.nn.attention import sdpa_kernel,SDPBackend

torch.set_num_threads(8)
row=json.loads((ROOT/'artifacts/data/search.json').read_text())[3]
state=torch.load(ROOT/'artifacts/embeddings/pixart'/(encoder_cache_key(row)+'.pt'),weights_only=True)
output=ROOT/'results/pixart/transformer_diagnosis';output.mkdir(exist_ok=True)
report=[]
for label,dtype,cls,res,math in [('fp32',torch.float32,Transformer2DModel,512,False),('fp16',torch.float16,Transformer2DModel,512,False),('pixart_class_bf16',torch.bfloat16,PixArtTransformer2DModel,512,False),('bf16_math_attention',torch.bfloat16,Transformer2DModel,512,True),('bf16_1024',torch.bfloat16,Transformer2DModel,1024,False)]:
 transformer=cls.from_pretrained(ROOT/'artifacts/models/pixart/transformer',torch_dtype=dtype,local_files_only=True)
 pipe=PixArtSigmaPipeline.from_pretrained(ROOT/'artifacts/models/pixart',transformer=transformer,text_encoder=None,tokenizer=None,torch_dtype=dtype,local_files_only=True).to('cuda')
 pipe.set_progress_bar_config(disable=True)
 kwargs={k:v.cuda() for k,v in state['kwargs'].items()}
 kwargs.update(height=res,width=res,num_inference_steps=20,guidance_scale=4.5,use_resolution_binning=False,negative_prompt=None,generator=torch.Generator().manual_seed(row['seed']))
 start=time.perf_counter()
 with torch.inference_mode(),sdpa_kernel([SDPBackend.MATH] if math else [SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION,SDPBackend.MATH,SDPBackend.CUDNN_ATTENTION]):
  image=pipe(**kwargs).images[0]
 image.save(output/(label+'.png'))
 report.append({'label':label,'seconds':time.perf_counter()-start})
 print(report[-1],flush=True)
 del pipe,transformer;gc.collect();torch.cuda.empty_cache()
(output/'report.json').write_text(json.dumps(report,indent=2))
