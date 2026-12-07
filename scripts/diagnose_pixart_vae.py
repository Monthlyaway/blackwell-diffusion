import json
from pathlib import Path
import torch
from diffusers import AutoencoderKL
from blackwell_quant.runtime import load_pipeline,encoder_cache_key,ROOT

torch.set_num_threads(8)
row=json.loads((ROOT/'artifacts/data/search.json').read_text())[3]
state=torch.load(ROOT/'artifacts/embeddings/pixart'/(encoder_cache_key(row)+'.pt'),weights_only=True)
pipe=load_pipeline('pixart')
kwargs={k:v.cuda() for k,v in state['kwargs'].items()}
kwargs.update(height=512,width=512,num_inference_steps=20,guidance_scale=4.5,use_resolution_binning=False,
              negative_prompt=None,generator=torch.Generator().manual_seed(row['seed']),output_type='latent')
output=ROOT/'results/pixart/vae_diagnosis';output.mkdir(exist_ok=True)
with torch.inference_mode():
 latent=pipe(**kwargs).images
 torch.save(latent.cpu(),output/'latent.pt')
 report={'latent_min':float(latent.min()),'latent_max':float(latent.max()),'latent_std':float(latent.std()),'finite':bool(torch.isfinite(latent).all()),'cases':[]}
 for dtype in [torch.bfloat16,torch.float32,torch.float16]:
  vae=AutoencoderKL.from_pretrained(ROOT/'artifacts/models/pixart/vae',torch_dtype=dtype,local_files_only=True).cuda()
  decoded=vae.decode(latent.to(dtype)/vae.config.scaling_factor,return_dict=False)[0]
  report['cases'].append({'dtype':str(dtype),'min':float(decoded.min()),'max':float(decoded.max()),'std':float(decoded.std()),'finite':bool(torch.isfinite(decoded).all())})
  pipe.image_processor.postprocess(decoded,output_type='pil')[0].save(output/(str(dtype).split('.')[-1]+'.png'))
  del vae,decoded;torch.cuda.empty_cache()
 (output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
