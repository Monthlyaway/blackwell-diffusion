"""Independent large objects are downloaded concurrently, with per-file locks."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from huggingface_hub import HfApi
from download_parallel import fetch_file
from download_models import MODELS
selected={
 'flux': ['transformer/diffusion_pytorch_model-00002-of-00003.safetensors','transformer/diffusion_pytorch_model-00003-of-00003.safetensors'],
 'sana': ['text_encoder/model.bf16-00001-of-00002.safetensors','vae/diffusion_pytorch_model.bf16.safetensors']}
with ThreadPoolExecutor(max_workers=4) as pool:
 pending=[]
 for name,files in selected.items():
  repo,revision=MODELS[name]
  info=HfApi().model_info(repo,revision=revision,files_metadata=True)
  for f in info.siblings:
   if f.rfilename in files:
    pending.append(pool.submit(fetch_file,repo,revision,f.rfilename,f.size,f.lfs.sha256,Path('artifacts/models')/name,16))
 for task in as_completed(pending):task.result()
