from pathlib import Path
from huggingface_hub import HfApi
from download_parallel import fetch_file
from download_models import MODELS
repo,revision=MODELS['flux']
info=HfApi().model_info(repo,revision=revision,files_metadata=True)
for f in info.siblings:
    if f.rfilename in ['vae/diffusion_pytorch_model.safetensors','text_encoder/model.safetensors']:
        fetch_file(repo,revision,f.rfilename,f.size,f.lfs.sha256,Path('artifacts/models/flux'),workers=8)
