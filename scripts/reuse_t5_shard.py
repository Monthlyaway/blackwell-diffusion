"""Reuse PixArt F32 T5 shard ONLY if its BF16 cast exactly matches pinned FLUX SHA256."""
import hashlib
import json
from pathlib import Path
import struct
import time
import requests
import torch
from safetensors import safe_open

torch.set_num_threads(8)
source=Path('artifacts/models/pixart/text_encoder/model-00001-of-00002.safetensors')
target=Path('artifacts/models/flux/text_encoder_2/model-00001-of-00002.safetensors')
expected='ec87bffd1923e8b2774a6d240c922a41f6143081d52cf83b8fe39e9d838c893e'
repo='https://huggingface.co/unsloth/FLUX.1-schnell/resolve/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c/'
url=repo+'text_encoder_2/model-00001-of-00002.safetensors'
while not source.exists():
 print('WAIT verified PixArt first T5 shard',flush=True)
 time.sleep(20)
head=requests.head(url,allow_redirects=True,timeout=60)
head.raise_for_status()
response=requests.get(head.url,headers={'Range':'bytes=0-32767'},timeout=60)
response.raise_for_status()
assert response.status_code==206
header_size=struct.unpack('<Q',response.content[:8])[0]
assert header_size+8<=len(response.content)
header_bytes=response.content[:8+header_size]
header=json.loads(header_bytes[8:])
candidate=target.with_suffix('.candidate.safetensors')
target.parent.mkdir(parents=True,exist_ok=True)
with safe_open(source,framework='pt',device='cpu') as tensors,candidate.open('wb') as out:
 out.write(header_bytes)
 for key,item in header.items():
  if key=='__metadata__':continue
  assert item['dtype']=='BF16'
  values=tensors.get_tensor(key).bfloat16().contiguous()
  assert list(values.shape)==item['shape']
  first,last=item['data_offsets']
  raw=values.view(torch.uint16).numpy().tobytes()
  assert len(raw)==last-first
  out.seek(len(header_bytes)+first)
  out.write(raw)
 print('BF16 cast written',candidate.stat().st_size,flush=True)
digest=hashlib.sha256()
with candidate.open('rb') as f:
 for chunk in iter(lambda:f.read(8*1024*1024),b''):digest.update(chunk)
actual=digest.hexdigest()
report={'source':str(source),'source_dtype':'F32','target':str(target),'target_dtype':'BF16','sha256':actual,
        'expected_sha256':expected,'all_tensor_bytes_identical_to_pinned_flux_shard':actual==expected}
Path('results/t5_shard_reuse.json').write_text(json.dumps(report,indent=2))
if actual!=expected:
 raise RuntimeError('BF16 cast differs from published FLUX checkpoint; candidate NOT installed')
candidate.replace(target)
print('VERIFIED BIT-IDENTICAL BF16 SHARD',actual,flush=True)
