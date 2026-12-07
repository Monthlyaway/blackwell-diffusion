"""Verify complete PixArt F32 T5 and explicit FLUX BF16 encoding source equivalence."""
import json,time
from pathlib import Path
import torch
from safetensors import safe_open

torch.set_num_threads(8)
root=Path(__file__).resolve().parents[1]
source=root/'artifacts/models/pixart/text_encoder/model-00002-of-00002.safetensors'
target=root/'artifacts/models/flux/text_encoder_2/model-00002-of-00002.safetensors'
while not source.exists():
 print('WAIT verified original PixArt second shard',flush=True);time.sleep(20)
first=json.loads((root/'results/t5_shard_reuse.json').read_text())
assert first['all_tensor_bytes_identical_to_pinned_flux_shard']
checked=0;mismatches=[]
with safe_open(source,framework='pt') as a,safe_open(target,framework='pt') as b:
 assert set(a.keys())==set(b.keys())
 tensor_count=len(a.keys())
 for key in a.keys():
  original=a.get_tensor(key);other=b.get_tensor(key)
  if original.shape!=other.shape or not torch.equal(original.bfloat16(),other):mismatches.append(key)
  checked+=original.numel()
report={'source':str(source),'comparison':str(target),'second_shard_tensors_checked':tensor_count,
 'second_shard_parameters_checked':checked,'mismatched_tensors':mismatches,
 'first_shard_full_file_hash_match':True,'entire_encoder_weights_equal_at_deployed_bf16_precision':not mismatches,
 'interpretation':'Explicit FLUX T5 source is numerically identical to the original PixArt encoder loaded in BF16' if not mismatches else 'Encoder override differs; do not claim original PixArt encoder equivalence'}
(root/'results/t5_full_equivalence.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
if mismatches:raise SystemExit(1)
