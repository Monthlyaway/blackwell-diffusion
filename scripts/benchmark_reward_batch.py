"""Validate batched ImageReward against upstream scalar scores on search images only.

This is a diagnostic, not a scoring implementation change. Existing evaluation
fingerprints and results remain untouched.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from blackwell_quant.evaluation import ImageEvaluator
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--run',type=Path,default=ROOT/'results/pixart/search1024/bf16')
p.add_argument('--count',type=int,default=8)
p.add_argument('--threads',type=int,default=4)
p.add_argument('--output',type=Path,default=ROOT/'results/reward_batch_validation.json')
a=p.parse_args();torch.set_num_threads(a.threads)
rows=json.loads((ROOT/'artifacts/data/search.json').read_text())[:a.count]
paths=[a.run/'images'/(row['filename']+'.png') for row in rows]
e=ImageEvaluator(device='cpu');m=e._image_reward()
prompts=[row['prompt'] for row in rows]
# Warm scalar execution once, exclude model loading and first dispatch.
e.image_reward_scores(paths[:1],prompts[:1])
t=time.perf_counter();reference=e.image_reward_scores(paths,prompts);scalar=time.perf_counter()-t
results=[]
for batch in [2,4,8]:
 t=time.perf_counter();values=[]
 for first in range(0,len(rows),batch):
  images=[]
  for path in paths[first:first+batch]:
   with Image.open(path) as image:images.append(m.preprocess(image))
  image=torch.stack(images)
  tokens=m.blip.tokenizer(prompts[first:first+batch],padding='max_length',truncation=True,max_length=35,return_tensors='pt')
  with torch.inference_mode():
   embeds=m.blip.visual_encoder(image)
   attn=torch.ones(embeds.size()[:-1],dtype=torch.long)
   output=m.blip.text_encoder(tokens.input_ids,attention_mask=tokens.attention_mask,encoder_hidden_states=embeds,
      encoder_attention_mask=attn,return_dict=True)
   score=(m.mlp(output.last_hidden_state[:,0,:].float())-m.mean)/m.std
  values.extend(score.flatten().tolist())
 elapsed=time.perf_counter()-t
 delta=np.asarray(values)-reference
 results.append({'batch':batch,'seconds':elapsed,'speedup':scalar/elapsed,
   'max_abs_difference':float(abs(delta).max()),'scores':values})
 if abs(delta).max()>1e-4:raise ValueError('Batched ImageReward failed scalar equivalence')
result={'device':'cpu','threads':a.threads,'count':len(rows),'run':str(a.run),
 'scalar_seconds':scalar,'scalar_scores':reference,'results':results,
 'tolerance':1e-4,'protocol':'Official ImageReward tokenization max_length35, preprocessing, visual/text model, float MLP and normalization; batching only'}
a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
