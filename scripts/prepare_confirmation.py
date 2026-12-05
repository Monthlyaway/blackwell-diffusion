"""Prepare a fresh search confirmation pool, disjoint from all existing splits.

No generation, scoring, model loading or GPU use. The original search and
held-out manifests are immutable. Existing pinned MJHQ archive is reused.
"""
from __future__ import annotations
import argparse,json,random,shutil,zipfile
from pathlib import Path
from prepare_data import ROOT,official_seed,normalized_prompt,sha256,write_json

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--count',type=int,default=256)
 p.add_argument('--seed',type=int,default=20261206)
 a=p.parse_args()
 directory=ROOT/'artifacts/data'
 inputs={name:directory/(name+'.json') for name in ['calibration','search','test5000']}
 prior={name:json.loads(path.read_text()) for name,path in inputs.items()}
 blocked_ids={row['id'] for rows in prior.values() for row in rows}
 blocked_prompts={normalized_prompt(row['prompt']) for rows in prior.values() for row in rows}
 meta_path=directory/'sources/mjhq/meta_data.json';meta=json.loads(meta_path.read_text())
 names=list(meta);random.Random(a.seed).shuffle(names)
 selected=[]
 for name in names:
  caption=normalized_prompt(meta[name]['prompt'])
  if 'mjhq:'+name in blocked_ids or caption in blocked_prompts:continue
  selected.append(name);blocked_prompts.add(caption)
  if len(selected)==a.count:break
 if len(selected)!=a.count:raise ValueError('Insufficient disjoint prompts')
 # Preserve random order so first128 is a fixed independently sampled prefix.
 rows=[{'id':'mjhq:'+name,'filename':name,'source':'MJHQ-30K',
        'prompt':meta[name]['prompt'],'category':meta[name]['category'],'seed':official_seed(name),'split':'search',
        'reference_image':str(directory/'mjhq_images'/meta[name]['category']/(name+'.jpg'))} for name in selected]
 destination=directory/f'search_confirm{a.count}.json'
 if destination.exists() and json.loads(destination.read_text())!=rows:
  raise ValueError('Refusing to replace a different fixed confirmation manifest')
 write_json(destination,rows)
 destination.with_suffix('.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
 archive=directory/'sources/mjhq/mjhq30k_imgs.zip'
 with zipfile.ZipFile(archive) as z:
  lookup={'/'.join(name.split('/')[-2:]):name for name in z.namelist() if not name.endswith('/')}
  for row in rows:
   relative=row['category']+'/'+row['filename']+'.jpg';member=lookup[relative]
   target=Path(row['reference_image']);target.parent.mkdir(parents=True,exist_ok=True)
   # Re-extract this small new pool to ensure CRC-verified archive bytes.
   with z.open(member) as source,target.open('wb') as output:shutil.copyfileobj(source,output)
 for label,old in prior.items():
  assert not {row['id'] for row in old}&{row['id'] for row in rows},label
  assert not {normalized_prompt(row['prompt']) for row in old}&{normalized_prompt(row['prompt']) for row in rows},label
 protocol={'purpose':'independent search confirmation, never official test5000','count':len(rows),'seed':a.seed,
  'sampling':'Shuffle original MJHQ metadata keys, exclude every prior ID and normalized caption, keep unique captions in sampled order',
  'prefix128':'First128 rows are a fixed subset; rows128:256 provide an additional independent extension',
  'source_metadata_sha256':sha256(meta_path),'excluded_manifests':{n:{'path':str(p),'sha256':sha256(p)} for n,p in inputs.items()},
  'manifest':{'path':str(destination),'sha256':sha256(destination)},
  'cross_split_id_and_normalized_prompt_overlap':0,
  'images':[{'path':row['reference_image'],'sha256':sha256(Path(row['reference_image']))} for row in rows]}
 write_json(destination.with_name(destination.stem+'_protocol.json'),protocol)
 print(json.dumps({'manifest':str(destination),'count':len(rows),'sha256':sha256(destination),'disjoint_from':list(inputs),'images_verified':len(rows)},indent=2))
if __name__=='__main__':main()
