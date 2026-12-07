"""CPU-only audit of test inputs, decoder validity and metric prerequisites.

Does not generate images or compute any held-out score.
"""
from __future__ import annotations
import concurrent.futures,hashlib,importlib.util,json,random,sys,zipfile
from pathlib import Path
from PIL import Image
from prepare_data import ROOT,official_seed,normalized_prompt,sha256,write_json

def inspect_image(row):
 path=Path(row['reference_image'])
 with Image.open(path) as image:
  image.load();size=image.size;mode=image.mode
 return {'id':row['id'],'path':str(path),'bytes':path.stat().st_size,'size':size,'mode':mode,'sha256':sha256(path)}

def main():
 directory=ROOT/'artifacts/data'
 test=json.loads((directory/'test5000.json').read_text())
 meta=json.loads((directory/'sources/mjhq/meta_data.json').read_text())
 names=list(meta);random.Random(0).shuffle(names)
 assert [row['filename'] for row in test]==sorted(names[:5000])
 assert len(test)==len({row['id'] for row in test})==5000
 for row in test:
  assert row['seed']==official_seed(row['filename'])
  assert row['prompt']==meta[row['filename']]['prompt']
  assert row['category']==meta[row['filename']]['category']
  assert row['split']=='test5000'
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
  images=list(executor.map(inspect_image,test))
 print('DECODED all5000 official reference JPEGs',flush=True)
 archive=directory/'sources/mjhq/mjhq30k_imgs.zip'
 expected_archive=json.loads((directory/'image_assets.json').read_text())['files'][0]['sha256']
 if sha256(archive)!=expected_archive:raise ValueError('Pinned MJHQ archive hash mismatch')
 with zipfile.ZipFile(archive) as z:
  members={'/'.join(name.split('/')[-2:]):name for name in z.namelist() if not name.endswith('/')}
  for row,image in zip(test,images,strict=True):
   member=members[row['category']+'/'+row['filename']+'.jpg']
   if hashlib.sha256(z.read(member)).hexdigest()!=image['sha256']:
    raise ValueError('Extracted image differs from verified archive: '+row['filename'])
 print('VERIFIED exact bytes of all5000 references against pinned archive',flush=True)
 assets=json.loads((ROOT/'artifacts/eval_models/assets.json').read_text())
 checked=[]
 for record in assets.values():
  for item in record['files']:
   path=Path(item['path'])
   if path.stat().st_size!=item['bytes'] or sha256(path)!=item['sha256']:
    raise ValueError('Evaluation asset changed: '+str(path))
   checked.append(str(path))
 print('VERIFIED all evaluation asset hashes',flush=True)
 embeddings={}
 for model in ['pixart','sana','flux']:
  folder=ROOT/'artifacts/embeddings'/model
  cached=0
  for row in test:
   key=hashlib.sha256(row['prompt'].encode()).hexdigest()[:24]
   # Matches runtime.encoder_cache_key: sha256(prompt)[:24].
   cached+=int((folder/(key+'.pt')).exists())
  embeddings[model]={'cached':cached,'missing':len(test)-cached,'provenance_present':(folder/'provenance.json').is_file()}
 result={'official_test_count':5000,'matches_official_selection':True,'all_reference_images_decoded':True,'all_reference_images_match_pinned_archive':True,'archive_sha256':expected_archive,
  'test_manifest_sha256':sha256(directory/'test5000.json'),'images':images,'evaluation_assets_verified':checked,
  'test_embedding_cache':embeddings,'heldout_scores_computed':False,
  'remaining':['Freeze candidates using independent search confirmation','GPU text encoding for test rows','Frozen test image generation','CPU quality and FID scoring']}
 write_json(ROOT/'results/final_readiness.json',result)
 print(json.dumps({key:value for key,value in result.items() if key not in ['images','evaluation_assets_verified']},indent=2))
if __name__=='__main__':main()
