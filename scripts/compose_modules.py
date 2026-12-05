"""Predeclare module replacements for image-quality search, without layer scoring."""
import argparse, hashlib, json, os, re, shutil
from pathlib import Path
import torch


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--baseline',type=Path,required=True)
 p.add_argument('--replacement',type=Path,required=True)
 p.add_argument('--layer-regex',required=True)
 p.add_argument('--output',type=Path,required=True)
 a=p.parse_args()
 if a.output.exists():raise FileExistsError('Composition directories are immutable')
 files=sorted(a.baseline.glob('*.pt'))
 if not files:raise ValueError('No baseline states')
 choices=[]
 for path in files:
  base=torch.load(path,map_location='cpu',weights_only=True)
  match=re.search(a.layer_regex,base['layer']) is not None
  source=a.replacement/path.name if match else path
  if match:
   candidate=torch.load(source,map_location='cpu',weights_only=True)
   if any(candidate.get(key)!=base.get(key) for key in ('layer','weight_shape','source_signature','split')):
    raise ValueError(f'Candidate has different source or protocol: {source}')
   if candidate['config']['effective_rank']!=base['config']['effective_rank']:
    raise ValueError(f'Rank budget differs: {source}')
   for key in ('calibration_indices','heldout_indices'):
    if not torch.equal(candidate[key],base[key]):raise ValueError(f'Split differs: {source}')
  choices.append(dict(layer=base['layer'],source=str(source.resolve()),filename=path.name,changed=match,
   sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
 if not any(x['changed'] for x in choices):raise ValueError('Pattern matched no layers')
 a.output.mkdir(parents=True)
 for item in choices:
  destination=a.output/item['filename']
  try:os.link(item['source'],destination)
  except OSError:shutil.copy2(item['source'],destination)
 report=dict(baseline=str(a.baseline.resolve()),replacement=str(a.replacement.resolve()),layer_regex=a.layer_regex,
  total_layers=len(choices),changed_layers=sum(x['changed'] for x in choices),layers=choices,
  selection='predeclared module pattern; no per-layer loss selection',image_search_or_test_used=False)
 (a.output/'composition.json').write_text(json.dumps(report,indent=2))
 print(json.dumps({k:v for k,v in report.items() if k!='layers'},indent=2))

if __name__=='__main__':main()
