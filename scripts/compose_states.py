"""Compose equal-budget static candidates; selection uses calibration/validation only."""
import argparse,hashlib,json,os,shutil,re
from pathlib import Path
import torch


def eligible(s):
 c=s['config']
 return (c.get('activation_outer',c.get('outer','unit'))=='unit' and s.get('permutation') is None
         and not c.get('spatial',False))


def main():
 p=argparse.ArgumentParser()
 p.add_argument('--baseline',type=Path,required=True)
 p.add_argument('--candidates',type=Path,nargs='+',required=True)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--selection',choices=['calibration','heldout'],default='heldout')
 p.add_argument('--fraction',type=float,default=1.)
 p.add_argument('--layer-regex',help='Only consider replacing matching layer names')
 a=p.parse_args()
 if not 0<=a.fraction<=1:raise ValueError('fraction must be in[0,1]')
 if a.output.exists():raise FileExistsError('Composition outputs are immutable; use a new directory')
 files=sorted(a.baseline.glob('*.pt'))
 if not files:raise ValueError('No baseline states')
 choices=[]
 for f in files:
  base=torch.load(f,map_location='cpu',weights_only=True)
  if not eligible(base):raise ValueError('Baseline is not a static unit-outer method')
  loss=base['metrics'][a.selection]['mse'];best_loss=loss;best=f
  for folder in a.candidates:
   other=folder/f.name;s=torch.load(other,map_location='cpu',weights_only=True)
   if (s['layer']!=base['layer'] or s['weight_shape']!=base['weight_shape']
       or s['config']['effective_rank']!=base['config']['effective_rank'] or s['split']!=base['split']
       or s.get('source_signature')!=base.get('source_signature') or not eligible(s)
       or not torch.equal(s['calibration_indices'],base['calibration_indices'])
       or not torch.equal(s['heldout_indices'],base['heldout_indices'])):
    raise ValueError(f'Incompatible candidate/protocol/budget: {other}')
   score=s['metrics'][a.selection]['mse']
   if score<best_loss:best_loss=score;best=other
   del s
  choices.append({'layer':base['layer'],'filename':f.name,'baseline':str(f.resolve()),'proposed':str(best.resolve()),
                  'baseline_mse':loss,'proposed_mse':best_loss,'relative_gain':1-best_loss/max(loss,1e-30),
                  'effective_rank':base['config']['effective_rank']})
  del base
 changed=sorted([r for r in choices if r['proposed']!=r['baseline'] and (not a.layer_regex or re.search(a.layer_regex,r['layer']))],key=lambda r:(-r['relative_gain'],r['layer']))
 selected={r['layer'] for r in changed[:round(a.fraction*len(changed))]}
 a.output.mkdir(parents=True)
 for r in choices:
  source=Path(r['proposed'] if r['layer'] in selected else r['baseline'])
  destination=a.output/r['filename']
  try:os.link(source,destination)
  except OSError:shutil.copy2(source,destination)
  r['selected_source']=str(source);r['sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
 report={'selection_split':a.selection,'image_search_or_test_used':False,'fraction_of_improving_layers':a.fraction,'layer_regex':a.layer_regex,
         'changed_layers':len(selected),'total_layers':len(choices),'layers':choices,
         'interpretation':'Layer-MSE composition proposal; validate with real image reward on independent search and final test. Heldout layer metrics used for selection are no longer unbiased evaluation.'}
 (a.output/'composition.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='layers'},indent=2))

if __name__=='__main__':main()
