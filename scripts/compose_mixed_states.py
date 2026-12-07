"""Combine frozen-SVD refinements using identical two-view layer validation."""
import argparse,hashlib,json,os,shutil
from pathlib import Path
import torch
from blackwell_quant.artifacts import load_state


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--baseline',type=Path,required=True)
 p.add_argument('--candidates',type=Path,nargs='+',required=True)
 p.add_argument('--output',type=Path,required=True)
 a=p.parse_args();torch.set_num_threads(4)
 if a.output.exists():raise FileExistsError('Immutable composition output already exists')
 files=sorted(a.baseline.glob('*.pt'))
 if not files:raise ValueError('No baseline states')
 if any({f.name for f in folder.glob('*.pt')}!={f.name for f in files} for folder in a.candidates):
  raise ValueError('Wait for complete matched candidate states')
 choices=[]
 for file in files:
  baseline=load_state(file);digest=hashlib.sha256(file.read_bytes()).hexdigest();anchor=None
  best=file;best_score=1.;scores={}
  for folder in a.candidates:
   source=folder/file.name;state=load_state(source);meta=state['refinement']
   if meta['baseline_sha256']!=digest:raise ValueError('Refinement starts from different SVD baseline')
   if state['source_signature']!=baseline['source_signature'] or state['layer']!=baseline['layer']:
    raise ValueError('Refinement source differs')
   if state.get('permutation') is not None or state['config']['activation_outer']!='unit' or state['config'].get('spatial'):
    raise ValueError('Require static unit-outer candidates')
   for key in ('smooth','down','up'):
    if not torch.equal(state[key],baseline[key]):raise ValueError('Frozen SVD branch changed')
   keys=('calibration_indices','heldout_indices','allcall_heldout_indices')
   if anchor is None:anchor={key:state[key] for key in keys}
   elif any(not torch.equal(anchor[key],state[key]) for key in keys):raise ValueError('Validation or training views differ')
   losses=meta.get('baseline_losses',meta.get('baseline_metrics'))
   if losses is None:raise ValueError('Missing same-view baseline measurements')
   ratios=[state['metrics'][key]['mse']/max(losses[index]['mse'],1e-30)
    for index,key in [(1,'heldout'),(2,'heldout_allcall_selection')]]
   score=max(ratios);scores[str(folder.resolve())]=dict(ratios=ratios,score=score)
   if score<best_score:best=source;best_score=score
  choices.append(dict(layer=baseline['layer'],filename=file.name,source=str(best.resolve()),score=best_score,
   changed=best!=file,sha256=hashlib.sha256(best.read_bytes()).hexdigest(),candidates=scores))
 a.output.mkdir(parents=True)
 for item in choices:
  dest=a.output/item['filename']
  try:os.link(item['source'],dest)
  except OSError:shutil.copy2(item['source'],dest)
 report=dict(total_layers=len(choices),changed_layers=sum(x['changed'] for x in choices),layers=choices,
  selection='Minimize worst relative MSE of the same two validation views, with baseline fallback',
  validation_views_share_prompts=True,image_search_or_test_used=False,
  interpretation='Layer-validation composition proposal, not final image quality optimization')
 (a.output/'composition.json').write_text(json.dumps(report,indent=2))
 print(json.dumps({k:v for k,v in report.items() if k!='layers'},indent=2))

if __name__=='__main__':main()
