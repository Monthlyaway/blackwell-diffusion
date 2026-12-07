"""Genuine BF16 references and independent captures for SANA/FLUX."""
import argparse,json,time
from campaign import run,ROOT,capture_compatible
p=argparse.ArgumentParser()
p.add_argument('--model',choices=['sana','flux'],required=True)
p.add_argument('--resolution',type=int,default=1024)
p.add_argument('--search-count',type=int,default=32)
a=p.parse_args();model=a.model
calibration=json.loads((ROOT/'artifacts/data/calibration.json').read_text())[:16]
search=json.loads((ROOT/'artifacts/data/search.json').read_text())[:a.search_count]
manifest=ROOT/f'artifacts/data/{model}_encode_exploration.json'
manifest.write_text(json.dumps(calibration+search,ensure_ascii=False,indent=2))
logs=ROOT/'artifacts/logs'
run(['scripts/run_experiments.py','encode','--model',model,'--manifest',manifest],logs/f'{model}_encode.log')
spatial=16384 if model=='flux' else 8192
for label,offset in [('activations',0),('heldout_activations',8)]:
 dest=ROOT/f'artifacts/calibration/{model}'/label
 output=ROOT/f'results/{model}'/f'capture_{label}_{a.resolution}'
 if not capture_compatible(dest,calibration[offset:offset+8],a.resolution,spatial,model):
  stamp=str(time.time_ns())
  if dest.exists():dest.rename(dest.with_name(dest.name+'.stale_'+stamp))
  if output.exists():output.rename(output.with_name(output.name+'.stale_'+stamp))
  run(['scripts/run_experiments.py','capture','--model',model,'--manifest','artifacts/data/calibration.json',
       '--limit',8,'--offset',offset,'--resolution',a.resolution,'--spatial-tokens',spatial,'--activation-dir',dest,
       '--output',output],logs/f'{model}_capture_{label}.log')
run(['scripts/run_experiments.py','generate','--model',model,'--manifest','artifacts/data/search.json',
     '--limit',a.search_count,'--resolution',a.resolution,'--output',f'results/{model}/search{a.resolution}/bf16'],logs/f'{model}_search_bf16.log')
