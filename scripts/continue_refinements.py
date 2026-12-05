"""Serial GPU continuation after cross-model initial exploration, not final test."""
import json,time
from pathlib import Path
from campaign import run,ROOT

def active(script):
 for proc in Path('/proc').iterdir():
  if not proc.name.isdigit():continue
  try:args=(proc/'cmdline').read_bytes().split(b'\0')
  except (FileNotFoundError,PermissionError,ProcessLookupError):continue
  if len(args)>1 and args[1].decode(errors='ignore')==script:return True
 return False

last=ROOT/'results/sana/search1024/i3_output_mse/nvidia-smi.txt'
while not last.exists() or active('scripts/continue_crossmodels.py'):time.sleep(10)
for model in ('pixart','sana','flux'):
 args=['scripts/run_experiments.py','encode','--model',model,'--manifest','artifacts/data/search.json']
 provenance=json.loads((ROOT/f'artifacts/embeddings/{model}/provenance.json').read_text())
 if provenance.get('encoder_override'):args+=['--encoder-override',provenance['encoder_override']]
 run(args,ROOT/f'artifacts/logs/{model}_encode_search128.log')
print('REFINEMENT SEARCH COMPLETE; choose survivors for search128 next',flush=True)
