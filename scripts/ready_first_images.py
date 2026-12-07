"""Begin genuine model generation immediately when verified encoder files arrive."""
import json
from pathlib import Path
import time
from campaign import run, ROOT
encoder = ROOT/'artifacts/models/flux/text_encoder_2'
required = set(json.loads((encoder/'model.safetensors.index.json').read_text())['weight_map'].values())
while not all((encoder/name).exists() for name in required):
    print('WAIT complete verified FLUX T5 encoder', flush=True)
    time.sleep(20)
rows = json.loads((ROOT/'artifacts/data/calibration.json').read_text())[:16]
rows += json.loads((ROOT/'artifacts/data/search.json').read_text())[:32]
manifest = ROOT/'artifacts/data/flux_encode_exploration.json'
manifest.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
run(['scripts/run_experiments.py','encode','--model','flux','--manifest',manifest], ROOT/'artifacts/logs/flux_encode.log')
run(['scripts/run_experiments.py','generate','--model','flux','--manifest','artifacts/data/search.json',
     '--limit','32','--resolution','512','--native-checkpoint','artifacts/models/flux_native/svdq-fp4_r32-flux.1-schnell.safetensors',
     '--output','results/flux/search512/official_native'],ROOT/'artifacts/logs/flux_official_native512.log')
run(['scripts/run_experiments.py','generate','--model','flux','--manifest','artifacts/data/search.json',
     '--limit','8','--resolution','1024','--native-checkpoint','artifacts/models/flux_native/svdq-fp4_r32-flux.1-schnell.safetensors',
     '--output','results/flux/search1024/official_native'],ROOT/'artifacts/logs/flux_official_native1024.log')
arguments=['scripts/campaign.py','prepare-pixart']
if not (ROOT/'artifacts/models/pixart/text_encoder/model-00002-of-00002.safetensors').exists():
    arguments+=['--encoder-override',str(encoder)]
run(arguments,ROOT/'artifacts/logs/pixart_campaign_prepare.log')
