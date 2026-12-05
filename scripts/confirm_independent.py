"""I7 confirmation on fresh prompts, preserving frozen screening survivors.

The original select_candidates confirm mode requires a strict superset. This
separate mode instead requires zero overlap with the entire screening pool,
without weakening the original selector or its runtime/config checks.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
from select_candidates import ROOT,digest,rank_candidates,search_lookup
from report_search import verified
from prepare_data import normalized_prompt


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--runs',nargs='+',type=Path,required=True)
 p.add_argument('--baseline',type=Path,required=True)
 p.add_argument('--screening',type=Path,required=True)
 p.add_argument('--manifest',type=Path,default=ROOT/'artifacts/data/search_confirm256.json')
 p.add_argument('--metrics-filename',default='metrics.json')
 p.add_argument('--count',type=int,choices=[128,256],default=128)
 p.add_argument('--output',type=Path,required=True)
 a=p.parse_args()
 if a.metrics_filename!='metrics.json':
  raise ValueError('Independent confirmation requires complete provenance in metrics.json')
 screen=json.loads(a.screening.read_text())
 if screen.get('provisional') or screen['stage']!='screen' or screen['held_out_test_used_for_selection'] is not False:
  raise ValueError('Independent confirmation requires a valid search screening result')
 original=Path(screen['search_manifest'])
 if digest(original)!=screen['search_manifest_sha256']:
  raise ValueError('Screening pool changed after selection')
 previous,_=search_lookup(original);fresh,_=search_lookup(a.manifest)
 if {row['id'] for row in previous}&{row['id'] for row in fresh}:
  raise ValueError('Independent confirmation overlaps original search pool IDs')
 if {normalized_prompt(row['prompt']) for row in previous}&{normalized_prompt(row['prompt']) for row in fresh}:
  raise ValueError('Independent confirmation overlaps original search pool captions')
 allowed=set(screen['survivors'])|{screen['baseline_run']}
 candidates=[row for row in screen['ranking'] if row['run'] in allowed]
 immutable=('model','resolution','denoising_steps','encoder_provenance','torch','diffusers','runtime_sha256',
            'state_dir','state_fingerprint','backend','execution_kind','execution_system','native_checkpoint_sha256','timing_scope')
 matches={}
 for run in dict.fromkeys([*a.runs,a.baseline]):
  data=verified(run,{row['id']:row for row in fresh})
  if len(data['scoring_request']['rows'])!=a.count or {row['id'] for row in data['scoring_request']['rows']}!={row['id'] for row in fresh[:a.count]}:
   raise ValueError('Independent confirmation must use the entire fixed first128 or256 prefix')
  config=json.loads((run/'config.json').read_text())
  matched=[row for row in candidates if all(config.get(key)==row['config'].get(key) for key in immutable)]
  if len(matched)!=1:
   raise ValueError(f'Confirmation must match exactly one frozen survivor config: {run}')
  prior=matched[0]
  if digest(Path(prior['metrics_path']))!=prior['metrics_sha256']:
   raise ValueError('Screening metrics changed after freezing: '+prior['run'])
  matches[str(run.resolve())]=prior['run']
 if matches[str(a.baseline.resolve())]!=screen['baseline_run']:
  raise ValueError('Confirmation baseline differs from frozen screening baseline')
 result=rank_candidates(a.runs,a.baseline,a.manifest,a.metrics_filename,'screen',len(a.runs),None,20261206,10000)
 result['stage']='independent_confirm'
 result['screening_evidence']={'path':str(a.screening.resolve()),'sha256':digest(a.screening),
  'entire_prior_pool_count':len(previous),'survivors':screen['survivors'],'configuration_matches':matches,
  'id_and_normalized_prompt_overlap':0}
 result['interpretation']='Fresh independent search confirmation after frozen screening; selection still requires final held-out test5000 evaluation'
 a.output.parent.mkdir(parents=True,exist_ok=True)
 a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'chosen_run':result['chosen_run'],'count':result['sample_count'],'stage':result['stage']},indent=2))
if __name__=='__main__':main()
