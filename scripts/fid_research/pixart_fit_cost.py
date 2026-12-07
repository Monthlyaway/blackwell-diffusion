"""Account for full native renders and observed wall time in the two PixArt fitting procedures."""
from datetime import datetime
import json
from pathlib import Path
import re

from atomic_metadata import atomic_write_text
from search_fid_features import digest


def observed_span(file, end):
    lines=file.read_text().splitlines()
    def stamp(event):
        match=[r.split()[-1] for r in lines if r.startswith(event+' terminal-gradient ')]
        if len(match)!=1:
            raise ValueError(f'Expected one {event} terminal-gradient in {file}')
        return datetime.fromisoformat(re.sub(r'(\d\d:\d\d:\d\d),(\d{6})\d*',r'\1.\2',match[0]))
    return {'seconds':(stamp(end)-stamp('START')).total_seconds(),'source':str(file),'sha256':digest(file)}


def main():
    root=Path('results/pixart/fid_bias_v2')
    stages={}
    for name,n in [('anchor',1000),('query',240),('rerank',320)]:
        logs=sorted((root/name).glob('*/samples.jsonl'))
        rows=[json.loads(row) for file in logs for row in file.read_text().splitlines()]
        if len(rows)!=n or any(r['seconds']<=0 for r in rows):
            raise ValueError(f'Incomplete or invalid {name} stage')
        stages[name]={'full_images':n,'synchronized_generator_seconds':sum(r['seconds'] for r in rows),
                      'timing_file_sha256':{str(f):digest(f) for f in logs}}
    out=Path('results/pixart/terminal_gradient_cpu_scorer')
    d=json.loads((out/'design.json').read_text())
    s=json.loads((out/'selection.json').read_text())
    if s['run']!=digest(out/'design.json'):
        raise ValueError('Mismatched selection')
    captures=len(d['train_ids'])
    evaluated=s['eval_count']*len(s['scores'])
    spans=[observed_span(Path('artifacts/logs/direct_stages_v3.log'),'INCOMPLETE'),
           observed_span(Path('artifacts/logs/direct_stages_v4.log'),'COMPLETE')]
    result={'shared_native_baseline':stages.pop('anchor'), 'scalar_fitting':stages,
            'terminal_gradient_fitting':{'full_capture_images':captures, 'full_evaluation_images':evaluated,
            'additional_full_images':captures+evaluated, 'wall_seconds_from_stage_logs':sum(x['seconds'] for x in spans),
            'wall_spans':spans,'peak_cuda_allocated_gib':max(r['peak_allocated_gib'] for r in json.loads((out/'gradient.json').read_text())['rows'])},
            'scope':'Search only. Shared baseline generation timings exclude score extraction, calibration and PNG writes. Terminal stage wall includes loading, extraction, CPU scorer VJPs in the repaired run, and the original failed attempt. Excludes intervening repair time. Confirmation renders and benchmarks are separate.'}
    path=out/'fit_cost.json'
    atomic_write_text(path,json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(path,result['terminal_gradient_fitting']['additional_full_images'],result['terminal_gradient_fitting']['wall_seconds_from_stage_logs'])


if __name__=='__main__':
    main()
