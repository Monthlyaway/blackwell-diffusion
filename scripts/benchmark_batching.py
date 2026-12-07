"""Measure real search-image batching; reports OOMs and pixel differences explicitly."""
import argparse,json,os,statistics,subprocess,sys
from pathlib import Path
import numpy as np
from PIL import Image
from campaign import ROOT
from batching_evidence import sha


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--model',choices=['pixart','sana','flux'],required=True)
 p.add_argument('--batch-sizes',nargs='+',type=int,default=[2,4,8])
 a=p.parse_args();model=a.model
 names=['bf16','custom_svd_iter_r32' if model=='flux' else 'svd_iter_r32']
 rows=json.loads((ROOT/'artifacts/data/search.json').read_text())[:32]
 output=ROOT/f'results/{model}/batching';output.mkdir(parents=True,exist_ok=True)
 results=[]
 evidence={"model":model,"search_only":True,"manifest_sha256":sha(ROOT/"artifacts/data/search.json"),
  "batching_sha256":sha(ROOT/"src/blackwell_quant/batching.py")}
 for name in names:
  source=ROOT/f'results/{model}/search1024/{name}';config=json.loads((source/'config.json').read_text())
  for batch_size in a.batch_sizes:
   label=f'{name}_b{batch_size}';target=output/label;log=ROOT/f'artifacts/logs/{model}_batching_{label}.log'
   args=[sys.executable,'scripts/run_experiments.py','generate','--model',model,
    '--manifest','artifacts/data/search.json','--limit','32','--resolution','1024',
    '--steps',str(config['denoising_steps']),'--batch-size',str(batch_size),'--output',str(target)]
   for key in ['state_dir','native_checkpoint','activation_groups']:
    if config.get(key):args+=['--'+key.replace('_','-'),config[key]]
   with log.open('a') as stream:
    stream.write('\nCOMMAND '+json.dumps(args)+'\n');stream.flush()
    attempt_offset=stream.tell()
    done=subprocess.run(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
   if done.returncode:
    with log.open() as stream:
     stream.seek(attempt_offset);attempt_output=stream.read()
    if 'out of memory' in attempt_output.lower():
     status='out_of_memory'
    elif model=='flux' and config.get('native_checkpoint') and 'rotary_emb.shape[0] * rotary_emb.shape[1] == M' in attempt_output:
     status='unsupported_native_batch'
    else:status='error'
    results.append(dict(run=label,batch_size=batch_size,status=status,log=str(log),
     returncode=done.returncode,attempt_log_offset=attempt_offset,log_sha256=sha(log)))
    (output/'report.json').write_text(json.dumps(dict(evidence,results=results),indent=2))
    if status=='error':raise RuntimeError(f'Non-OOM batching failure: {log}')
    print(status,model,label,flush=True);break
   timing=[json.loads(line) for line in (target/'samples.jsonl').read_text().splitlines()]
   batches={r['batch_first_filename']:r for r in timing if not r['warmup']}
   psnrs=[];exact=0;max_delta=0
   for row in rows:
    filename=row['filename']+'.png'
    first=np.asarray(Image.open(source/'images'/filename),dtype=np.float64)
    second=np.asarray(Image.open(target/'images'/filename),dtype=np.float64)
    mse=float(np.square(first-second).mean());exact+=mse==0
    max_delta=max(max_delta,float(np.abs(first-second).max()))
    if mse:psnrs.append(10*np.log10(255**2/mse))
   evidence_files=['config.json','manifest.json','samples.jsonl']+['images/'+r['filename']+'.png' for r in rows]
   result=dict(run=label,status='ok',batch_size=batch_size,count=len(rows),
    role=config['execution_kind'],source_run=str(source.resolve()),source_config=config,
    source_config_sha256=sha(source/'config.json'),target_run=str(target.resolve()),
    target_fingerprints={name:sha(target/name) for name in evidence_files},
    median_batch_seconds=statistics.median(r['seconds'] for r in batches.values()),
    median_amortized_seconds=statistics.median(r['amortized_seconds'] for r in batches.values()),
    peak_allocated_gib=max(r['peak_allocated_bytes'] for r in timing)/2**30,
    exact_images_vs_single=exact,max_pixel_difference_vs_single=max_delta,
    mean_finite_psnr_vs_single=statistics.mean(psnrs) if psnrs else None,
    nonwarmup_batch_count=len(batches),comparison='Same prompts/seeds/weights, batch processing changes. Pixel similarity is not final quality.')
   results.append(result);print(json.dumps(result),flush=True)
   (output/'report.json').write_text(json.dumps(dict(evidence,results=results),indent=2))
 (output/'report.json').write_text(json.dumps(dict(evidence,results=results),indent=2))

if __name__=='__main__':main()
