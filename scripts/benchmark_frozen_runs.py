"""Dedicated single-image wall-clock benchmark for frozen real model configs."""
import argparse,gc,hashlib,json,os,statistics,subprocess,time,importlib.metadata
from pathlib import Path
import torch
from blackwell_quant.runtime import ROOT,load_pipeline,replace_layers,generate_one,embedding_provenance
from run_experiments import state_fingerprint,sha256_file


def snapshot():
    return subprocess.run(['nvidia-smi'],capture_output=True,text=True,check=True).stdout


def exclusive():
    output=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                          capture_output=True,text=True,check=True).stdout
    other=[int(row.strip()) for row in output.splitlines() if row.strip().isdigit() and int(row.strip())!=os.getpid()]
    if other:raise RuntimeError(f'Another GPU compute process is active: {other}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--manifest',type=Path,default=ROOT/'artifacts/data/search.json')
    p.add_argument('--repeats',type=int,default=10)
    p.add_argument('--warmup',type=int,default=3)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(8)
    if a.repeats<3 or a.warmup<1:raise ValueError('Require >=3 measured calls and >=1 warmup')
    rows=json.loads(a.manifest.read_text())
    if not rows or any(row['split']!='search' for row in rows):raise ValueError('Timing uses search prompts only')
    report={'timing_scope':'single image: cached embedding disk load/transfer, denoising, VAE, PIL; excludes model loading and PNG save',
            'manifest_sha256':sha256_file(a.manifest),'runs':[],'is_quality_evaluation':False}
    shared=None
    for directory in a.runs:
        exclusive();config=json.loads((directory/'config.json').read_text())
        protocol={key:config[key] for key in ['model','resolution','denoising_steps','encoder_provenance','runtime_sha256','torch','diffusers']}
        if shared is None:shared=protocol
        elif protocol!=shared:raise ValueError('Frozen benchmark configs use different model or runtime protocols')
        if config['execution_kind'] not in ('bf16','native'):raise ValueError('Only real BF16/native execution accepted')
        if any(sha256_file(ROOT/'src/blackwell_quant'/name)!=digest for name,digest in config['runtime_sha256'].items()):
            raise ValueError('Runtime changed after source generation')
        if state_fingerprint(config.get('state_dir'))!=config.get('state_fingerprint'):raise ValueError('Quantized state changed')
        if config['torch']!=str(torch.__version__) or config['diffusers']!=importlib.metadata.version('diffusers'):
            raise ValueError('Installed package versions changed')
        if embedding_provenance(config['model'])!=config['encoder_provenance']:
            raise ValueError('Encoder cache provenance changed')
        if config.get('native_checkpoint') and sha256_file(Path(config['native_checkpoint']))!=config.get('native_checkpoint_sha256'):
            raise ValueError('Native checkpoint changed')
        pipe=load_pipeline(config['model'],native_checkpoint=config.get('native_checkpoint'))
        if config.get('state_dir'):
            if config.get('native_checkpoint'):
                from blackwell_quant.flux_fused import install_flux_groups
                install_flux_groups(pipe.transformer,config['state_dir'],config['activation_groups'])
            else:replace_layers(pipe.transformer,config['state_dir'],config['backend'])
        for i in range(a.warmup):generate_one(pipe,config['model'],rows[i%len(rows)],config['resolution'],config['denoising_steps'])
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();before=snapshot();values=[]
        for i in range(a.repeats):
            exclusive();row=rows[i%len(rows)];torch.cuda.synchronize();start=time.perf_counter()
            image=generate_one(pipe,config['model'],row,config['resolution'],config['denoising_steps'])
            torch.cuda.synchronize();seconds=time.perf_counter()-start
            values.append({'filename':row['filename'],'seed':row['seed'],'seconds':seconds});del image
        result={'source_run':str(directory.resolve()),'source_config_sha256':sha256_file(directory/'config.json'),
                'source_config':config,'state_fingerprint':config.get('state_fingerprint'),'warmup_calls':a.warmup,'measured_calls':len(values),
                'median_seconds':statistics.median(v['seconds'] for v in values),
                'mean_seconds':statistics.mean(v['seconds'] for v in values),
                'min_seconds':min(v['seconds'] for v in values),'max_seconds':max(v['seconds'] for v in values),
                'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
                'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,
                'before_nvidia_smi':before,'after_nvidia_smi':snapshot(),'samples':values}
        report['runs'].append(result);a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ['samples','before_nvidia_smi','after_nvidia_smi']}),flush=True)
        del pipe;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
