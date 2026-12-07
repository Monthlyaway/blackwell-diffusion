"""Generate the missing 96 disjoint PixArt images for the frozen historical FID32 winner."""
import argparse
import csv
import fcntl
import hashlib
from importlib.metadata import version
import io
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from atomic_metadata import atomic_write_text
from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import embedding_provenance, encoder_cache_key, generate_one, load_pipeline, model_path, replace_layers
from pixart_kv_fid_search import benchmark, row_images
from pixart_last_step_paired2000 import objhash
import pixart_archive_screen as archive
import pixart_archive_screen_features as extracted
from search_fid_features import cache_features

read,digest,freeze,require=archive.read,archive.digest,archive.freeze,archive.require
ROOT,PARENT=archive.ROOT,archive.OUT
OUT=PARENT/'followup96'
RUNS=archive.ORIGINAL.parent/'search1024'
FID,IR,BASE='i3_reference_mixed_selected','i2_discrete_ff_out',archive.BASE
ARMS=[FID,IR,BASE]
LABELS={FID:'FID32 selection',IR:'ImageReward32 selection',BASE:'SVD32'}
PARENT_SHA={'protocol':'285817b06242ebfc18fe616f2e9ec0dfc09b485be44740992d6059c56b5d8d6e',
            'selection':'df2e48ce9e70fee653717ce9b7538d14f68cb15a4a2a2954b236c1f66aa61f78',
            'validation96':'39ea0740e6b4ab4ed4c83aa03e2a4305250a30aade33ac8c36be8ca5a90b753e',
            'evaluation':'bad3b05de87a08a3b0933f5d2731101dc22094847f5a2ffdbef143c0220868fc'}


def sources(arm, rows, selection, entry):
    folder=RUNS/arm
    cfg=read(ROOT/entry['config'])
    expanded=read(folder/'config.json')
    expected={'model':'pixart','action':'generate','backend':'native','execution_kind':'native','offset':0,
              'native_checkpoint':None,'resolution':1024,'denoising_steps':20,'gpu':'NVIDIA GeForce RTX 5090',
              'execution_system':'diffusers_with_linear_wrappers','manifest_sha256':digest(archive.MANIFEST),
              'diffusers':version('diffusers'),'torch':str(torch.__version__), 'encoder_provenance':embedding_provenance('pixart')}
    require(digest(ROOT/entry['config'])==entry['config_sha256'] and read(ROOT/entry['config']).get('batch_size',1)==1 and
            cfg['state_fingerprint']==entry['state_fingerprint']==selection['measured'][arm]['state_fingerprint'] and
            cfg['state_fingerprint']==expanded['state_fingerprint'] and
            all(cfg[k]==expanded[k]==v for k,v in expected.items()) and expanded.get('batch_size',1)==1 and
            cfg['runtime_sha256']==expanded['runtime_sha256'] and
            read(folder/'manifest.json')==(rows[:32] if arm==FID else rows),
            'Different historical component, deployment or conditioning for '+arm)
    for name,sha in cfg['runtime_sha256'].items():
        require(digest(ROOT/'src/blackwell_quant'/name)==sha,'Changed original inference source '+name)
    state=(ROOT/cfg['state_dir']).resolve()
    require(state==(ROOT/expanded['state_dir']).resolve()==ROOT/'artifacts/calibration/pixart'/arm, 'Wrong state directory')
    files={p.name:digest(p) for p in sorted(state.glob('*.pt'))}
    sha=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    meta=read(folder/'layer_metadata.json')
    suffixes=['attn1.to_q','attn1.to_k','attn1.to_v','attn1.to_out.0','attn2.to_q','attn2.to_k','attn2.to_v',
              'attn2.to_out.0','ff.net.0.proj','ff.net.2']
    names={f'transformer_blocks.{i}.{s}' for i in range(28) for s in suffixes}
    require(sha==cfg['state_fingerprint'] and set(meta)==names and set(files)=={n+'.pt' for n in names} and
            all(v['execution_kind']=='native_nvfp4' and v['rank']==v['physical_rank']==32 for v in meta.values()),
            'Wrong static weights or physical 280-layer coverage on '+arm)
    return dict(state_fingerprint=sha,state_dir=str(state.relative_to(ROOT)),screen_config_sha256=entry['config_sha256'],
                config_sha256=digest(folder/'config.json'),metadata_sha256=digest(folder/'layer_metadata.json'),
                runtime_sha256=cfg['runtime_sha256'])


def donor_banks(rows,validation):
    archive_path=PARENT/'validation96.npz'
    require(digest(archive_path)==validation['npz_sha256'],'Changed distributed tail bank')
    banks={}
    with np.load(archive_path,allow_pickle=False) as npz:
        require(npz['ids'].tolist()==[r['id'] for r in rows[32:]] and FID not in npz,'Invalid donor IDs or winner coverage')
        for arm in ('reference',IR,BASE):
            src=validation['sources'][arm]
            arr=npz[arm]
            require(arr.dtype==np.float32 and arr.shape==(96,2048) and np.isfinite(arr).all() and
                    hashlib.sha256(arr.tobytes()).hexdigest()==src['tail_array_sha256'],'Changed donor array '+arm)
            original,meta=archive.feature_bank(ROOT/src['original'],src['sha256'],rows)
            require(np.array_equal(arr,original[32:]) and all(meta[k]==v for k,v in validation['policy'].items()),
                    'Unmatched original CPU scorer or feature tail')
            if arm!='reference':
                require(meta['config_sha256']==digest(RUNS/arm/'config.json'),'Different donor weights or run')
            paths=[Path(r['reference_image']) if arm=='reference' else RUNS/arm/'images'/(r['filename']+'.png') for r in rows[32:]]
            require([digest(p) for p in paths]==src['image_sha256']==meta['image_hashes'][32:], 'Changed donor JPEGs/PNGs')
            banks[arm]=arr
    return banks


def prepare():
    actual={k:digest(PARENT/(k+'.json')) for k in PARENT_SHA}
    require(actual==PARENT_SHA,'Changed original frozen 42-way FID32 search or tail bundle')
    original,sel,val,historical=(read(PARENT/(k+'.json')) for k in ('protocol','selection','validation96','evaluation'))
    extraction=read(PARENT/'extraction.json')
    choices=sel['choices']
    require(sel['extraction_sha256']==digest(PARENT/'extraction.json') and
            original['primary']['baseline']==BASE and all((choices[k]['fid'],choices[k]['image_reward'])==(FID,IR) for k in ('all','speed_constrained')) and
            (choices['all']['count'],choices['speed_constrained']['count'])==(42,31) and FID not in historical['fid96'] and
            (val['protocol_sha256'],historical['selection_sha256'],historical['validation_sha256'])==
            (actual['protocol'],actual['selection'],actual['validation96']), 'Changed winner or disjoint validation')
    rows=read(archive.MANIFEST)
    compact=[{k:r[k] for k in ('id','category','seed','filename')} for r in rows]
    require(digest(archive.MANIFEST)==original['source_sha256'][str(archive.MANIFEST.relative_to(ROOT))] and
            len(rows)==len({r['id'] for r in rows})==len({r['prompt'].casefold().strip() for r in rows})==128 and
            compact[:32]==original['screen_rows'] and compact[32:]==original['validation_rows'],'Wrong prompt/seed tail')
    policy,_=extracted.policy(read(archive.ORIGINAL/'screen32.json'))
    require(policy==val['policy'] and (policy['device'],policy['batch_size'],policy['threads'])==('cpu',8,4),
            'Wrong historical CPU scorer')
    banks=donor_banks(rows,val)
    states={arm:sources(arm,rows,sel,extraction['arms'][arm]) for arm in ARMS}
    components=read(ROOT/'results/pixart/masked_kv_fid_v1/implementation.json')['model_files']
    require(all(digest(model_path('pixart')/key)==sha for key,sha in components.items()),'Changed PixArt model/VAE/scheduler')
    component_hashes={**components,'model_index.json':digest(model_path('pixart')/'model_index.json')}
    cache=ROOT/'artifacts/embeddings/pixart'
    emb=[]
    for row in rows[32:]:
        p=cache/(encoder_cache_key(row)+'.pt')
        saved=torch.load(p,map_location='cpu',weights_only=True)
        require(saved['prompt']==row['prompt'] and saved['model']=='pixart' and
                saved['encoder_provenance_sha256']==embedding_provenance('pixart')['sha256'],'Unmatched cached condition')
        emb.append(digest(p))
    # The old CLI changed its persistence after screening. The archived configs fingerprint all five inference source files.
    files=[Path(__file__),Path(extracted.__file__),ROOT/'scripts/run_experiments.py',ROOT/'scripts/search_fid_features.py',
           ROOT/'scripts/fid_research/pixart_kv_fid_search.py',ROOT/'scripts/fid_research/pixart_scope_baselines400.py',
           ROOT/'scripts/single_image_io.py',ROOT/'scripts/continue_crossmodels.py']
    stored=dict(n=96,model='PixArt-Sigma',arms=ARMS,selection_rows=32,selection_candidates=42,speed_eligible=31,known_donor_scores={a:historical['fid96'][a] for a in (IR,BASE)},
                parent_sha256=actual,ordered_rows_sha256=objhash(rows[32:]),source_manifest_sha256=digest(archive.MANIFEST),
                embeddings_sha256=objhash(emb),encoder_provenance_sha256=embedding_provenance('pixart')['sha256'],
                component_sha256=component_hashes,states=states,scoring=policy,donor_npz_sha256=val['npz_sha256'],
                numerical=dict(generation_cpu_threads=8,generation_cuda_matmul_tf32=False,generation_cudnn_tf32=True,
                               source='PyTorch 2.7 default TF32 settings. The historical generation CLI set 8 CPU threads and did not override TF32.'),
                historical_cli=dict(comparison_commit='d522427d8c458d3118a814f635f02c892c7f617b',
                                    cli_sha256='39cf1bfd5167a2485c4a8f4821978dced24a4bd2562506d950e1952c5ee7be84',
                                    preceding_commit='2f5ad9c61a0bce1c713ce1bea95106ef26d5297a',
                                    preceding_cli_sha256='5e5dfc8949b0cf8f8b3b44ac3abb813b56ad058c1c0060572d2d50459c0b0328',
                                    audit='The CLI revisions around the screening run and current CLI share the same batch-one runtime calls. The original receipts fingerprint inference modules directly; the screen did not archive its launch-process TF32 flags or a CLI commit.'),
                generation=dict(resolution=1024,steps=20,cfg=4.5,batch_size=1,negative_prompt='cached',resolution_binning=False,
                                source='The archived config hashes for runtime.py, native.py, quantizer.py, artifacts.py and flux_fused.py match the current files exactly. Both the 2026-12-06 CLI and this driver use load_pipeline, replace_layers and generate_one for this path. PNG persistence is outside timing.'),
                selection='The 32-image selection and original IR and SVD 96-image outcomes were known before this fixed follow-up. Only the FID32 winner is newly generated.',
                comparison='FID32 selection minus ImageReward32 and minus SVD32; also ImageReward32 minus SVD32. Eight category/ID-sorted paired delete groups of 12 and approximate t(7) intervals.',
                timing='One new interleaved session using the first 13 tail rows; 3 warmups and 10 timed calls per arm, synchronized cached embedding to PIL. Historical screen timing is separate.',
                source_sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in files},
                upstream_statistics_source_sha256=hashlib.sha256((''.join(inspect.getsource(f) for f in (archive.compare96,archive.contrast))).encode()).hexdigest())
    freeze(OUT/'protocol.json',stored)
    return rows[32:],stored,banks,historical


class Deployment:
    def __init__(self,protocol):
        self.protocol=protocol
        self.pipes={}
        self.current=None

    def load(self,arm):
        cfg=self.protocol['states'][arm]
        pipe=load_pipeline('pixart')
        metadata=replace_layers(pipe.transformer,ROOT/cfg['state_dir'],'native')
        require(metadata==read(RUNS/arm/'layer_metadata.json'),'Live native projection layout differs on '+arm)
        self.pipes[arm]=pipe

    def activate(self,arm):
        require(arm in self.pipes,'Missing requested static checkpoint')
        self.current=arm

    def image(self,arm,row):
        require(self.current==arm,'Wrong active PixArt deployment')
        return generate_one(self.pipes[arm],'pixart',row,1024,20)


def ordinary(rows,run,live=None):
    folder=OUT/'ordinary'
    receipts=[row_images(folder,r,[FID],run,live) for r in rows]
    return objhash(receipts),[folder/'images'/FID/(r['filename']+'.png') for r in rows]


def gpu(rows,protocol):
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 5090' and torch.cuda.get_device_capability()==(12,0),
            'Expected RTX 5090 SM120')
    exclusive()
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    run=digest(OUT/'protocol.json')
    live=Deployment(protocol)
    if (OUT/'gpu_complete.json').exists():
        require((OUT/'latency.json').is_file(),'Missing GPU timing')
        row_hash,_=ordinary(rows,run)
    else:
        live.load(FID)
        row_hash,_=ordinary(rows,run,live)
        if not (OUT/'latency.json').is_file():
            for arm in (IR,BASE):
                live.load(arm)
    benchmark(OUT,live,rows,ARMS,run)
    freeze(OUT/'gpu_complete.json',dict(n=96,run=run,rows_sha256=row_hash,latency_sha256=digest(OUT/'latency.json'),
                                        gpu=torch.cuda.get_device_name(),capability=[12,0],torch=str(torch.__version__)))


def score(rows,protocol,banks,historical,verify):
    run=digest(OUT/'protocol.json')
    done=read(OUT/'gpu_complete.json')
    row_hash,paths=ordinary(rows,run)
    require(done==dict(n=96,run=run,rows_sha256=row_hash,latency_sha256=digest(OUT/'latency.json'),
                       gpu='NVIDIA GeForce RTX 5090',capability=[12,0],torch=str(torch.__version__)), 'Changed ordinary generation')
    secs=benchmark(OUT,None,rows,ARMS,run)
    path=OUT/'features'/(FID+'.npz')
    policy=protocol['scoring']
    meta=dict(method=FID,run=run,ordered_rows_sha256=protocol['ordered_rows_sha256'],row_receipts_sha256=row_hash)
    replay=verify or (OUT/'result.json').exists()
    torch.set_num_threads(4)
    if not replay:
        cache_features(path,ImageEvaluator(device='cpu',batch_size=8),rows,paths,policy,meta)
    sha=digest(path)
    features,provenance=archive.feature_bank(path,sha,rows)
    require(provenance==dict(policy,**meta,image_hashes=[digest(p) for p in paths]),'Changed winner feature provenance')
    scores,deleted,groups=archive.compare96({**banks,FID:features},rows)
    require(all(np.isclose(scores[a],historical['fid96'][a],rtol=0,atol=1e-7) and
                np.allclose(deleted[a],historical['deleted'][a],rtol=0,atol=1e-7) for a in (IR,BASE)) and
            {r['id']:int(g) for r,g in zip(rows,groups,strict=True)}==historical['deletion_groups'],'Different donor scores or grouping')
    contrasts={a+'_minus_'+b:archive.contrast(scores,deleted,a,b) for a,b in ((FID,IR),(FID,BASE),(IR,BASE))}
    result=dict(n=96,run=run,feature_sha256=sha,donor_npz_sha256=protocol['donor_npz_sha256'],gpu_receipt_sha256=digest(OUT/'gpu_complete.json'),
                scores=scores,deleted_fids=deleted,contrasts=contrasts,median_seconds=secs,latency_sha256=done['latency_sha256'])
    result_path=OUT/'result.json'
    if replay:
        old=read(result_path)
        require(set(old)==set(result) and all(old[k]==v for k,v in result.items() if k not in ('scores','contrasts','deleted_fids')) and
                set(old['contrasts'])==set(contrasts) and set(old['scores'])==set(old['deleted_fids'])==set(ARMS),'Changed archive or timing')
        for a in ARMS:
            require(abs(old['scores'][a]-scores[a])<1e-7 and np.allclose(old['deleted_fids'][a],deleted[a],rtol=0,atol=1e-7),'Changed FID96 score')
        for name,c in contrasts.items():
            require(set(c)==set(old['contrasts'][name]) and all(old['contrasts'][name][k]==c[k] for k in ('arm','control','available')) and
                    all(np.allclose(c[k],old['contrasts'][name][k],rtol=0,atol=1e-7) for k in ('delta','t95','deleted','se')),'Changed paired contrast')
    else:
        freeze(result_path,result)
    if not verify:
        publish(read(result_path))
    end=dict(status='measured',n=96,new_images=96,run=run,result_sha256=digest(result_path),
             csv_sha256=digest(OUT/'fid_latency.csv'),figure_sha256=digest(OUT/'fid_latency.png'))
    if verify:
        require(read(OUT/'completion.json')==end,'Missing or changed published comparison')
    else:
        freeze(OUT/'completion.json',end)
    return result


def publish(result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    text=io.StringIO()
    writer=csv.writer(text)
    writer.writerow(['deployment','selection','FID96','median_seconds','FID_minus_SVD32','approx_t95_low','approx_t95_high'])
    fig,ax=plt.subplots(figsize=(6,3.8),layout='constrained')
    for a,marker in zip(ARMS,('D','^','s'),strict=True):
        c=result['contrasts'].get(a+'_minus_'+BASE)
        score,sec=result['scores'][a],result['median_seconds'][a]
        writer.writerow([a,LABELS[a],score,sec,c['delta'] if c else '',*(c['t95'] if c else ['',''])])
        ax.scatter(sec,score,label=LABELS[a],marker=marker,s=65)
    ax.set(title='PixArt-Σ · 96 held-out prompts · RTX 5090',xlabel='Median latency (s/image)',ylabel='MJHQ Clean-FID96')
    ax.legend(frameon=False)
    ax.grid(alpha=.18)
    fig.savefig(OUT/'fid_latency.png',dpi=180)
    plt.close(fig)
    atomic_write_text(OUT/'fid_latency.csv',text.getvalue())


def execute(stage):
    rows,protocol,banks,historical=prepare()
    if stage=='gpu':
        gpu(rows,protocol)
    elif stage in ('score','verify'):
        return score(rows,protocol,banks,historical,stage=='verify')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','gpu','score','verify'))
    stage=parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(stage)
