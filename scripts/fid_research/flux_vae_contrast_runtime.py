"""Generate ordinary physical FLUX decoder images; use a temporary latent hook only during fitting."""
import argparse
import fcntl
import gc
import hashlib
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
from diffusers import AutoencoderKL, FluxTransformer2DModel
from PIL import Image
from safetensors.torch import load_file, save_file

from benchmark_frozen_runs import exclusive
from blackwell_quant.runtime import load_pipeline
import flux_vae_contrast as study
from flux_vae_contrast_physics import DecoderWeights, capture_vae_input, replay, tensors_sha
from single_image_io import atomic_save_png

ROOT,OUT,read,save,digest,require=study.ROOT,study.OUT,study.read,study.save,study.digest,study.require


def selection(spec):
    selected=read(OUT/'selection.json')
    winner=selected['winner']
    require(selected['protocol']==digest(OUT/'protocol.json') and
            selected['fit_archive']==digest(OUT/'fit/banks.npz') and winner in spec['physics'] and
            selected['alpha']==spec['alpha'][winner], 'Changed selected physical endpoint')
    return winner


class Live:
    def __init__(self, precision, spec):
        exclusive()
        require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name(),
                'Registered FLUX generation requires the target RTX 5090')
        flags=spec['generator_tf32']
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=flags['matmul']
        torch.backends.cudnn.allow_tf32=flags['cudnn']
        self.encoder=spec['bf16']['encoder_sha256']
        self.native=None
        if precision=='native':
            native=study.native
            self.native=native.Deployment(read(native.DESIGN),read(native.fit.OUT/'selection.json')['models']['schnell'])
            self.native.activate('unit')
            self.pipe=self.native.pipe
        else:
            require(precision=='bf16', 'Unknown model precision')
            for name,sha in spec['bf16']['component_sha256'].items():
                require(digest(study.MODEL/name)==sha, 'Different BF16 model source at '+name)
            self.pipe=load_pipeline('flux')
            require(type(self.pipe.transformer) is FluxTransformer2DModel and
                    all(p.dtype==torch.bfloat16 for p in self.pipe.transformer.parameters() if p.is_floating_point()),
                    'Expected full BF16 FLUX transformer')
        vae=self.pipe.vae
        require(type(vae) is AutoencoderKL and not vae.use_slicing and not vae.use_tiling and vae.post_quant_conv is None
                and bool(self.pipe.image_processor.config.do_normalize)
                and self.pipe.vae_scale_factor==8 and vae.config.scaling_factor==.3611 and vae.config.shift_factor==.1159,
                'Changed VAE decode or display-code normalization')
        self.decoder=DecoderWeights(vae,{k:ROOT/q['path'] for k,q in spec['physics'].items()},spec['physics'])

    @torch.inference_mode()
    def image(self,row):
        if self.native is not None:
            return self.native.image('unit',row)
        emb=study.native.fit.read_text('schnell',row,self.encoder)
        result=self.pipe(**{k:v.to('cuda') for k,v in emb.items()},height=1024,width=1024,
                         num_inference_steps=4,guidance_scale=0.,max_sequence_length=256,
                         generator=torch.Generator(device='cpu').manual_seed(row['seed'])).images[0]
        require(self.pipe.num_timesteps==4 and result.size==(1024,1024) and result.mode=='RGB',
                'Wrong ordinary BF16 trajectory')
        return result


def base(stage, precision, label=None):
    return OUT/stage/(precision if label is None else precision+'_'+label)


def identity(protocol, stage, precision, endpoints, spec):
    return dict(protocol=protocol,stage=stage,precision=precision,
                selection=digest(OUT/'selection.json') if stage!='fit' else None,
                physical={k:spec['physics'][k]['identity'] for k in endpoints})


def role_labels(stage,precision,winner):
    if stage=='fit':
        require(precision=='native','Fit uses original custom NVFP4')
        return study.ROLE
    require(winner in ('teacher','real') and precision in ('native','bf16'),'Stock closed or invalid confirmation')
    return {'stock':precision+'_stock',winner:precision+'_selected'}


def label_order(stage, labels, i):
    keys=list(labels)
    return keys if stage=='fit' or i%2==0 else keys[::-1]


def live_session(folder, run):
    ident=str(uuid4())
    save(folder/'sessions'/(ident+'.json'),dict(run=run,process=os.getpid(),torch=str(torch.__version__),
         cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(),
         capability=list(torch.cuda.get_device_capability()),generator_tf32=dict(matmul=torch.backends.cuda.matmul.allow_tf32,
         cudnn=torch.backends.cudnn.allow_tf32),cpu_threads=torch.get_num_threads()))
    return ident


def write_png(folder,key,row,image):
    path=folder/'images'/key/(row['filename']+'.png')
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic_save_png(image,path)
    return dict(path=study.rel(path),sha256=digest(path))


def write_latent(folder,row,latent):
    p=folder/'latents'/(row['filename']+'.safetensors')
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.partial')
    try:
        save_file({'vae_input':latent},str(tmp))
        tmp.replace(p)
    finally:
        tmp.unlink(missing_ok=True)
    loaded=load_file(str(p))['vae_input']
    require(torch.equal(latent,loaded),'Saved replay input changed')
    return loaded,dict(path=study.rel(p),sha256=digest(p))


def verify_row(folder,row,condition,run,labels,order,stage):
    mark=folder/'rows'/(row['filename']+'.json')
    rec=read(mark)
    require(rec['id']==row['id']==condition['id'] and rec['seed']==row['seed']==condition['seed'] and
            rec['run']==run and rec['embedding']==condition['embedding'] and rec['order']==order and
            set(rec['images'])==set(labels.values()),'Changed rendered row, ordering or physical identities')
    session=read(folder/'sessions'/(rec['session']+'.json'))
    require(session['run']==run and session['capability']==[12,0] and session['generator_tf32']=={'matmul':False,'cudnn':True},
            'Foreign rendering session')
    for role,item in rec['images'].items():
        expected=folder/'images'/role/(row['filename']+'.png')
        require(ROOT/item['path']==expected and digest(expected)==item['sha256'],'Changed measured PNG '+role)
    if stage=='fit':
        p=folder/'latents'/(row['filename']+'.safetensors')
        require(rec['stock_rgb']==rec['replayed_stock_rgb'] and len(rec['stock_rgb'])==64 and
                ROOT/rec['latent']['path']==p and digest(p)==rec['latent']['sha256'], 'Damaged paired VAE latent or replay')
        with Image.open(ROOT/rec['images']['stock']['path']) as im:
            require(im.mode=='RGB' and im.size==(1024,1024) and hashlib.sha256(im.tobytes()).hexdigest()==rec['stock_rgb'],
                    'Persisted stock PNG differs from the exact same-trajectory RGB replay')
    return rec


def render_row(live,folder,row,order,labels,stage):
    if stage!='fit':
        images={}
        for label in order:
            live.decoder.activate(label)
            role=labels[label]
            images[role]=write_png(folder,role,row,live.image(row))
        return dict(images=images)
    live.decoder.activate('stock')
    with capture_vae_input(live.pipe.vae) as capture:
        ordinary=live.image(row)
    require(len(capture)==1,'Did not capture exactly one final VAE input')
    latent,stride=capture[0]
    latent,record=write_latent(folder,row,latent)
    images={}
    ordinary_rgb=hashlib.sha256(ordinary.tobytes()).hexdigest()
    replayed_rgb=None
    try:
        for label in order:
            live.decoder.activate(label)
            decoded=replay(live.pipe,latent,stride)
            if label=='stock':
                replayed_rgb=hashlib.sha256(decoded.tobytes()).hexdigest()
                require(ordinary_rgb==replayed_rgb and np.array_equal(np.asarray(ordinary),np.asarray(decoded)),
                        'Stock VAE replay RGB differs from the same realized ordinary trajectory')
            role=labels[label]
            images[role]=write_png(folder,role,row,decoded)
    finally:
        live.decoder.activate('stock')
    return dict(images=images,latent=record,stride=stride,stock_rgb=ordinary_rgb,replayed_stock_rgb=replayed_rgb)


def generation(stage,precision):
    protocol=study.register()
    spec=read(OUT/'protocol.json')
    winner=None if stage=='fit' else selection(spec)
    if winner=='stock':
        return
    labels=role_labels(stage,precision,winner)
    folder=base(stage,precision)
    save(folder/'execution.json',identity(protocol,stage,precision,labels,spec))
    run=digest(folder/'execution.json')
    live,session=None,None
    receipts=[]
    for i,(row,cond) in enumerate(zip(study.rows(stage),spec['conditions'][stage],strict=True)):
        mark=folder/'rows'/(row['filename']+'.json')
        order=label_order(stage,labels,i)
        if not mark.exists():
            if live is None:
                live=Live(precision,spec)
                session=live_session(folder,run)
            require(digest(study.emb_path(row))==cond['embedding'],'Changed cached prompt embedding')
            result=render_row(live,folder,row,order,labels,stage)
            save(mark,dict(id=row['id'],seed=row['seed'],run=run,session=session,embedding=cond['embedding'],order=order,**result))
        verify_row(folder,row,cond,run,labels,order,stage)
        receipts.append(digest(mark))
        if (i+1)%32==0:
            print(stage,precision,i+1,'rows',flush=True)
    save(folder/'generated.json',dict(run=run,rows=receipts,protocol=protocol,n=len(receipts),
         sessions={s.stem:digest(s) for s in sorted((folder/'sessions').glob('*.json'))}))


def collect_sources(stage):
    spec=read(OUT/'protocol.json')
    protocol=digest(OUT/'protocol.json')
    winner=None if stage=='fit' else selection(spec)
    panel=study.rows(stage)
    data=[dict(id=r['id'],seed=r['seed'],images={'real':dict(path=study.rel(Path(r['reference_image'])),
               sha256=spec['conditions'][stage][i]['reference'])}) for i,r in enumerate(panel)]
    inputs={}
    for precision in (['native'] if stage=='fit' else ['native','bf16']):
        folder=base(stage,precision)
        labels=role_labels(stage,precision,winner)
        ex=folder/'execution.json'
        require(read(ex)==identity(protocol,stage,precision,labels,spec),'Changed rendering identity')
        run=digest(ex)
        done=read(folder/'generated.json')
        order_hashes=[]
        for i,(row,cond) in enumerate(zip(panel,spec['conditions'][stage],strict=True)):
            rec=verify_row(folder,row,cond,run,labels,label_order(stage,labels,i),stage)
            require(done['sessions'][rec['session']]==digest(folder/'sessions'/(rec['session']+'.json')),
                    'Changed signed generating session')
            data[i]['images'].update(rec['images'])
            order_hashes.append(digest(folder/'rows'/(row['filename']+'.json')))
            require(digest(Path(row['reference_image']))==cond['reference'],'Changed matched real JPEG')
        require(done['run']==run and done['protocol']==protocol and done['n']==len(panel)
                and done['rows']==order_hashes,'Broken ordered physical evidence')
        inputs[precision]=digest(folder/'generated.json')
    result=dict(protocol=protocol,rows=data,generated=inputs)
    if stage=='holdout':
        result['selection']=digest(OUT/'selection.json')
    save(OUT/stage/'sources.json',result)
    return result


def timing(precision):
    protocol=study.register()
    spec=read(OUT/'protocol.json')
    winner=selection(spec)
    if winner=='stock':
        return
    folder=OUT/'clock'/precision
    panel=study.rows('holdout')[:13]
    order=['stock',winner] if precision=='native' else [winner,'stock']
    ident=identity(protocol,'clock',precision,order,spec)
    # Keep each published clock in one session. An interrupted block is rerun in full.
    mark=folder/'timing.json'
    if mark.exists():
        validate_clock(precision,spec,winner)
        return
    trial=folder/'sessions'/str(uuid4())
    save(trial/'execution.json',ident)
    run=digest(trial/'execution.json')
    measured={}
    for label in order:
        live=Live(precision,spec)
        live.decoder.activate(label)
        before=tensors_sha({'decoder.conv_out.weight':live.decoder.conv.weight,'decoder.conv_out.bias':live.decoder.conv.bias})
        require(before==spec['physics'][label]['tensors'],'Different installed clock coefficients')
        events=[]
        for i,row in enumerate(panel):
            torch.cuda.synchronize()
            start=perf_counter()
            image=live.image(row)
            torch.cuda.synchronize()
            seconds=perf_counter()-start
            events.append(dict(id=row['id'],seed=row['seed'],seconds=seconds,warmup=i<3))
            del image
        save(trial/(label+'.json'),dict(run=run,tensors=before,events=events))
        measured[label]=dict(path=study.rel(trial/(label+'.json')),sha256=digest(trial/(label+'.json')),
                             median_seconds=median(r['seconds'] for r in events[3:]))
        del live
        gc.collect()
        torch.cuda.empty_cache()
    save(mark,dict(protocol=protocol,selection=ident['selection'],trial=study.rel(trial),execution=run,
                   order=order,measured=measured))
    validate_clock(precision,spec,winner)


def validate_clock(precision,spec,winner):
    folder=OUT/'clock'/precision
    rec=read(folder/'timing.json')
    trial=ROOT/rec['trial']
    order=['stock',winner] if precision=='native' else [winner,'stock']
    require(trial.parent==folder/'sessions' and rec['order']==order and
            rec['protocol']==digest(OUT/'protocol.json') and rec['selection']==digest(OUT/'selection.json')
            and read(trial/'execution.json')==identity(rec['protocol'],'clock',precision,order,spec)
            and rec['execution']==digest(trial/'execution.json') and set(rec['measured'])==set(order),
            'Different timing session')
    out={}
    for label in order:
        raw=rec['measured'][label]
        path=trial/(label+'.json')
        log=read(path)
        require(ROOT/raw['path']==path and digest(path)==raw['sha256'] and log['tensors']==spec['physics'][label]['tensors']
                and log['run']==rec['execution'], 'Changed timing arm')
        events=log['events']
        require(len(events)==13 and all((e['id'],e['seed'],e['warmup'])==(r['id'],r['seed'],i<3)
                and np.isfinite(e['seconds']) and e['seconds']>0 for i,(e,r) in
                enumerate(zip(events,study.rows('holdout')[:13],strict=True))), 'Wrong timing observations')
        out[label]=median(e['seconds'] for e in events[3:])
        require(out[label]==raw['median_seconds'],'Different synchronized latency median')
    return out


def finish():
    import flux_vae_contrast_score as score
    protocol=study.register()
    spec=read(OUT/'protocol.json')
    score.select(study)
    winner=selection(spec)
    if winner=='stock':
        return
    score.holdout(study)
    seconds={p:validate_clock(p,spec,winner) for p in ('native','bf16')}
    save(OUT/'completion.json',dict(protocol=protocol,status='measured',winner=winner,alpha=spec['alpha'][winner],
         selection=digest(OUT/'selection.json'),holdout_fid=digest(OUT/'holdout_fid.json'),
         seconds=seconds,clock_sha256={p:digest(OUT/'clock'/p/'timing.json') for p in seconds},n=256))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['fit','holdout-native','holdout-bf16','clock-native','clock-bf16','finish'])
    stage=p.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if stage=='fit':
            generation('fit','native')
        elif stage=='finish':
            finish()
        elif stage.startswith('clock-'):
            timing(stage.split('-')[1])
        else:
            generation('holdout',stage.split('-')[1])
