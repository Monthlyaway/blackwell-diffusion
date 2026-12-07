"""Passive sampled-latent observation of the fixed-down PixArt physical K/V secants."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.stats import spearmanr
import torch

from compare_flux_supervisors import read_feature
from pixart_last_step_fit import read, sha_tensor
from pixart_last_step_paired2000 import objhash
from pixart_clean_vjp import decoded_rgb_uint8
from pixart_terminal_gradient import digest, load_tensors, record
from pixart_trajectory_metric import training_reference
from pixart_fid_cotangent import fid_cotangent
from pixart_trajectory_panel import OUT as TRAIN
from search_fid_features import fid_terms

SEC = TRAIN.parent/'trajectory_gain_finite_difference_v1'
OUT = TRAIN.parent/'secant_trajectory_v1'
PROBES = ('k_minus','k_plus','v_minus','v_plus')
H=.125
STRIDE=4
STEPS=20


def prepare():
    design=read(SEC/'protocol.json')['design']
    fit=read(TRAIN/'fit.json')
    if (design['probe_step']!=H or design['center']!=[.5,.5] or len(fit)!=40
            or design['panels']['fit']['manifest']!=digest(TRAIN/'fit.json') or set(design['physical_probes'])!=set(PROBES)):
        raise ValueError('Expected the registered four-probe trajectory experiment')
    spec=dict(fit=digest(TRAIN/'fit.json'),objective=digest(SEC/'protocol.json'),parent=digest(TRAIN/'protocol.json'),
        physical_points=design['physical_probes'],center=design['center'],source=digest(Path(__file__)),
        observation='Store detached next latent after each of the 20 actual solver calls. Use all four channels '
            'and original coordinates 0,4,... on both axes. Copy exact BF16 or FP32 values to compact FP32 arrays. '
            'Hash the RGB returned by the ordinary generator. Equal-arm retries must reproduce traces and RGB.',
        definition='For physical plus/minus at h=.125 and measured center define O=(plus-minus)/2 and '
            'E=(plus+minus)/2-center. Report pooled norm of O/h, E/O norm ratio, and RMS relative endpoint shift. '
            'Also report per-prompt norms and the first timepoint each pooled E/O reaches 0.5 and 1.0. '
            'Apply the same definitions to complete clean features. Indexed steps are one-based.',
        association='Per axis, D=(FIDplus-FIDminus)/(2h)-dot(dFIDcenter/dfeatures,(Fplus-Fminus)/(2h)). '
            'Delete the same generated row in all three feature banks, keeping all 2500 real rows, and recompute '
            'the center cotangent. Use abs(n*D-(n-1)*D_without_i) as prompt sensitivity. Report descriptive '
            'Spearman correlations with per-prompt E/O at steps 1,5,10,15,20 and in Inception features. Also '
            'compare to abs(row feature projection minus row STE gain derivative). The absolute scalar FID '
            'secant minus STE gap is not assigned causally to a layer, timestep or norm. No search changes.',
        sampled_steps=[1,5,10,15,20],steps=STEPS,stride=STRIDE)
    path=OUT/'design.json'
    if path.exists():
        if read(path)['design']!=spec:
            raise ValueError('Trajectory observation protocol changed')
    else:
        if (SEC/'fit/execution.json').exists():
            raise ValueError('Register passive observation before the four physical probes')
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=spec,
            parent_pilot_complete=(TRAIN/'pilot/completion.json').exists(),
            parent_fit_started=(TRAIN/'fit/execution.json').exists()),immutable=True)
    return spec,fit


def raw_rgb(image):
    if image.mode!='RGB':
        raise ValueError('Expected RGB generator output')
    return hashlib.sha256(image.tobytes()).hexdigest()


def check_trace(path,identity,image=None):
    with np.load(path,allow_pickle=False) as archive:
        meta=json.loads(str(archive['meta']))
        values=archive['latents']
        t=archive['timesteps']
    shape=meta['latent_shape']
    if (any(meta.get(k)!=v for k,v in identity.items()) or shape[:2]!=[1,4] or len(shape)!=4
            or meta['latent_dtype'] not in ('torch.bfloat16','torch.float32')
            or meta['row_coordinates']!=list(range(0,shape[2],STRIDE))
            or meta['col_coordinates']!=list(range(0,shape[3],STRIDE))
            or values.shape!=(STEPS,4,len(meta['row_coordinates']),len(meta['col_coordinates']))
            or t.shape!=(STEPS,) or t.dtype.kind not in 'iu' or not np.all(np.diff(t)<0)
            or values.dtype!=np.float32 or not np.isfinite(values).all()
            or hashlib.sha256(values.tobytes()).hexdigest()!=meta['sample_sha256']
            or t.tolist()!=meta['timesteps']):
        raise ValueError(f'Passive trajectory differs from its capture at {path}')
    if image is not None and (raw_rgb(image)!=meta['rgb_sha256'] or list(image.size)!=meta['image_size']):
        raise ValueError(f'Trajectory RGB differs from the physical image at {path}')
    return meta,values,t


def publish(path,identity,values,t,shape,dtype,image):
    meta=dict(**identity,latent_shape=shape,latent_dtype=dtype,row_coordinates=list(range(0,shape[2],STRIDE)),
              col_coordinates=list(range(0,shape[3],STRIDE)),timesteps=t.tolist(),rgb_sha256=raw_rgb(image),
              image_size=list(image.size),sample_sha256=hashlib.sha256(values.tobytes()).hexdigest())
    if path.exists():
        old,_,_=check_trace(path,identity,image)
        if old!=meta:
            raise ValueError(f'Retry differs from the captured physical trajectory at {path}')
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        try:
            np.savez(f,latents=values,timesteps=t,meta=json.dumps(meta,sort_keys=True))
            f.close()
            check_trace(tmp,identity,image)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def identity(r,a,run,hashes,gains):
    return dict(run=run,id=r['id'],filename=r['filename'],prompt=r['prompt'],seed=r['seed'],arm=a,
                gains=gains[a],physical_sha256=hashes[a],design_sha256=digest(OUT/'design.json'))


def observe_image(normal,scheduler,arm,row,path,ident):
    samples=[]
    times=[]
    shape=None
    dtype=None
    original=scheduler.step

    @wraps(original)
    def observed(model_output,timestep,sample,*args,**kwargs):
        nonlocal shape,dtype
        answer=original(model_output,timestep,sample,*args,**kwargs)
        x=answer[0]
        if x.ndim!=4 or x.shape[:2]!=(1,4) or x.dtype not in (torch.bfloat16,torch.float32):
            raise ValueError('Unexpected ordinary solver latent')
        if shape is None:
            shape,dtype=list(x.shape),str(x.dtype)
        if list(x.shape)!=shape or str(x.dtype)!=dtype:
            raise ValueError('Latent dtype or dimension changed across denoising steps')
        samples.append(x.detach()[0,:,::STRIDE,::STRIDE].clone(memory_format=torch.contiguous_format))
        times.append(torch.as_tensor(timestep).detach().reshape(()).clone())
        return answer

    with patch.object(scheduler,'step',observed):
        image=normal(arm,row)
    if len(samples)!=STEPS:
        raise ValueError('Physical generator returned before all denoising steps')
    # One compact host transfer after image generation; preserve the generator and scheduler states.
    values=torch.stack(samples).to(device='cpu',dtype=torch.float32).contiguous().numpy()
    timesteps=torch.stack(times).cpu().numpy()
    publish(path,ident,values,timesteps,shape,dtype,image)
    return image


def checked_ids(rows,folder,run,arms,hashes,gains,*,complete):
    receipts=[]
    for r in rows:
        path=folder/'rows'/(r['filename']+'.json')
        if not path.exists() and not complete:
            continue
        row=read(path)
        if (row['run']!=run or row['id']!=r['id'] or row['seed']!=r['seed'] or set(row['order'])!=set(arms)
                or set(row['images'])!=set(arms)):
            raise ValueError('Physical image receipt changed')
        for a in arms:
            source=folder/'images'/a/(r['filename']+'.png')
            if digest(source)!=row['images'][a]:
                raise ValueError('Physical PNG hash differs from the measured receipt')
            tracefile=OUT/'captures'/a/(r['filename']+'.npz')
            with Image.open(source) as image:
                check_trace(tracefile,identity(r,a,run,hashes,gains),image)
            receipts.append(digest(tracefile))
    return objhash(receipts)


@contextmanager
def capture_secant_trajectories(deploy,folder,run,hashes,arms):
    design,rows=prepare()
    execution=read(folder/'execution.json')
    points={**design['physical_points'],'grid_center':design['center']}
    if (folder.resolve()!=(SEC/'fit').resolve() or digest(folder/'execution.json')!=run or not execution['fixed_down']
            or execution['manifest']!=design['fit'] or execution['physical']!=hashes or execution['arms']!=list(arms)
            or not set(arms)<=set(points) or not set(PROBES)<=set(arms) or len({hashes[a] for a in PROBES})!=4):
        raise ValueError('Observation requires four distinct registered physical probes')
    lookup={r['id']:r for r in rows}
    old=deploy.image
    def observed(a,r):
        if a not in arms or lookup.get(r['id'])!=r or deploy.current!=a:
            raise ValueError('Physical probe arm, installed weights or prompt changed')
        return observe_image(old,deploy.native.scheduler,a,r,OUT/'captures'/a/(r['filename']+'.npz'),
                             identity(r,a,run,hashes,points))
    checked_ids(rows,folder,run,arms,hashes,points,complete=False)
    with patch.object(deploy,'image',observed):
        yield
    captures=checked_ids(rows,folder,run,arms,hashes,points,complete=True)
    record(OUT/'capture.json',dict(run=run,n=len(rows),arms=list(arms),capture_sha256=captures,
           ordered_physical_receipts=objhash([digest(folder/'rows'/(r['filename']+'.json')) for r in rows]),
           design_sha256=digest(OUT/'design.json')),immutable=True)


def geometry(minus,center,plus,h):
    """Vectors have leading sample axis. Return pooled norm ratios and per-sample quantities."""
    if minus.shape!=center.shape or center.shape!=plus.shape or len(center)<2 or h<=0:
        raise ValueError('Expected three matched arrays and a positive physical step')
    m,c,p=[np.asarray(x,dtype=np.float64).reshape(len(x),-1) for x in (minus,center,plus)]
    odd=(p-m)*.5
    even=(p-c+m-c)*.5
    norm=lambda x:np.linalg.norm(x,axis=1)
    o,e=norm(odd),norm(even)
    delta=np.sqrt((norm(p-c)**2+norm(m-c)**2)*.5)
    def ratio(a,b):
        return float(a/b) if b>0 else None
    def rowratio(x,y):
        return [ratio(a,b) for a,b in zip(x,y,strict=True)]
    return dict(odd_rms_l2=float(np.sqrt(np.mean(o**2))),even_rms_l2=float(np.sqrt(np.mean(e**2))),
        slope_rms_l2=float(np.sqrt(np.mean(o**2))/h),pooled_even_over_odd=ratio(np.linalg.norm(e),np.linalg.norm(o)),
        pooled_relative_shift=ratio(np.linalg.norm(delta),np.linalg.norm(c)),
        per_prompt=dict(odd_l2=o.tolist(),even_l2=e.tolist(),slope_l2=(o/h).tolist(),
                        even_over_odd=rowratio(e,o),relative_shift=rowratio(delta,norm(c))))


def fid_gap(center,minus,plus,real,h):
    center_score,g=fid_cotangent(center,real)
    v=(plus.astype(np.float64)-minus.astype(np.float64))/(2*h)
    true=(fid_terms(plus,real)['fid']-fid_terms(minus,real)['fid'])/(2*h)
    contributions=np.einsum('ij,ij->i',g,v)
    projected=float(contributions.sum())
    return dict(true=true,projected=projected,gap=true-projected,center_fid=center_score,
                projected_rows=contributions.tolist())


def associations(row_values,target):
    x=np.array([np.nan if a is None else a for a in row_values])
    y=np.asarray(target)
    valid=np.isfinite(x)&np.isfinite(y)
    rho=None
    if valid.sum()>2 and np.ptp(x[valid]) and np.ptp(y[valid]):
        rho=float(spearmanr(x[valid],y[valid]).statistic)
    return dict(n=int(valid.sum()),rho=rho)


def analyze():
    design,rows=prepare()
    folder=SEC/'fit'
    run=digest(folder/'execution.json')
    execution=read(folder/'execution.json')
    completed=read(folder/'completion.json')
    args=(rows,folder,run,execution['arms'],execution['physical'],{**design['physical_points'],'grid_center':design['center']})
    if (read(OUT/'capture.json')['capture_sha256']!=checked_ids(*args,complete=True) or completed['run']!=run
            or completed['ordered_receipts_sha256']!=read(OUT/'capture.json')['ordered_physical_receipts']
            or completed['fit_manifest']!=design['fit'] or completed['physical']!=execution['physical']):
        raise ValueError('Endpoint images, observations or objective changed')
    peer=TRAIN/'fit'
    origin=read(peer/'completion.json')
    origin_run=digest(peer/'execution.json')
    training=read(peer/'execution.json')
    if (origin['run']!=origin_run or training['rows']!=[r['id'] for r in rows] or training['gains']!=design['center']
            or training['embeddings']!=execution['embeddings'] or training['impl']!=execution['parent_impl']):
        raise ValueError('Original center trajectory is not the registered fixed-order run')
    n=len(rows)
    center=[]
    latent={a:[] for a in PROBES}
    rgb=[]
    gradients=[]
    gradient_receipts=[]
    timestep_ids=None
    for r in rows:
        name=r['filename']
        path=peer/'captures'/(name+'.pt')
        image=peer/'images'/(name+'.png')
        receipt=read(peer/'rows'/(name+'.json'))
        if (receipt['run']!=origin_run or receipt['id']!=r['id'] or receipt['seed']!=r['seed']
                or receipt['trace']!=digest(path) or receipt['png']!=digest(image)):
            raise ValueError('Center trace or RGB provenance changed')
        trace=load_tensors(path)
        with Image.open(image) as im:
            if not np.array_equal(np.asarray(im),decoded_rgb_uint8(trace['decoded'])[0]):
                raise ValueError('Center trace decode differs from the registered PNG')
        rgb.append(receipt['png'])
        center.append(torch.stack([s['next'][0,:,::STRIDE,::STRIDE] for s in trace['steps']]).float().numpy())
        tt=trace['timesteps'].tolist()
        if timestep_ids is not None and timestep_ids!=tt:
            raise ValueError('Center timestep schedule changed across prompts')
        timestep_ids=tt
        for a in PROBES:
            meta,x,t=check_trace(OUT/'captures'/a/(name+'.npz'),identity(r,a,run,execution['physical'],design['physical_points']))
            if t.tolist()!=tt or tuple(meta['latent_shape'])!=tuple(trace['x0'].shape):
                raise ValueError('Physical probe and center latent or schedule mismatch')
            latent[a].append(x)
        gradpath=peer/'gradients'/(name+'.json')
        g=read(gradpath)
        if g['run']!=origin_run or g['id']!=r['id'] or g['trace']!=receipt['trace'] or g['png']!=receipt['png']:
            raise ValueError('STE receipt uses a different center trajectory')
        gradient_receipts.append(digest(gradpath))
        gradients.append(g)
    if origin['per_row_receipts']!=objhash(gradient_receipts):
        raise ValueError('Center per-row STE derivatives changed')
    center=np.stack(center)
    lat={a:np.stack(v) for a,v in latent.items()}
    ctr=read(TRAIN/'fit_center_features.json')
    expected=dict(execution['scorer'],source='fixed-order native PixArt center',protocol=design['parent'],
                  gains=design['center'],image_hashes=rgb)
    cf,_=read_feature(TRAIN/'fit_center_features.npz',rows,ctr['archive_sha256'],expected)
    checksum=lambda x:sha_tensor(torch.from_numpy(x))
    if ctr['source']!=expected or checksum(cf)!=completed['center_features'] or checksum(cf)!=origin['features']:
        raise ValueError('Center clean feature matrix differs')
    ff={}
    for a in PROBES:
        pngs=[digest(folder/'images'/a/(r['filename']+'.png')) for r in rows]
        ff[a],_=read_feature(folder/'features'/(a+'.npz'),rows,completed['endpoint_archives'][a],dict(
            execution['scorer'],run=run,source=a,physical_sha256=execution['physical'][a],
            ordered_receipts_sha256=completed['ordered_receipts_sha256'],image_hashes=pngs))
        if checksum(ff[a])!=completed['endpoint_features'][a]:
            raise ValueError('Endpoint feature matrix differs')
    real=training_reference(rows)
    _,cot=fid_cotangent(cf,real)
    if checksum(real)!=completed['real_features']:
        raise ValueError('Real reference changed')
    # Different BLAS teams can change the last bits of the empirical-FID cotangent.
    # Check the feature sources exactly and the projected scalar numerically below.
    cot_hash_matches=checksum(cot)==completed['cotangent_sha256']
    row_cot_matches=[]
    for c,x,g in zip(cot,cf,gradients,strict=True):
        row_cot_matches.append(checksum(c)==g['cotangent'])
        if checksum(x)!=g['feature']:
            raise ValueError('Prompt STE receipt uses different center features')
    axes={}
    for axis,(m,p) in enumerate((PROBES[:2],PROBES[2:])):
        stats=[geometry(lat[m][:,j],center[:,j],lat[p][:,j],H) for j in range(STEPS)]
        image_geometry=geometry(ff[m],cf,ff[p],H)
        gap=fid_gap(cf,ff[m],ff[p],real,H)
        if (abs(gap['true']-completed['fid_secant']['components'][axis])>1e-7 or
                abs(gap['projected']-completed['projected_feature_secant']['components'][axis])>1e-7):
            raise ValueError('Physical scalar and projected feature derivatives failed reproduction')
        pseudo=[]
        for i in range(n):
            keep=np.arange(n)!=i
            d=fid_gap(cf[keep],ff[m][keep],ff[p][keep],real,H)
            pseudo.append(n*gap['gap']-(n-1)*d['gap'])
        ste=np.array([g['full'][axis] for g in gradients],dtype=np.float64)
        if not np.isclose(ste.sum(),origin['full_gradient'][axis],atol=1e-8,rtol=1e-7):
            raise ValueError('Aggregate STE derivative does not reproduce the center fit')
        model_gap=np.asarray(gap['projected_rows'])-ste
        response={str(s):stats[s-1] for s in design['sampled_steps']}
        response['features']=image_geometry
        corr={label:dict(fid_gap_absolute_pseudovalue=associations(v['per_prompt']['even_over_odd'],np.abs(pseudo)),
                         projected_minus_ste_absolute=associations(v['per_prompt']['even_over_odd'],np.abs(model_gap)))
              for label,v in response.items()}
        axes['kv'[axis]]=dict(trajectory=stats,inception=image_geometry,fid=gap,ste_component=float(ste.sum()),
            projected_minus_ste=float(model_gap.sum()),projected_minus_ste_rows=model_gap.tolist(),fid_gap_delete_pseudovalues=pseudo,
            associations=corr,first_pooled_ratio_at_least={str(b):next((i+1 for i,x in enumerate(stats)
                if x['pooled_even_over_odd'] is not None and x['pooled_even_over_odd']>=b),None) for b in (.5,1.)})
    result=dict(design_sha256=digest(OUT/'design.json'),capture_sha256=digest(OUT/'capture.json'),
                center_fit=digest(peer/'completion.json'),secant_fit=digest(folder/'completion.json'),
                ids=[r['id'] for r in rows],timesteps=timestep_ids,n=n,axes=axes,
                recomputed_secant_cotangent_hash_exact=cot_hash_matches,
                recomputed_ste_cotangent_rows_hash_exact=row_cot_matches)
    record(OUT/'result.json',result,immutable=True)
    print({k:(a['fid']['true'],a['fid']['projected'],a['first_pooled_ratio_at_least']) for k,a in axes.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','analyze'))
    if parser.parse_args().stage=='prepare':
        prepare()
    else:
        analyze()
