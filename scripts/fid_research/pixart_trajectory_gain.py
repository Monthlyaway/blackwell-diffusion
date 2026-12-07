"""Optimize the two static native PixArt text gains by differentiating an image-distribution loss."""
import argparse
from contextlib import nullcontext
import fcntl
from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.research.deterministic_down import DeterministicDown, validate_layout
from blackwell_quant.runtime import ROOT, encode_manifest, encoder_cache_key, generate_one, load_pipeline, replace_layers
from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
from nunchaku.models.linear import SVDQW4A4Linear
import pixart_kv_fid_search as grid
from pixart_last_step_fit import CONFIG, STATE, read, sha_tensor
from pixart_last_step_paired2000 import T5, groups, objhash, paired_estimates
from pixart_terminal_gradient import digest, load_tensors, record, save_tensors
from pixart_terminal_up import pack_up
from pixart_text_kv_calibrate import load_calibration
from pixart_trajectory_panel import OUT, RADII, load
from run_experiments import state_fingerprint
from single_image_io import atomic_save_png

BASE, CENTER = grid.BASE, 'grid_center'
FAMILIES = ('full','terminal')


class FixedPixArtDown(DeterministicDown):
    """Apply the tested SANA reduction-order control to all PixArt native cores."""
    @torch.no_grad()
    def __init__(self, transformer):
        cores = {n:m for n,m in transformer.named_modules() if isinstance(m,SVDQW4A4Linear)}
        expected = {n+'.native' for n in read(CONFIG.parent/'layer_metadata.json')}
        if (set(cores) != expected or len(cores) != 280
                or any(m.rank != 32 or m.precision != 'nvfp4' or m.proj_down.dtype != torch.bfloat16 for m in cores.values())):
            raise ValueError('Expected 280 original rank-32 native PixArt cores')
        self.lut,self.validation = validate_layout(next(iter(cores.values())).proj_down.device)
        packer = NunchakuWeightPacker(4)
        self.modules = [(m,packer.unpack_lowrank_weight(m.proj_down.detach(),down=True).T.contiguous())
                        for m in cores.values()]
        self.validation.update(layers=len(cores), extra_weight_bytes=sum(x.numel()*x.element_size() for _,x in self.modules))
        self.active = False


def implementation():
    import pixart_native_vjp as nv
    import pixart_trajectory_metric as image_metric
    import pixart_trajectory_vjp as trajectory
    paths = [Path(p) for p in (__file__,nv.__file__,trajectory.__file__,image_metric.__file__,grid.__file__)]
    paths += [Path(__file__).with_name(n) for n in ('pixart_trajectory_panel.py','pixart_fid_cotangent.py',
              'pixart_text_kv_calibrate.py','pixart_clean_vjp.py','pixart_terminal_cpu_scorer.py')]
    paths += [ROOT/'src/blackwell_quant/research/deterministic_down.py']
    cfg = read(CONFIG)
    if (cfg['state_fingerprint'] != state_fingerprint(STATE)
            or any(digest(ROOT/'src/blackwell_quant'/n) != h for n,h in cfg['runtime_sha256'].items())):
        raise ValueError('Changed native checkpoint or runtime')
    entry = dict(protocol=digest(OUT/'protocol.json'),
                 sources={str(p.resolve().relative_to(ROOT)):digest(p) for p in paths},
                 native_config=digest(CONFIG),state=cfg['state_fingerprint'])
    record(OUT/'implementation.json',entry,immutable=True)
    return digest(OUT/'implementation.json')


def direction(g):
    v = np.asarray(g,dtype=np.float64)
    if v.shape != (2,) or not np.isfinite(v).all():
        raise ValueError('Expected two finite physical gain gradients')
    norm = np.max(np.abs(v))
    return -v/norm if norm else np.zeros(2)


def proposals(center, gradients):
    x = np.asarray(center)
    points = {BASE:[0.,0.],CENTER:list(center)}
    for family in FAMILIES:
        unit = direction(gradients[family])
        for j,radius in enumerate(RADII):
            # Operators accept FP32 gains. Quantize gain values identically in training and deployment.
            points[f'{family}_{j}']=(x + radius*unit).astype(np.float32).astype(float).tolist()
    return points


def packed_weights(points):
    calibrated = load_calibration()
    bank,seen,aliases,hashes = {},{},{},{}
    for arm,gains in points.items():
        if len(gains)!=2 or not np.isfinite(gains).all():
            raise ValueError('Invalid gain pair')
        packed={}
        for name,(a,b) in calibrated.items():
            g = gains[int(name.endswith('to_v'))]
            logical = (a.double() + g*(b.double()-a.double())).bfloat16()
            packed[name]=pack_up(logical)
        signature=objhash({n:sha_tensor(w) for n,w in packed.items()})
        aliases[arm]=seen.setdefault(signature,arm)
        hashes[arm]=signature
        if aliases[arm]==arm:
            bank[arm]=packed
    frozen=read(grid.OUT/'selection.json')
    if (hashes[BASE] != frozen['physical_sha256'][grid.BASE]
            or hashes[CENTER] != frozen['physical_sha256'][frozen['winner']]):
        raise ValueError('Starting physical weights differ from previously selected grid point')
    return bank,aliases,hashes


def runtime():
    exclusive()
    if '5090' not in torch.cuda.get_device_name() or torch.cuda.get_device_capability() != (12,0):
        raise ValueError('Require the target SM120 RTX 5090')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True


def embeddings(rows):
    cache=encode_manifest('pixart',rows,encoder_override=str(T5))
    return objhash([digest(cache/(encoder_cache_key(r)+'.pt')) for r in rows])


def capture(pipe, row, folder, identity):
    from pixart_trajectory_vjp import capture_trajectory
    data=folder/'captures'/(row['filename']+'.pt')
    png=folder/'images'/(row['filename']+'.png')
    receipt=folder/'rows'/(row['filename']+'.json')
    if receipt.exists():
        prev=read(receipt)
        if (prev['run'] != identity or prev['id'] != row['id'] or prev['seed'] != row['seed']
                or digest(data) != prev['trace'] or digest(png) != prev['png']):
            raise ValueError('Inconsistent capture receipt')
    else:
        trace,image=capture_trajectory(pipe,row)
        png.parent.mkdir(parents=True,exist_ok=True)
        atomic_save_png(image,png)
        save_tensors(data,trace)
        record(receipt,dict(run=identity,id=row['id'],seed=row['seed'],trace=digest(data),png=digest(png)),immutable=True)
    return data,png


def shared_center_features(gpu,rows,paths,spec):
    """Bind the common objective to exactly the same feature values on reruns and across optimizers."""
    from compare_flux_supervisors import read_feature
    from pixart_bias_search import score_precision
    from search_fid_features import cache_features
    archive=OUT/'fit_center_features.npz'
    receipt=OUT/'fit_center_features.json'
    meta=dict(source='fixed-order native PixArt center',protocol=digest(OUT/'protocol.json'), gains=spec['center'])
    source=dict(spec['scorer'], **meta, image_hashes=[digest(p) for p in paths])
    if receipt.is_file():
        frozen=read(receipt)
        if frozen['source']!=source:
            raise ValueError('Fixed-order center image bytes or scorer changed')
        x,_=read_feature(archive,rows,frozen['archive_sha256'],source)
        return x
    with score_precision():
        x=cache_features(archive,gpu,rows,paths,spec['scorer'],meta)
    if x.shape!=(len(rows),2048) or x.dtype!=np.float32 or not np.isfinite(x).all():
        raise ValueError('Invalid fixed-order training center features')
    record(receipt,dict(source=source,archive_sha256=digest(archive),features_sha256=sha_tensor(torch.from_numpy(x))),
           immutable=True)
    return x


def pilot_secants(pipe,ops,control,center,row,folder,gpu):
    """Compare the two STE components with finite differences on one fixed-order physical trajectory."""
    from pixart_trajectory_metric import generated_features
    radius=0.125
    paths=[]
    gains_run=[]
    for axis in range(2):
        for sign in (-1.,1.):
            g=torch.tensor(center,dtype=torch.float32,device='cuda')
            g[axis]+=sign*radius
            with control.enabled(), ops.at(g):
                image=generate_one(pipe,'pixart',row,1024,20)
            path=folder/'finite_difference'/f'axis{axis}_sign{int(sign):+d}.png'
            path.parent.mkdir(exist_ok=True,parents=True)
            atomic_save_png(image,path)
            paths.append(path)
            gains_run.append(g.tolist())
    feat=generated_features(gpu,paths)
    scalar=feat.astype(np.float64).sum(axis=1)/np.sqrt(feat.shape[1])
    return dict(gains=gains_run,fixed_order=True,radius=radius,images=[digest(p) for p in paths],
                scalar=scalar.tolist(),central_secants=((scalar[1::2]-scalar[::2])/(2*radius)).tolist(),
                scope='Single-prompt linear Inception readout, four actual changed physical trajectories. '
                      'Finite perturbations of discrete native weights and STE derivatives can differ.')


def fit_or_pilot(stage,spec,rows,impl):
    from pixart_native_vjp import NativePixArtVJP
    from pixart_trajectory_metric import generated_features, latent_cotangent, objective, training_reference
    from pixart_trajectory_vjp import capture_trajectory, trajectory_vjp
    is_pilot = stage=='pilot'
    folder=OUT/stage
    rows=rows[:1] if is_pilot else rows
    em=embeddings(rows)
    pipe=load_pipeline('pixart')
    replace_layers(pipe.transformer,STATE,'native')
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    pipe.vae.enable_gradient_checkpointing()
    control=FixedPixArtDown(pipe.transformer)
    ops=NativePixArtVJP(pipe.transformer)
    gains=torch.tensor(spec['center'],device='cuda',dtype=torch.float32,requires_grad=True)
    gpu=ImageEvaluator(device='cuda',batch_size=8)
    cpu=ImageEvaluator(device='cpu',batch_size=1)
    cpu._inception().eval().requires_grad_(False)
    execution=folder/'execution.json'
    record(execution,dict(impl=impl,embeddings=em,rows=[r['id'] for r in rows],gains=spec['center'],
                          device=torch.cuda.get_device_name(),mode=stage),immutable=True)
    run=digest(execution)
    elapsed=time.monotonic()
    with control.enabled(), ops.at(gains):
        captures=[capture(pipe,row,folder,run) for row in rows]
        paths=[p for _,p in captures]
        x=generated_features(gpu,paths) if is_pilot else shared_center_features(gpu,rows,paths,spec)
        if is_pilot:
            trace,image=capture_trajectory(pipe,rows[0])
            first=load_tensors(captures[0][0])
            with Image.open(paths[0]) as actual:
                pixel_exact=np.array_equal(np.asarray(actual.convert('RGB')),np.asarray(image))
            if not pixel_exact or not torch.equal(trace['x0'],first['x0']):
                raise ValueError('Fixed-order PixArt failed exact repeated generation')
            # A scalar clean-feature loss validates the graph without using N=1 for sample FID.
            loss=None
            cot=np.ones_like(x,dtype=np.float64)/np.sqrt(x.shape[1])
            del trace, first
        else:
            real=training_reference(rows)
            loss,cot=objective(x,real)
        terms=[]
        for i,((path,png),row) in enumerate(zip(captures,rows,strict=True)):
            target=folder/'gradients'/(row['filename']+'.json')
            keys=dict(run=run,id=row['id'],trace=digest(path),png=digest(png),
                      cotangent=sha_tensor(torch.from_numpy(cot[i])),feature=sha_tensor(torch.from_numpy(x[i])))
            if not target.exists():
                trace=load_tensors(path)
                dx,image_audit=latent_cotangent(pipe,gpu,cpu,trace['x0'],png,x[i],cot[i])
                grad,audit=trajectory_vjp(pipe,trace,dx,gains)
                steps=np.array(audit['per_step_gains'],dtype=np.float64)
                if (steps.shape != (20,2) or not np.isfinite(steps).all()
                        or not np.allclose(steps.sum(axis=0),grad.detach().cpu().numpy(),rtol=1e-5,atol=1e-8)
                        or (is_pilot and np.linalg.norm(grad.numpy())==0)):
                    raise ValueError('Failed trajectory gain-adjoint reconciliation')
                record(target,dict(**keys,full=grad.detach().cpu().double().tolist(),terminal=steps[-1].tolist(),
                                   image_audit=image_audit,trajectory_audit=audit),immutable=True)
                del trace
            item=read(target)
            if {k:item[k] for k in keys}!=keys:
                raise ValueError('Changed trajectory or feature gradient at resume')
            terms.append(item)
            print(stage,'adjoint',i+1,'/',len(rows),flush=True)
    summed={k:np.sum([entry[k] for entry in terms],axis=0).tolist() for k in FAMILIES}
    receipt=dict(run=run, n=len(rows),fid=loss,full_gradient=summed['full'],terminal_gradient=summed['terminal'],
                 per_row_receipts=objhash([digest(folder/'gradients'/(r['filename']+'.json')) for r in rows]),
                 features=sha_tensor(torch.from_numpy(x)),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                 deterministic_down=control.validation,physical_vjp=ops.proof,session_wall_seconds=time.monotonic()-elapsed)
    if is_pilot:
        receipt.update(repeated_pixels_exact=True,repeated_final_latent_exact=True,
                       physical_finite_difference=pilot_secants(pipe,ops,control,spec['center'],rows[0],folder,gpu))
    else:
        receipt.update(points=proposals(spec['center'],summed))
    record(folder/'completion.json',receipt,immutable=True)
    print(stage,'trajectory gradients',summed,flush=True)


def choose(points,aliases,scores):
    winners={}
    for family in FAMILIES:
        options=[CENTER,*(f'{family}_{j}' for j in range(len(RADII)))]
        winners[family]=min(options,key=lambda arm:scores[aliases[arm]]['fid'])
    return winners


def evaluate(stage,spec,rows,impl):
    fit=OUT/'fit/completion.json'
    if read(OUT/'fit/execution.json')['impl']!=impl or read(fit)['run']!=digest(OUT/'fit/execution.json'):
        raise ValueError('Changed fitted gradient implementation')
    points=read(fit)['points']
    bank,aliases,hashes=packed_weights(points)
    roles={k:v for k,v in aliases.items()}
    search=OUT/'search/selection.json'
    if stage=='confirm':
        selected=read(search)
        if (selected['fit']!=digest(fit) or selected['physical']!=hashes or selected['aliases']!=aliases
                or selected['winners']!=choose(points,aliases,selected['scores'])):
            raise ValueError('Gradient search selection changed')
        roles={BASE:BASE,CENTER:aliases[CENTER],**{k:aliases[v] for k,v in selected['winners'].items()},grid.MIXED:grid.MIXED}
    arms=list(dict.fromkeys(roles.values()))
    folder=OUT/stage
    em=embeddings(rows)
    deploy=grid.Deployment({k:bank[k] for k in arms if k!=grid.MIXED},mixed=grid.MIXED in arms)
    ctx=FixedPixArtDown(deploy.native.transformer).enabled() if stage=='search' else nullcontext()
    execution=folder/'execution.json'
    record(execution,dict(impl=impl,fit=digest(fit),embeddings=em,roles=roles,physical=hashes,
                          manifest=spec['panels'][stage]['manifest'],device=torch.cuda.get_device_name(),
                          deterministic_reduction=stage=='search',selection=digest(search) if stage=='confirm' else None),immutable=True)
    run=digest(execution)
    with ctx:
        banks,report=grid.measure(folder,rows,arms,run,spec['scorer'],deploy)
    if stage=='search':
        winners=choose(points,aliases,report['scores'])
        record(search,dict(**report,fit=digest(fit),physical=hashes,aliases=aliases,points=points,winners=winners),immutable=True)
        print('FID100 full and terminal winners',winners,flush=True)
        return
    secs=grid.benchmark(folder,deploy,rows,arms,run)
    labels=groups(rows)
    contrasts={f'full_minus_{b}':paired_estimates(banks[roles['full']],banks[roles[b]],banks['reference'],labels)
               for b in (CENTER,'terminal',BASE,grid.MIXED)}
    record(folder/'completion.json',dict(**report,roles=roles,points=points,seconds=secs,contrasts=contrasts,
           latency=digest(folder/'latency.json'),selection=digest(search),status='measured'),immutable=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['bind','pilot','fit','search','confirm'])
    stage=parser.parse_args().stage
    spec,panels=load()
    with (OUT/'.driver.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        impl=implementation()
        if stage=='bind':
            return
        runtime()
        if stage in ('pilot','fit'):
            if stage=='fit' and (not (OUT/'pilot/completion.json').is_file()
                    or read(OUT/'pilot/execution.json')['impl']!=impl):
                raise ValueError('Expected a successful pilot on the same implementation')
            fit_or_pilot(stage,spec,panels['fit'],impl)
        else:
            evaluate(stage,spec,panels[stage],impl)


if __name__=='__main__':
    main()
