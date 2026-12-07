"""Preregister and fit one constant SANA terminal latent shift from ordinary MJHQ image FID."""
import argparse
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from blackwell_quant.evaluation import ImageEvaluator
from pixart_clean_vjp import decoded_rgb_uint8
from pixart_fid_cotangent import fid_cotangent
from pixart_poll_winner import store_result
from pixart_terminal_cpu_scorer import cpu_features_and_vjp
import sana_mjhq_channel_capture as cap
import sana_mjhq_channel_optimizer as parent
from sana_offset_gradients import OUT, ROOT, l2_step
from single_image_io import atomic_save_png
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import digest, read, require


def shifted(z,velocity_offset,sigma):
    require(z.ndim==4 and z.shape[1:]==(32,32,32) and z.dtype==torch.float32 and
            velocity_offset.shape==(32,) and z.device==velocity_offset.device,'Invalid terminal offset or native latent')
    return z-velocity_offset.to(dtype=z.dtype).reshape(1,32,1,1)*sigma


@contextmanager
def ordinary_offset(scheduler, values, device):
    """Apply the saved correction only after the twentieth stock solver update, before DC-AE casts to BF16."""
    b=torch.as_tensor(values,dtype=torch.float32,device=device)
    require(b.shape==(32,) and bool(torch.isfinite(b).all()),'Invalid frozen terminal offset')
    original=scheduler.step
    count=0
    @wraps(original)
    def step(*args,**kwargs):
        nonlocal count
        result=original(*args,**kwargs)
        count+=1
        require(count<=20 and kwargs.get('return_dict') is False and len(result)==1,'Wrong production solver call')
        if count==20:
            require(len(scheduler.sigmas)==21 and len(scheduler.timesteps)==20,'Wrong stock solver grid')
            return (shifted(result[0],b,scheduler.sigmas[-2].item()),)
        return result
    scheduler.step=step
    try:
        yield
        require(count==20,'Did not observe all SANA solver calls')
    finally:
        scheduler.step=original


def register():
    sources=[OUT/'protocol.json',ROOT/'results/sana/hidden_rank_fid_v1/diagnostics.json',
             cap.OUT/'capture_protocol.json',cap.OUT/'train120.json',cap.OUT/'holdout_protocol.json',
             Path(__file__),Path(parent.__file__),Path(cap.__file__),Path(shifted.__code__.co_filename),
             Path(cpu_features_and_vjp.__code__.co_filename),Path(fid_cotangent.__code__.co_filename)]
    spec=dict(sources={str(p.resolve().relative_to(ROOT)):digest(p) for p in sources},
              training='Once the previously frozen eight-QDiff half-gradient dot is positive and the upstream captured stock '
                       '120 matched MJHQ images are complete, reuse each exact native stock latent and matched real. '
                       'Differentiate the actual standard 120-image FID through the native BF16 DC-AE and clean Inception '
                       'straight-through derivative. Optimize a 32-vector common to all spatial positions, injected into '
                       'the final FP32 receiver latent as -sigma20 * offset before normal BF16 decoding. '
                       'This differs from multiplying v19-v20 by 32 coefficients. Use a single L2 step in the negative '
                       'summed gradient direction with RMS equal to the frozen eight-prompt cross-repeat radius. '
                       'No grid or new denoiser call. Render all proposed native-prefix PNGs. Retain stock on exact ties.',
              holdout='Only a lower physical FID120 advances. Use unchanged ID/seed/JPEG rows of the existing independent '
                      '400-prompt SANA MJHQ confirmation manifest. Generate two fresh ordinary 20-step native images per prompt, '
                      'stock and frozen candidate, with order alternating by prompt. Report standard 2048-feature matched '
                      'FID400, paired category-balanced deletion sensitivity and interleaved end-to-end latency '
                      '(3 warmups and 10 synchronized timed calls per arm, cached embeddings to PIL). '
                      'A physical point advances only for lower actual FID400 and at most 5% median slowdown. '
                      'The 400 panel has been studied previously. This does not supply an unseen final5000 result.',
              surface='Released third-party SANA native NVFP4 weights, scheduler, 20 original denoiser calls and original BF16 '
                      'decoder are retained. Exactly one broadcast-vector correction after last solver update.')
    store_result(OUT/'mjhq_protocol.json',spec)
    return digest(OUT/'mjhq_protocol.json')


def fit():
    protocol=register()
    pilot=read(OUT/'pilot.json')
    require(pilot['protocol']==digest(OUT/'protocol.json') and pilot['advance'],'Pilot failed the frozen half-split gate')
    rows,_=cap.register()
    cap._verify_capture(rows)
    x,y=parent.stock_bank(rows)
    base,cot=fid_cotangent(x,y)
    require(abs(base-gaussian_fid(x,y))<1e-7,'Different baseline input FID')
    cap.midpoint.prepare_device()
    vae=parent.decoder()
    cpu=ImageEvaluator(device='cpu',batch_size=1)
    sigma=float(read(cap.OUT/'capture_protocol.json')['sigmas'][-2])
    origin=dict(protocol=protocol,stock=digest(cap.OUT/'stock_fid.json'),pilot=digest(OUT/'pilot.json'))
    grads=[]
    folder=OUT/'mjhq_rows'
    folder.mkdir(exist_ok=True)
    for i,r in enumerate(rows):
        p=folder/(r['filename']+'.json')
        row=dict(id=r['id'],seed=r['seed'],capture=digest(cap.receipt_path(r)),
                 input_feature=parent.word_hash(x[i]),cotangent=parent.word_hash(cot[i]),**origin)
        if not p.exists():
            state=cap.load_state(r,'cuda')
            b=torch.zeros(32,dtype=torch.float32,device='cuda',requires_grad=True)
            rgb=parent.decoded(vae,shifted(state['stock_latent'],b,sigma))
            with Image.open(cap.stock_png(r)) as im:
                require(np.array_equal(np.asarray(im),decoded_rgb_uint8(rgb)[0]),'Stock terminal replay changed RGB')
            ig,stats=cpu_features_and_vjp(rgb.detach().cpu(),cpu,torch.tensor(cot[i:i+1],dtype=torch.float32),
                                          torch.from_numpy(x[i:i+1]))
            g,=torch.autograd.grad(rgb,b,grad_outputs=ig.to(rgb))
            store_result(p,dict(**row,gradient=g.detach().double().cpu().tolist(),feature_check=stats))
        saved=read(p)
        require(all(saved[k]==v for k,v in row.items()),'Stale MJHQ VJP')
        grads.append(saved['gradient'])
    gradient=np.asarray(grads).sum(0)
    vector=l2_step(gradient,pilot['budget']['radius'])
    b=torch.as_tensor(vector,dtype=torch.float32,device='cuda')
    proposal=OUT/'mjhq_proposal.json'
    store_result(proposal,dict(**origin,rows=[digest(folder/(r['filename']+'.json')) for r in rows],gradient=gradient.tolist(),
                               offset=vector.tolist(),radius=pilot['budget']['radius'],predicted_delta=float(gradient@vector)))
    pngdir=OUT/'mjhq_candidate'
    pngdir.mkdir(exist_ok=True)
    paths=[]
    for r in rows:
        path=pngdir/(r['filename']+'.png')
        marker=pngdir/(r['filename']+'.json')
        row_origin=dict(id=r['id'],capture=digest(cap.receipt_path(r)),proposal=digest(proposal))
        if not marker.exists():
            state=cap.load_state(r,'cuda')
            with torch.no_grad():
                rgb=parent.decoded(vae,shifted(state['stock_latent'],b,sigma))
                atomic_save_png(Image.fromarray(decoded_rgb_uint8(rgb)[0]),path)
            store_result(marker,dict(**row_origin,image=digest(path)))
        receipt=read(marker)
        require(all(receipt[k]==v for k,v in row_origin.items()) and receipt['image']==digest(path),'Mismatched candidate PNG')
        paths.append(path)
    fx,fy,score=cap.score_paths(rows,paths)
    require(np.array_equal(fy,y) and abs(score-gaussian_fid(fx,fy))<1e-7,'Reference or FID mismatch')
    features=OUT/'mjhq_features.npz'
    parent.save_bank(features,ids=np.array([r['id'] for r in rows]),candidate=fx,stock=x,reference=y)
    store_result(OUT/'mjhq_selection.json',dict(**origin,proposal=digest(proposal),features=digest(features),
                 ids=[r['id'] for r in rows],new_pngs=[digest(p) for p in paths],
                 scores=dict(stock=base,candidate=score),winner='offset' if score<base else 'stock'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('register','fit'))
    if cli.parse_args().stage=='register':
        register()
    else:
        fit()
