"""A direct image-FD adjoint for a constant terminal flow offset and the measured teacher correction."""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from pixart_poll_winner import store_result
from sana_terminal_channel_fid import (FloatConvolutionBackward, bind, channel_derivative, cpu_features_and_vjp,
                                       decode, decoded_rgb_uint8, decoder_model, fid_cotangent, native_state, scalar,
                                       source, updated)
from verify_flux_prompt_gain import digest, read, require


ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/sana/terminal_offset_fid_v1'


def scale_radius(stock,repeat,teacher):
    x,r,y=[field.astype(np.float64).mean(axis=(-2,-1)) for field in (stock,repeat,teacher)]
    require(x.shape==r.shape==y.shape and x.ndim==2 and len(x)>1,'Mismatched paired native flow')
    cross=float(np.mean((y-x)*(y-r)))
    return dict(cross=cross,radius=float(np.sqrt(max(0.,cross))),
                native_repeat_mean_mse=float(np.mean((x-r)**2)),native_teacher_mean_mse=float(np.mean((x-y)**2)))


def l2_step(gradient,radius):
    g=np.asarray(gradient,dtype=np.float64)
    require(g.shape==(32,) and np.isfinite(g).all() and np.isfinite(radius) and radius>=0,'Wrong terminal step arguments')
    norm=np.linalg.norm(g)
    return -g*(np.sqrt(len(g))*radius/norm) if norm>0 else np.zeros_like(g)


def protocol():
    OUT.mkdir(parents=True,exist_ok=True)
    hidden=ROOT/'results/sana/hidden_rank_fid_v1'
    files=[Path(__file__),hidden/'diagnostics.json',hidden/'axis.json',
           scalar.OUT/'features.npz',scalar.OUT/'feature_verification.json',source.OUT/'features.npz',
           ROOT/'results/sana/terminal_channel_fid_v1/gradient.json',
           Path(cpu_features_and_vjp.__code__.co_filename),Path(channel_derivative.__code__.co_filename),
           Path(fid_cotangent.__code__.co_filename)]
    design=dict(sources={str(p.resolve().relative_to(ROOT)):digest(p) for p in files},
        pilot='Use eight historical QDiff native terminal samples, 400 fixed stock anchor images and 2500 real features. '
              'Recompute the physical BF16 decoder plus clean image-FD cotangent. Sum the terminal flow cotangent over '
              'spatial dimensions to obtain a prompt-shared 32-channel constant velocity-offset parameter. Verify the '
              'previous channel-times-history contraction and additionally measure the archived teacher and repeat directions. '
              'Report four-versus-four gradient agreement and a single negative L2 gradient step.',
        radius='RMS bound from spatially averaged terminal teacher and native differences on the eight fit trajectories. '
               'Take sqrt(max(0, mean((teacher-stock)*(teacher-repeat)))) after spatial averaging, over all fit prompts '
               'and channels. This is a pilot trust budget from a repeat cross-product; no iid claim. No tuning.',
        confirmation='Proceed to ordinary MJHQ fit using direct FID gradient, stock matched captures and exact folded offset '
                     'replay only if the two four-row half-gradients have positive dot. Always disclose the pilot and '
                     'finite-sample scope. This simple gate is fixed before new VJPs. The QDiff fit is exploratory.')
    store_result(OUT/'protocol.json',design)
    return digest(OUT/'protocol.json')


def run():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and torch.get_num_threads()==3,'Expected CPU-only three-thread pilot')
    pin=protocol()
    design=bind()
    anchor,real=scalar.reference_banks()
    rows=scalar.load_split(design,'fit')
    with np.load(scalar.OUT/'features.npz',allow_pickle=False) as f:
        ids,bank=f['fit_ids'].tolist(),f['fit_native_stock']
    old=read(ROOT/'results/sana/terminal_channel_fid_v1/gradient.json')
    base,cot=fid_cotangent(np.vstack((anchor,bank)),real)
    require(ids==[r['id'] for _,r,_ in rows] and abs(base-old['base'])<1e-7,'Changed existing image-FD bank')
    with np.load(source.OUT/'features.npz',allow_pickle=False) as f:
        flows=[f['flow_'+k][:8] for k in ('stock','repeat','teacher')]
        require(ids==f['ids'][:8].tolist(),'Wrong velocity source')
    budget=scale_radius(*flows)
    model=decoder_model()
    ev=source.ImageEvaluator(device='cpu',batch_size=1)
    records=[]
    for i,(index,r,data) in enumerate(rows):
        path=OUT/'gradients'/(r['filename']+'.json')
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            state=native_state(index,r,data,'native')
            _,scheduler,v,diff,info,key=state
            z=updated(state,np.zeros(32)).detach().requires_grad_()
            require(source.tensor_sha(z[0].detach())==info['latent'][key], 'Changed terminal solver result')
            rgb=decode(model,z)
            png=source.CACHE/r['filename']/(key+'.png')
            with Image.open(png) as im:
                require(digest(png)==info['png_sha256'][key] and np.array_equal(np.asarray(im),decoded_rgb_uint8(rgb)[0]),
                        'CPU decoder changed the original pixel bytes')
            ig,agree=cpu_features_and_vjp(rgb.detach(),ev,torch.from_numpy(cot[-8:][i:i+1]).float(),
                                          torch.from_numpy(bank[i:i+1]))
            with FloatConvolutionBackward():
                dz,=torch.autograd.grad(rgb,z,grad_outputs=ig)
            sigma=float(scheduler.sigmas[-2])
            gg=-sigma*dz[0].double()
            historical=channel_derivative(dz[0],diff,sigma).numpy()
            error=float(np.max(np.abs(historical-old['per_prompt'][i])))
            require(error<1e-8,'Existing independent terminal channel VJP changed')
            direct={}
            for key,target in [('teacher',flows[2][i]),('repeat',flows[1][i])]:
                delta=torch.from_numpy((target-flows[0][i]).astype(np.float64))
                direct[key]=dict(gradient_dot=float((delta*gg).sum()),cosine=float((delta*gg).sum()/(delta.norm()*gg.norm())))
            rec=dict(protocol=pin,id=r['id'],stock_png=digest(png),sigma=sigma,
                     offset_gradient=gg.sum((1,2)).numpy().tolist(),full_flow_gradient_norm=float(gg.norm()),
                     existing_channel_max_abs_error=error,decoder_direction_alignment=direct,source_features=agree)
            store_result(path,rec)
        rec=read(path)
        require(rec['protocol']==pin and rec['id']==r['id'],'Stale offset VJP')
        records.append(rec)
        print('Physical terminal VJP',len(records),r['id'],flush=True)
    gs=np.asarray([r['offset_gradient'] for r in records]);g=gs.sum(0)
    a,b=gs[:4].sum(0),gs[4:].sum(0)
    step=l2_step(g,budget['radius'])
    result=dict(protocol=pin,base=base,ids=ids,rows=[digest(OUT/'gradients'/(r['filename']+'.json')) for _,r,_ in rows],
                budget=budget,gradient=g.tolist(),proposed_offset=step.tolist(),
                predicted_fd_change=float(g@step),four_vs_four_cosine=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))),
                sign_agreement=float(np.mean(np.sign(a)==np.sign(b))),advance=bool(a@b>0),
                paired_direction_dots={k:float(sum(r['decoder_direction_alignment'][k]['gradient_dot'] for r in records))
                                       for k in ('teacher','repeat')})
    store_result(OUT/'pilot.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    run()
