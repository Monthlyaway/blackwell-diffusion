"""Authenticate the CPU image adjoint against same-device PNG features and the official CUDA score."""
import argparse
import fcntl
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from blackwell_quant.evaluation import ImageEvaluator
from pixart_clean_vjp import decoded_rgb_uint8
from pixart_fid_cotangent import fid_cotangent
from pixart_poll_winner import store_result
from pixart_terminal_cpu_scorer import cpu_features_and_vjp
import sana_mjhq_channel_capture as cap
import sana_mjhq_channel_optimizer as opt
import sana_offset_mjhq as offset
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import digest, read, require

ROOT = cap.ROOT
OUT = cap.OUT/'adjoint_check'
BANK = OUT/'png_cpu_features.npz'
RECEIPT = OUT/'reference.json'


def references():
    rows, _ = cap.register()
    cap._verify_capture(rows)
    official, real = opt.stock_bank(rows)
    ev = ImageEvaluator(device='cpu', batch_size=1)
    with torch.jit.optimized_execution(False):
        cpu = ev.fid_features([cap.stock_png(row) for row in rows])
    delta = cpu.astype(np.float64) - official
    per_abs = np.abs(delta).max(1)
    per_rel = np.linalg.norm(delta, axis=1)/np.linalg.norm(official, axis=1)
    require(np.max(per_abs) < 1e-3 and np.max(per_rel) < 2e-4, 'Unexplained cross-backend feature difference')
    opt.save_bank(BANK, ids=np.asarray([r['id'] for r in rows]), generated=cpu)
    store_result(RECEIPT, dict(
        stock=digest(cap.OUT/'stock_fid.json'), capture=digest(cap.OUT/'capture.json'),
        implementation=digest(Path(__file__)), channel_protocol=digest(cap.OUT/'optimizer_protocol.json'),
        offset_protocol=offset.register(), archive=digest(BANK), pngs=[digest(cap.stock_png(r)) for r in rows],
        max_abs=per_abs.tolist(), relative_l2=per_rel.tolist(),
        original_relative_l2_guard_exceeded=int((per_rel > 1e-4).sum()),
        cpu_png_fid_against_official_real=gaussian_fid(cpu,real), official_fid=gaussian_fid(official,real),
        method='Both receivers use the unchanged official CUDA image bank and its exact FID cotangents. '
               'Independently extract physical PNGs on CPU and compare their CPU and CUDA features for all rows. '
               'For each derivative require the CPU forward to reproduce the same-device PNG closely. '
               'Compare the exact decoded RGB bytes and the two original zero-update FP32 latent receivers. '
               'One shared image VJP supplies the two distinct calibration parameters at zero.'))
    return rows


def backward():
    rows, _ = cap.register()
    cap._verify_capture(rows)
    evidence = read(RECEIPT)
    require(evidence['archive']==digest(BANK) and evidence['implementation']==digest(Path(__file__))
            and evidence['stock']==digest(cap.OUT/'stock_fid.json')
            and evidence['capture']==digest(cap.OUT/'capture.json')
            and evidence['channel_protocol']==digest(cap.OUT/'optimizer_protocol.json')
            and evidence['offset_protocol']==offset.register()
            and evidence['pngs']==[digest(cap.stock_png(r)) for r in rows], 'Changed adjoint reference')
    require(read(offset.OUT/'pilot.json')['advance'], 'The offset fit is ineligible')
    with np.load(BANK,allow_pickle=False) as f:
        require(f['ids'].tolist()==[r['id'] for r in rows], 'Wrong CPU PNG order')
        cpu_bank=f['generated']
    x,y=opt.stock_bank(rows)
    base,cot=fid_cotangent(x,y)
    require(abs(base-evidence['official_fid'])<1e-7 and len(cpu_bank)==len(rows), 'Wrong FID gradient origin')
    cap.midpoint.prepare_device()
    decoder=opt.decoder()
    evaluator=ImageEvaluator(device='cpu',batch_size=1)
    sigma=read(cap.OUT/'capture_protocol.json')['sigmas'][-2]
    channel_folder=cap.OUT/'gradients'
    offset_folder=offset.OUT/'mjhq_rows'
    for folder in (channel_folder,offset_folder):
        folder.mkdir(exist_ok=True)
    reference_hash=digest(RECEIPT)
    stock=evidence['stock']
    pilot=digest(offset.OUT/'pilot.json')
    hashes=[]
    for i,r in enumerate(rows):
        name=r['filename']+'.json'
        channel_path,offset_path=channel_folder/name,offset_folder/name
        common=dict(id=r['id'],seed=r['seed'],stock=stock,adjoint_reference=reference_hash)
        channel_meta=dict(**common,protocol=evidence['channel_protocol'],feature=opt.word_hash(x[i]),
                          cotangent=opt.word_hash(cot[i]), stock_png_sha256=evidence['pngs'][i])
        offset_meta=dict(**common,protocol=evidence['offset_protocol'],pilot=pilot,capture=digest(cap.receipt_path(r)),
                         input_feature=opt.word_hash(x[i]),cotangent=opt.word_hash(cot[i]))
        if not(channel_path.exists() and offset_path.exists()):
            t0=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            state=cap.load_state(r,device='cuda')
            gains=torch.zeros(32,device='cuda',requires_grad=True)
            shift=torch.zeros_like(gains,requires_grad=True)
            z=cap.replay_latent(state,gains)
            latent=offset.shifted(z,shift,sigma)
            require(torch.equal(z,state['stock_latent']) and torch.equal(latent,z),'Different stock terminal state')
            pixels=opt.decoded(decoder,latent)
            with Image.open(cap.stock_png(r)) as im:
                require(np.array_equal(decoded_rgb_uint8(pixels)[0],np.asarray(im)), 'GPU replay changed production pixels')
            ig,agree=cpu_features_and_vjp(pixels.detach().cpu(),evaluator,torch.from_numpy(cot[i:i+1]).float(),
                                           torch.from_numpy(cpu_bank[i:i+1]))
            # The legacy VJP helper uses CPU/GPU names, even for two CPU forwards here.
            same_abs=agree['cpu_gpu_feature_max_abs']
            same_rel=agree['cpu_gpu_feature_relative_l2']
            require(same_abs<1e-5 and same_rel<2e-6,'CPU derivative forward differs from CPU PNG extraction')
            checks=dict(cpu_vjp_vs_cpu_png_max_abs=same_abs,cpu_vjp_vs_cpu_png_relative_l2=same_rel,
                        cpu_png_vs_gpu_official_max_abs=evidence['max_abs'][i],
                        cpu_png_vs_gpu_official_relative_l2=evidence['relative_l2'][i])
            cg,og=torch.autograd.grad(pixels,(gains,shift),grad_outputs=ig.to(pixels))
            vectors=[g.detach().double().cpu().numpy() for g in (cg,og)]
            require(all(np.isfinite(v).all() and np.linalg.norm(v)>0 for v in vectors),'Invalid image VJP')
            if not channel_path.exists():
                store_result(channel_path,dict(**channel_meta,gradient=vectors[0].tolist(),cpu_to_gpu_inception=checks,
                      seconds=time.monotonic()-t0,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()))
            if not offset_path.exists():
                store_result(offset_path,dict(**offset_meta,gradient=vectors[1].tolist(),feature_check=checks))
            del state,z,latent,pixels,ig,cg,og
        for path,meta in ((channel_path,channel_meta),(offset_path,offset_meta)):
            rec=read(path)
            require(all(rec.get(k)==v for k,v in meta.items()) and len(rec['gradient'])==32, 'Stale gradient')
        hashes.append([digest(channel_path),digest(offset_path)])
        if (i+1)%20==0:
            print('shared image VJP',i+1,'/',len(rows),flush=True)
    store_result(OUT/'complete.json',dict(reference=reference_hash,official_fid=base,n=len(rows),gradient_sha256=hashes))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('references','backward'))
    stage=cli.parse_args().stage
    OUT.mkdir(exist_ok=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        references() if stage=='references' else backward()
