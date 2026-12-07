"""Reconstruct the stock terminal SANA input and decode a blended guided velocity on the CPU."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import sana_terminal_image_response as source
from sana_terminal_blend_register import CACHE, CAPTURE, OUT, ROOT, SOURCE, read, require, sha
from single_image_io import atomic_save_png


def captured(row, index, binding):
    marker = CAPTURE/'captures'/(row['filename']+'.json')
    info = read(marker)
    require(sha(marker) == binding['ordered_receipts'][index] and (info['id'],info['seed'],info['run']) ==
            (row['id'],row['seed'],binding['run']) and sha(ROOT/info['file']) == info['sha256'], 'Different native capture')
    return source.fit.load_row(row,binding)


def prefix(data, seed, history):
    sched = source.DPMSolverMultistepScheduler.from_pretrained(source.SCHEDULER,local_files_only=True)
    sched.set_timesteps(20,device='cpu')
    require(torch.equal(data['timestep'][:,0].long(),sched.timesteps) and torch.equal(data['timestep'][:,0],data['timestep'][:,1]),
            'Conditioning timesteps do not match the registered DPM solver')
    x = torch.randn((1,*data['latent'].shape[1:]),dtype=torch.float32,generator=torch.Generator().manual_seed(seed))
    for i,t in enumerate(sched.timesteps):
        observed = data['latent'][i]
        word = x[0].bfloat16()
        frac, rel = float((word!=observed).float().mean()), float((word.float()-observed.float()).norm()/observed.float().norm())
        require(frac <= .01 and rel <= .0003 and abs(frac-history['steps'][i]['unequal_fraction']) < 1e-12
                and abs(rel-history['steps'][i]['relative_l2']) < 1e-9, 'Different captured native state at call '+str(i+1))
        if i < 19:
            v = source.guided(data['native'][i],4.5)
            x = sched.step(v.unsqueeze(0),t,x,return_dict=False)[0]
    require(sched.step_index == 19 and float(sched.sigmas[-2]) == history['terminal_sigma'] and float(sched.sigmas[-1]) == 0.,
            'Different final noise scale')
    return x,sched


def suffix(data, run, a, x, scheduler):
    current,prior = [source.guided(data[run][step],4.5) for step in (-1,-2)]
    flow = current + a*(prior-current)
    z = deepcopy(scheduler).step(flow.unsqueeze(0),scheduler.timesteps[-1],x,return_dict=False)[0][0]
    torch.testing.assert_close(z,x[0]-float(scheduler.sigmas[-2])*flow,rtol=1e-6,atol=2e-6)
    return flow,z


class Renderer:
    def __init__(self):
        self.decoder = None
        self.processor = source.PixArtImageProcessor(vae_scale_factor=32)
        self.scorer = source.ImageEvaluator(device='cpu',batch_size=1)
        self.run = sha(OUT/'design.json')
        self.software = sha(OUT/'implementation.json')
        self.old = read(SOURCE/'render.json')

    def decode(self,z):
        if self.decoder is None:
            self.decoder = source.AutoencoderDC.from_pretrained(source.VAE,variant='bf16',torch_dtype=torch.bfloat16,local_files_only=True)
            self.decoder.eval().requires_grad_(False).to(memory_format=torch.channels_last)
        latent = (z.unsqueeze(0).bfloat16()/self.decoder.config.scaling_factor).to(memory_format=torch.channels_last)
        rgb = self.decoder.decode(latent,return_dict=False)[0]
        require(rgb.shape == (1,3,1024,1024) and rgb.dtype == torch.bfloat16 and rgb.isfinite().all(), 'Invalid BF16 decoded image')
        image = self.processor.postprocess(rgb,output_type='pil')[0]
        require(image.mode == 'RGB' and image.size == (1024,1024), 'Wrong production RGB output')
        return image

    def row(self,row,index,data,run,values):
        receipt = SOURCE/'rows'/(row['filename']+'.json')
        require(sha(receipt) == self.old['row_sha256'][index], 'Different prior row receipt')
        old = read(receipt)
        require((old['id'],old['seed'],old['run']) == (row['id'],row['seed'],sha(SOURCE/'design.json')), 'Different replay panel')
        x,scheduler = prefix(data,row['seed'],old['prefix'])
        control = 'stock' if run == 'native' else 'repeat'
        result = {}
        for a in dict.fromkeys(values):
            flow,z = suffix(data,run,a,x,scheduler)
            key = sha256(float(a).hex().encode()).hexdigest()[:16]
            folder = CACHE / row['filename'] / run
            folder.mkdir(parents=True,exist_ok=True)
            marker = folder/(key+'.json')
            provenance = dict(design=self.run,implementation=self.software,id=row['id'],seed=row['seed'],generation=run,
                              coefficient=a,flow=source.tensor_sha(flow),latent=source.tensor_sha(z),source_row_sha256=sha(receipt))
            if a == 0.:
                path = source.CACHE/row['filename']/(control+'.png')
                require(provenance['flow'] == old['flow'][control] and provenance['latent'] == old['latent'][control]
                        and sha(path) == old['png_sha256'][control], 'Stock spectral, state or bitmap identity mismatch')
            else:
                path = folder/(key+'.png')
                if not marker.exists():
                    atomic_save_png(self.decode(z),path)
            with Image.open(path) as im:
                require(im.mode == 'RGB' and im.size == (1024,1024), 'Malformed source PNG')
            feat = self.scorer.fid_features([path])[0]
            require(feat.shape == (2048,) and feat.dtype == np.float32 and np.isfinite(feat).all(), 'Malformed extracted feature')
            if a == 0.:
                with np.load(SOURCE/'features.npz',allow_pickle=False) as old_bank:
                    require(old_bank['ids'][index] == row['id'] and np.array_equal(feat,old_bank[control][index]),
                            'Re-extracted control features differ')
            provenance.update(image=str(path.relative_to(ROOT)),png_sha256=sha(path),feature_sha256=sha256(feat.tobytes()).hexdigest())
            source.freeze(marker,provenance)
            result[a] = (feat, provenance)
        return result
