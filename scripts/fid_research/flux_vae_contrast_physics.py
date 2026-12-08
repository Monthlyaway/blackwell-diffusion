"""Physical BF16 output-convolution endpoints and a temporary stock VAE input capture."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from verify_flux_prompt_gain import require

WEIGHT = 'decoder.conv_out.weight'
BIAS = 'decoder.conv_out.bias'


def tensors_sha(state):
    return {k:sha256(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            for k,v in sorted(state.items())}


def geometry(pixels):
    rows = pixels['measurements']
    require(len(rows) == 128 and len(set(r['id'] for r in rows)) == 128, 'Need 128 paired observations')
    def means(key):
        a = np.array([row['images'][key]['values'] for row in rows], dtype=np.float64)
        require(a.shape == (128,18) and np.isfinite(a).all(), 'Missing physical per-image channel statistics')
        return a.mean(0)
    native = (means('unit1') + means('unit2')) / 2
    m,q,t,r = native[:3], native[-3:], means('bf16')[-3:], means('real')[-3:]
    d = q-t
    require(np.all((m>0)&(m<1)) and np.all(q>0) and np.all(d>0), 'Unsupported contrast direction')
    alpha = {'stock':0., 'teacher':1., 'real':float((q-r)@d/(d@d))}
    scales = {k:(1-a*d/q).tolist() for k,a in alpha.items()}
    require(all(np.isfinite(s).all() and np.all(np.array(s)>0) for s in scales.values()),
            'Nonpositive decoder scaling at registered endpoint')
    return dict(m=m.tolist(), q=q.tolist(), t=t.tolist(), r=r.tolist(), d=d.tolist(),
                center=(2*m-1).tolist(), alpha=alpha, scales=scales)


def validate_state(values):
    require(set(values)=={WEIGHT,BIAS} and values[WEIGHT].shape==(3,128,3,3) and values[BIAS].shape==(3,)
            and all(p.dtype == torch.bfloat16 and torch.isfinite(p).all() for p in values.values()),
            'Incorrect BF16 output convolution geometry')


def endpoints(path, geom):
    with safe_open(str(path),framework='pt',device='cpu') as f:
        original = {k:f.get_tensor(k) for k in (WEIGHT,BIAS)}
    validate_state(original)
    result = {}
    center = torch.tensor(geom['center'],dtype=torch.float64)
    for key, scale in geom['scales'].items():
        s = torch.tensor(scale,dtype=torch.float64)
        state = {WEIGHT:(original[WEIGHT].double()*s[:,None,None,None]).bfloat16(),
                 BIAS:(original[BIAS].double()*s+(1-s)*center).bfloat16()}
        validate_state(state)
        result[key] = state
    require(all(torch.equal(result['stock'][k],original[k]) for k in original), 'Stock endpoint changed')
    return result


def persist(path, state):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.partial')
        try:
            save_file(state,str(tmp))
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    require(tensors_sha(load_file(str(path))) == tensors_sha(state), 'Stored physical endpoint differs')


def conv_state(conv):
    require(isinstance(conv,torch.nn.Conv2d) and conv.groups==1 and conv.kernel_size==(3,3)
            and conv.padding==(1,1) and conv.stride==(1,1) and conv.dilation==(1,1) and conv.bias is not None,
            'Unexpected decoder output layout')
    state={WEIGHT:conv.weight.detach(), BIAS:conv.bias.detach()}
    validate_state(state)
    return state


class DecoderWeights:
    def __init__(self, vae, files, physics):
        self.conv=vae.decoder.conv_out
        live=conv_state(self.conv)
        require(tensors_sha(live)==physics['stock']['tensors'], 'Resident stock BF16 decoder differs from source')
        self.states = {}
        for key,path in files.items():
            cpu=load_file(str(path))
            validate_state(cpu)
            require(tensors_sha(cpu)==physics[key]['tensors'], 'Changed persisted decoder coefficients')
            self.states[key]={k:v.to(live[k].device) for k,v in cpu.items()}
        self.current='stock'

    @torch.no_grad()
    def activate(self,key):
        targets={WEIGHT:self.conv.weight, BIAS:self.conv.bias}
        if self.current==key:
            return
        previous=self.states[self.current]
        desired=self.states[key]
        try:
            for name,target in targets.items():
                target.copy_(desired[name])
            require(all(torch.equal(v,desired[k]) for k,v in targets.items()), 'Physical weight readback failed')
        except BaseException:
            for name,target in targets.items():
                target.copy_(previous[name])
            raise
        self.current=key


@contextmanager
def capture_vae_input(vae):
    require(vae.post_quant_conv is None and not vae.use_tiling and not vae.use_slicing,
            'VAE replay requires the ordinary full-frame decoder entry')
    captured=[]
    def observe(module,inputs):
        require(len(inputs)==1 and not captured,'Unexpected decoder entry count')
        x=inputs[0].detach()
        require(x.shape==(1,16,128,128) and x.dtype==torch.bfloat16 and torch.isfinite(x).all(),
                'Unexpected final VAE input')
        captured.append((x.cpu().contiguous(),list(x.stride())))
    hook=vae.decoder.register_forward_pre_hook(observe)
    try:
        yield captured
    finally:
        hook.remove()


@torch.inference_mode()
def replay(pipe, latent, stride):
    require(latent.device.type=='cpu' and latent.shape==(1,16,128,128) and latent.dtype==torch.bfloat16
            and len(stride)==4 and all(isinstance(s,int) and s>=0 for s in stride), 'Invalid VAE endpoint')
    device=next(pipe.vae.parameters()).device
    x=torch.empty_strided(latent.shape, stride, dtype=latent.dtype, device=device)
    x.copy_(latent)
    result=pipe.image_processor.postprocess(pipe.vae.decode(x,return_dict=False)[0],output_type='pil')[0]
    require(isinstance(result,Image.Image) and result.mode=='RGB' and result.size==(1024,1024), 'Invalid decoded PNG')
    return result
