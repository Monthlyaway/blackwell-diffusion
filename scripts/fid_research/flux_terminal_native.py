"""Fourth-call packed rank32 gains and native suffix replay for FLUX.1-schnell."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
from pathlib import Path
from threading import RLock

from diffusers import FlowMatchEulerDiscreteScheduler
import torch
from torch import nn

from blackwell_quant.flux_fused import flux_group_specs


BASE = (1., 1.)
STEPS = [1000., 750., 500., 250.]
SIGMAS = [1., .75, .5, .25, 0.]
# Diffusers casts the scheduler time to BF16 before division; 750 becomes 752.
MODEL_TIMES = (torch.tensor(STEPS,dtype=torch.bfloat16)/1000).tolist()
TENSORS = {
    'hidden_states': (1, 4096, 64), 'timestep': (1,),
    'pooled_projections': (1, 768), 'encoder_hidden_states': (1, 256, 4096),
    'txt_ids': (256, 3), 'img_ids': (4096, 3),
}
FLAGS = {'return_dict': False, 'guidance': None, 'joint_attention_kwargs': {}}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _identity(value):
    return _sha(json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode())


def _tensor_hash(t):
    a = t.detach().to('cpu').contiguous()
    raw = a.reshape(-1).view(torch.uint8).numpy()
    h = hashlib.sha256(f'{a.dtype}:{list(a.shape)}:'.encode())
    h.update(memoryview(raw))
    return h.hexdigest()


def _point(point):
    point = tuple(float(g) for g in point)
    if len(point)!=2 or not all(math.isfinite(g) for g in point):
        raise ValueError('Expected two finite rank32 gains.')
    return point


def _row_identity(row):
    return {k:row[k] for k in ('id', 'filename', 'prompt', 'seed')}


def _cpu(t):
    return t.detach().to('cpu', copy=True).contiguous()


def _check_capture_inputs(kwargs):
    if (set(kwargs)!=TENSORS.keys() | FLAGS.keys() or any(kwargs[k]!=v for k,v in FLAGS.items())
            or any(tuple(kwargs[k].shape)!=shape or kwargs[k].dtype!=torch.bfloat16 for k,shape in TENSORS.items())):
        raise ValueError('Unexpected batch, shape, dtype, guidance or transformer conditioning for Schnell.')


def _cache_hash(capture):
    return _identity({'identity':capture['identity'],'row':capture['row'],
                      'timesteps':capture['timesteps'],'sigmas':capture['sigmas'],
                      'inputs':{k:_tensor_hash(capture['inputs'][k]) for k in TENSORS},
                      'recorded_noise':_tensor_hash(capture['recorded_noise'])})


class TerminalFlux:
    """Use a newly constructed search_flux_gains.Campaign with its verified control.

    prepare() is incremental and runs before ordinary latency measurements. The
    physical fingerprint includes the original fixed prefix and fourth-call packed
    tensors. Each portable capture holds the actual fourth-call arguments, recorded
    native prediction, scheduler arrays and their identities.
    """

    def __init__(self, campaign):
        self.campaign = campaign
        self.pipe = campaign.pipe
        self.transformer = self.pipe.transformer
        self._lock = RLock()
        d = campaign.design
        source = d['source']
        sch = self.pipe.scheduler
        if ((d['model'],d['steps'],d['resolution'],d['text_length'],d['batch_size'],d['guidance'])
                != ('schnell',4,1024,256,1,0) or campaign.control not in ('custom','official')
                or type(sch) is not FlowMatchEulerDiscreteScheduler or sch.config.stochastic_sampling
                or sch.config.use_dynamic_shifting or sch.order!=1 or self.transformer.config.guidance_embeds
                or self.transformer.config.in_channels!=64 or self.pipe.vae_scale_factor!=8):
            raise ValueError('Expected the registered four-step, deterministic FLUX.1-schnell pipeline.')
        self._tf32 = d['generator_tf32']
        self._families = [[],[]]
        if set(campaign.layers)!={name for name,_,_ in flux_group_specs()}:
            raise ValueError('Expected all 304 deployed Nunchaku V2 groups')
        for name,(family,original,baseline) in sorted(campaign.layers.items()):
            module = self.transformer.get_submodule(name)
            if (family!=int('.attn.' not in name) or original is not module.proj_up
                    or original.dtype!=torch.bfloat16 or baseline.dtype!=torch.bfloat16
                    or original.shape!=baseline.shape or original.shape[1]!=32
                    or module.rank!=32 or module.precision!='nvfp4'):
                raise ValueError(f'Wrong physical rank32 group at {name}')
            with torch.no_grad():
                original.copy_(baseline)
            self._families[family].append((name,module,original,baseline))
        if [len(f) for f in self._families]!=[152,152]:
            raise ValueError('Expected 152 attention and 152 feedforward groups')
        self._device = self._families[0][0][2].device
        self._banks, self._hashes = {}, {}
        self._prefix_weights = dict(control=campaign.control,official=source['official']['native_checkpoint_sha256'],
            custom=source['custom']['state_fingerprint'] if campaign.control=='custom' else None)
        self.prepare([BASE])
        self._capture_id = _identity(dict(protocol='flux.schnell.fourth_call.v1',code=_sha(Path(__file__).read_bytes()),
            base=self.fingerprint(BASE),encoder=source['official']['encoder_provenance'],
            components=d['base_component_hashes'],packages=d['package_versions'],tf32=self._tf32,
            runtime=d['source_sha256'],scheduler={k:v for k,v in dict(sch.config).items() if not k.startswith('_')},
            vae_decode=[self.pipe.vae.config.scaling_factor,self.pipe.vae.config.shift_factor],
            transformer=type(self.transformer).__qualname__,processor=type(self.pipe.image_processor).__qualname__,
            pipeline=type(self.pipe).__qualname__))

    def _check_precision(self):
        if self._device.type=='cuda' and (torch.backends.cuda.matmul.allow_tf32!=self._tf32['matmul']
                                          or torch.backends.cudnn.allow_tf32!=self._tf32['cudnn']):
            raise ValueError('Generator TF32 flags differ from the source campaign.')

    @torch.no_grad()
    def prepare(self, points):
        with self._lock:
            for raw in points:
                for family,gain in enumerate(_point(raw)):
                    key = (family,gain)
                    if key in self._hashes:
                        continue
                    bank, hashes = [], []
                    for name,_,original,baseline in self._families[family]:
                        physical = original
                        if gain!=1.:
                            # Matches Campaign.apply, including BF16 per-element rounding.
                            physical = nn.Parameter((baseline.float()*gain).to(original.dtype),requires_grad=False)
                            bank.append(physical)
                        hashes.append((name,_tensor_hash(physical)))
                    self._banks[key] = bank
                    self._hashes[key] = _identity(hashes)

    def _prepared(self, point):
        point = _point(point)
        if any((family,g) not in self._hashes for family,g in enumerate(point)):
            raise ValueError(f'Call prepare([point]) before using physical gains {point}')
        return point

    def _schedule_hash(self, prefix, final):
        return _identity(dict(scope='FLUX.1-schnell four native calls',source=self._prefix_weights,
            first_three=[self._hashes[(family,g)] for family,g in enumerate(prefix)],
            final=[self._hashes[(family,g)] for family,g in enumerate(final)]))

    def fingerprint(self, point):
        with self._lock:
            return self._schedule_hash(BASE,self._prepared(point))

    def static_fingerprint(self, point):
        """Physical identity for the same packed gains applied in all four calls."""
        with self._lock:
            point = self._prepared(point)
            return self._schedule_hash(point,point)

    @contextmanager
    def _switched(self, point):
        touched = []
        try:
            for family,g in enumerate(point):
                if g!=1.:
                    for (_,module,original,_),physical in zip(self._families[family],self._banks[(family,g)],strict=True):
                        touched.append((module,original))
                        module.proj_up = physical
            yield
        finally:
            for module,original in reversed(touched):
                module.proj_up = original

    @torch.inference_mode()
    def ordinary(self, row, point):
        with self._lock:
            self._check_precision()
            point = self._prepared(point)
            if point==BASE:
                return self.campaign.image(row)
            calls = 0
            with ExitStack() as stack:
                def before(_module, _args):
                    nonlocal calls
                    calls += 1
                    if calls==4:
                        stack.enter_context(self._switched(point))
                    if calls>4:
                        raise ValueError('Unexpected fifth transformer call')
                stack.callback(self.transformer.register_forward_pre_hook(before).remove)
                img = self.campaign.image(row)
                if calls!=4:
                    raise ValueError(f'Expected four native calls, got {calls}')
                return img

    @torch.inference_mode()
    def capture(self, row):
        with self._lock, ExitStack() as stack:
            self._check_precision()
            calls = 0
            cap = dict(identity=self._capture_id, row=_row_identity(row))
            sch = self.pipe.scheduler

            def before(_module, args, kwargs):
                nonlocal calls
                calls += 1
                if (args or calls>4 or sch.begin_index!=0 or sch.step_index!=(None if calls==1 else calls-1)
                        or kwargs['timestep'].shape!=(1,) or kwargs['timestep'].dtype!=torch.bfloat16
                        or float(kwargs['timestep'][0]) != MODEL_TIMES[calls-1]):
                    raise ValueError('Unexpected denoising call, index or timestep.')
                if calls==4:
                    _check_capture_inputs(kwargs)
                    cap['inputs'] = {k:_cpu(kwargs[k]) for k in TENSORS}
                    cap['timesteps'] = sch.timesteps.tolist()
                    cap['sigmas'] = sch.sigmas.tolist()
                    if (cap['timesteps'],cap['sigmas'])!=(STEPS,SIGMAS):
                        raise ValueError('Captured scheduler differs from the four-step flow schedule')

            def after(_module, _args, result):
                if calls==4:
                    if (not isinstance(result,tuple) or len(result)!=1 or result[0].shape!=TENSORS['hidden_states']
                            or result[0].dtype!=torch.bfloat16):
                        raise ValueError('Expected one BF16 packed noise prediction.')
                    cap['recorded_noise'] = _cpu(result[0])

            stack.callback(self.transformer.register_forward_pre_hook(before,with_kwargs=True).remove)
            stack.callback(self.transformer.register_forward_hook(after).remove)
            img = self.campaign.image(row)
            if calls!=4 or sch.step_index!=4 or 'recorded_noise' not in cap:
                raise ValueError('Incomplete four-call baseline trajectory')
            cap['sha256'] = _cache_hash(cap)
            return cap,img

    @torch.inference_mode()
    def replay(self, row, capture, point, recorded=False):
        with self._lock:
            self._check_precision()
            point = self._prepared(point)
            if recorded and point!=BASE:
                raise ValueError('The recorded prediction belongs to the unit-gain baseline.')
            if (capture['identity']!=self._capture_id or capture['row']!=_row_identity(row)
                    or capture['timesteps']!=STEPS or capture['sigmas']!=SIGMAS
                    or set(capture['inputs'])!=TENSORS.keys() or capture['sha256']!=_cache_hash(capture)):
                raise ValueError('Capture row, model, scheduler or tensor content mismatch.')
            _check_capture_inputs(dict(capture['inputs'],**FLAGS))
            latent = capture['inputs']['hidden_states'].to(self._device)
            if recorded:
                noise = capture['recorded_noise'].to(self._device)
            else:
                kwargs = {k:v.to(self._device) for k,v in capture['inputs'].items() if k!='hidden_states'}
                with self._switched(point), self.transformer.cache_context('cond'):
                    noise = self.transformer(hidden_states=latent, **kwargs, return_dict=False,
                                             guidance=None,joint_attention_kwargs={})[0]
            # A fresh scheduler keeps the pipeline's own step state intact. Match its
            # original sigma construction and explicitly start at the fourth index.
            sch = FlowMatchEulerDiscreteScheduler.from_config(self.pipe.scheduler.config)
            sch.set_timesteps(sigmas=SIGMAS[:-1],device=self._device)
            if sch.timesteps.tolist()!=capture['timesteps'] or sch.sigmas.tolist()!=capture['sigmas']:
                raise ValueError('Recreated scheduler differs from captured trajectory')
            sch.set_begin_index(3)
            latent = sch.step(noise,sch.timesteps[3],latent,return_dict=False)[0]
            latent = self.pipe._unpack_latents(latent,1024,1024,self.pipe.vae_scale_factor)
            latent = (latent/self.pipe.vae.config.scaling_factor)+self.pipe.vae.config.shift_factor
            image = self.pipe.vae.decode(latent,return_dict=False)[0]
            return self.pipe.image_processor.postprocess(image,output_type='pil')[0]
