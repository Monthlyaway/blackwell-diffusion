"""Ordinary single-checkpoint FLUX-dev deployment with a prompt-dependent rank-32 gain."""
import os
import platform
import sys
from pathlib import Path

import numpy as np
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.research import flux_dev
import flux_prompt_response as policy
from search_flux_gains import native_groups, source_metadata


class Gains:
    """Only FF projection-up values change. Both endpoints are rounded once to the deployed dtype."""
    def __init__(self, layers):
        self.targets = []
        self.unit = []
        self.high = []
        for family, target, baseline in layers.values():
            if target.dtype != torch.bfloat16 or not torch.equal(target, baseline):
                raise ValueError('Expected the BF16 factors of the original checkpoint')
            if family == 1:
                self.targets.append(target)
                self.unit.append(baseline)
                self.high.append((baseline.float() * 1.0625).to(target.dtype))
        self.bytes = sum(x.numel() * x.element_size() for x in self.unit + self.high)

    @torch.no_grad()
    def install(self, high):
        for dst, src in zip(self.targets, self.high if high else self.unit, strict=True):
            dst.copy_(src)


def environment(study, rows):
    exclusive()
    if torch.cuda.get_device_capability() != (12, 0) or '5090' not in torch.cuda.get_device_name():
        raise ValueError('FLUX-dev requires this SM120 RTX 5090')
    if source_metadata('dev', None) != study['source']:
        raise ValueError('Changed FLUX-dev execution source')
    if {k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')} != study['feature_policy']['blas_thread_environment']:
        raise ValueError('Changed scoring environment')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = study['generator_tf32']['matmul']
    torch.backends.cudnn.allow_tf32 = study['generator_tf32']['cudnn']
    flux_dev.encode_rows(rows)


class Deployment:
    def __init__(self, study, model, rows):
        environment(study, rows)
        self.pipe = flux_dev.load_pipeline('native')
        layers = native_groups(self.pipe.transformer)
        self.gains = Gains(layers)
        if len(layers) != 304 or len(self.gains.targets) != 152:
            raise ValueError('Wrong NVFP4 coverage or FF family')
        self.model = model
        self.arm = None
        self.observer = None

    def activate(self, arm):
        if arm in ('unit','challenger'):
            self.gains.install(arm == 'challenger')
        elif arm != 'adaptive':
            raise ValueError('Unknown gain method')
        self.arm = arm

    @torch.inference_mode()
    def image(self, arm, row):
        if self.arm != arm:
            raise ValueError('Unexpected active arm')
        embeddings = flux_dev.read_embeddings(row, self.pipe._dev_encoder_sha256)
        if arm == 'adaptive':
            pooled = embeddings['pooled_prompt_embeds'].float().numpy()
            high = bool(policy.predict(self.model, pooled)[0])
            # Always install the complete FF endpoint inside the adaptive call.
            # Its measured work is independent of the preceding benchmark arm.
            self.gains.install(high)
            if self.observer:
                self.observer(row, pooled[0], high)
        image = self.pipe(**{k:v.to('cuda') for k,v in embeddings.items()}, height=1024, width=1024,
                         guidance_scale=flux_dev.GUIDANCE, num_inference_steps=flux_dev.STEPS,
                         max_sequence_length=flux_dev.MAX_LENGTH,
                         generator=torch.Generator(device='cpu').manual_seed(row['seed'])).images[0]
        if self.pipe.num_timesteps != flux_dev.STEPS:
            raise ValueError('Different number of denoising steps')
        return image

    def runtime(self):
        cpu = next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                    if line.startswith('model name')), platform.machine())
        return dict(cpu=cpu, kernel=platform.release(), python=sys.version.split()[0], process=os.getpid(),
                    torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                    cuda_total_bytes=torch.cuda.get_device_properties(0).total_memory,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    ff_endpoint_bytes=self.gains.bytes, generator_tf32=dict(matmul=torch.backends.cuda.matmul.allow_tf32,
                    cudnn=torch.backends.cudnn.allow_tf32), cpu_threads=torch.get_num_threads(), numpy=np.__version__)
