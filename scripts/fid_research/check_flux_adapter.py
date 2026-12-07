"""CPU-only offline check of fused control coverage and the realized-FID search update."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from diffusers import FluxPipeline
from nunchaku import NunchakuFluxTransformer2DModelV2

from blackwell_quant.research import flux_dev
from search_flux_gains import BASE, Campaign, ROOT, digest, fid_terms, native_groups, optimize, save


def main():
    proof = flux_dev.provenance('native')
    pipe = FluxPipeline.from_pretrained(flux_dev.BASE, local_files_only=True, torch_dtype=torch.bfloat16,
                                        text_encoder=None, text_encoder_2=None, tokenizer=None, tokenizer_2=None)
    weight = pipe.transformer.time_text_embed.guidance_embedder.linear_1.weight
    bf16 = dict(transformer_parameters=sum(t.numel() for t in pipe.transformer.parameters()),
                guidance_embedder_shape=list(weight.shape), guidance_enabled=pipe.transformer.config.guidance_embeds,
                scheduler=type(pipe.scheduler).__name__, weight_dtype=str(weight.dtype), device=str(weight.device))
    del pipe
    layout = {}
    for name, checkpoint in (('schnell', ROOT/'artifacts/models/flux_native/svdq-fp4_r32-flux.1-schnell.safetensors'),
                             ('dev', flux_dev.NATIVE_FILE)):
        # Explicitly choose NVFP4 instead of querying GPU compute capability in this
        # CPU-only loader test. All tensor conversion, key checks, and loading use V2.
        with patch('nunchaku.models.transformers.transformer_flux_v2.get_precision', return_value='fp4'):
            model = NunchakuFluxTransformer2DModelV2.from_pretrained(str(checkpoint), torch_dtype=torch.bfloat16, device='cpu')
        groups = native_groups(model)
        counts = [sum(v[0] == i for v in groups.values()) for i in range(2)]
        if counts != [152, 152] or model.config.guidance_embeds != (name == 'dev'):
            raise ValueError('Wrong dev/schnell conditioning or packed group mapping')
        setup = SimpleNamespace(layers=groups)
        for gains in ((.9375, 1.0625), (1.0625, .9375), BASE):
            Campaign.apply(setup, gains)
            for family, live, original in groups.values():
                if not torch.equal(live, (original.float() * gains[family]).to(live.dtype)):
                    raise ValueError('Repeated gain changes must exactly recover baseline-relative factors')
        layout[name] = dict(fused_groups=len(groups), attention=counts[0], feedforward=counts[1], sha256=digest(checkpoint),
                            actual_state_dict_keys=len(model.state_dict()), actual_packed_weights_loaded_on_cpu=True,
                            precision_detect_override='fp4', gain_sweep_and_restoration_exact=True)
        del setup, groups, model
    seed = 9100
    original = np.random.default_rng(seed).normal(size=(128,16))
    axes = np.eye(16)[:2]
    real = original + np.array([.0625,-.03125]) @ axes
    rounds = []
    def measure(point):
        generated = original + (np.array(point) - 1) @ axes
        return dict(gains=list(point), **fid_terms(generated, real))
    chosen, scores = optimize(measure, 2, .0625, lambda i,payload: rounds.append(payload))
    if chosen != [1.0625,.96875] or abs(measure(chosen)['fid']) > 1e-10 or torch.cuda.is_initialized():
        raise ValueError('Direct FID algorithm or CPU isolation check failed')
    save(ROOT/'results/flux_dev/adapter_cpu_checks.json', dict(bf16=bf16, schema=layout,
         native_sha256=proof['native_checkpoint_sha256'], driver_sha256=digest(Path(__file__).with_name('search_flux_gains.py')),
         test_script_sha256=digest(Path(__file__)), cpu_only=True, actual_generated_images=0,
         synthetic_fid_search=dict(seed=seed, base=BASE, chosen=chosen, realized=len(scores), rounds=rounds)))
    print('PASS: both native layouts, actual BF16 CPU load, two synthetic realized-FID updates', flush=True)


if __name__ == '__main__':
    main()
