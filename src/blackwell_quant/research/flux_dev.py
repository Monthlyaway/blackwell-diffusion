"""Standalone FLUX.1-dev generation with pinned BF16 or official Nunchaku NVFP4.

Encoder cache is specific to FLUX.1-dev's 512-token text protocol. The public
load_pipeline and generate_one functions also serve native FID search drivers.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import tempfile

import torch

from blackwell_quant.runtime import ROOT, encoder_cache_key

BASE = ROOT / 'artifacts/models/flux_dev'
BASE_RECEIPT = ROOT / 'results/flux_dev/checkpoints_bf16.json'
OFFICIAL_REVISION = '45d95c497444bbaebe766e1528792fc9158c0c3a'
NATIVE_DIR = ROOT / 'artifacts/models/flux_dev_native'
NATIVE_FILE = NATIVE_DIR / 'svdq-fp4_r32-flux.1-dev.safetensors'
NATIVE_SHA256 = '47188bd6b236c72203ac43219d5ee285baf699d06877fc4ecec217631a57cb2f'
CACHE = ROOT / 'artifacts/embeddings/flux_dev'
MAX_LENGTH = 512
GUIDANCE = 3.5
STEPS = 50


def provenance(kind):
    if kind not in {'bf16', 'native', 'encoder'}:
        raise ValueError(f'Unsupported dev execution kind {kind}')
    base = json.loads(BASE_RECEIPT.read_text())
    if (not base['verified'] or base['revision'] != OFFICIAL_REVISION
            or base['repo'] != 'black-forest-labs/FLUX.1-dev'):
        raise ValueError('Unverified or incorrect dev base revision')
    for key, record in base['files'].items():
        stat = (BASE / key).stat()
        if stat.st_size != record['bytes'] or stat.st_mtime_ns != record['mtime_ns']:
            raise ValueError(f'Re-run dev base verification after file change: {key}')
    component_hashes = {k: v['sha256'] for k, v in base['files'].items()
                        if k.startswith(('text_encoder', 'tokenizer'))}
    encoder = dict(model='flux_dev', dtype='bfloat16', max_sequence_length=MAX_LENGTH,
                   component_sha256=component_hashes, transformers=importlib.metadata.version('transformers'),
                   diffusers=importlib.metadata.version('diffusers'), torch=str(torch.__version__))
    encoder['sha256'] = hashlib.sha256(json.dumps(encoder, sort_keys=True).encode()).hexdigest()
    result = dict(base_revision=OFFICIAL_REVISION, base_receipt_sha256=hashlib.sha256(BASE_RECEIPT.read_bytes()).hexdigest(),
                  encoder_provenance=encoder, native_checkpoint_sha256=None)
    if kind == 'native':
        receipt = json.loads((NATIVE_DIR / 'verified.json').read_text())
        stat = NATIVE_FILE.stat()
        if (not receipt['verified'] or receipt['sha256'] != NATIVE_SHA256 or stat.st_size != receipt['bytes']
                or stat.st_mtime_ns != receipt['mtime_ns'] or receipt['file'] != NATIVE_FILE.name):
            raise ValueError('Re-verify pinned native dev weights before use')
        result.update(native_checkpoint_sha256=NATIVE_SHA256, native_checkpoint_revision=receipt['revision'],
                      nunchaku=importlib.metadata.version('nunchaku'))
    return result


def embedding_path(row):
    return CACHE / (encoder_cache_key(row) + '.pt')


def read_embeddings(row, encoder_sha256):
    cached = torch.load(embedding_path(row), map_location='cpu', weights_only=True)
    if (cached['prompt'] != row['prompt'] or cached['encoder_sha256'] != encoder_sha256
            or cached['model'] != 'flux_dev'):
        raise ValueError('Cached dev embedding provenance mismatch')
    embeds = cached['kwargs']
    if (embeds['prompt_embeds'].shape != (1, MAX_LENGTH, 4096)
            or embeds['pooled_prompt_embeds'].shape != (1, 768)
            or any(t.dtype != torch.bfloat16 for t in embeds.values())):
        raise ValueError('Unexpected dev embedding shape or dtype')
    return embeds


@torch.inference_mode()
def encode_rows(rows):
    from diffusers import FluxPipeline
    encoder_sha = provenance('encoder')['encoder_provenance']['sha256']
    missing = []
    for row in rows:
        if embedding_path(row).is_file():
            read_embeddings(row, encoder_sha)
        else:
            missing.append(row)
    if not missing:
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    pipe = FluxPipeline.from_pretrained(BASE, transformer=None, vae=None, torch_dtype=torch.bfloat16,
                                        local_files_only=True).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    for row in missing:
        prompt, pooled, _ = pipe.encode_prompt(prompt=row['prompt'], prompt_2=None, device='cuda',
                                               num_images_per_prompt=1, max_sequence_length=MAX_LENGTH)
        cached = dict(model='flux_dev', prompt=row['prompt'], encoder_sha256=encoder_sha,
                      kwargs={'prompt_embeds': prompt.cpu(), 'pooled_prompt_embeds': pooled.cpu()})
        path = embedding_path(row)
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as temp:
            tmp = Path(temp.name)
        try:
            torch.save(cached, tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        read_embeddings(row, encoder_sha)
        print('ENCODED', row['filename'], flush=True)


def load_pipeline(kind):
    from diffusers import FluxPipeline
    proof = provenance(kind)
    if kind not in {'bf16', 'native'}:
        raise ValueError('Expected bf16 or native')
    extra = dict(text_encoder=None, text_encoder_2=None, tokenizer=None, tokenizer_2=None)
    if kind == 'native':
        from nunchaku import NunchakuFluxTransformer2DModelV2
        from nunchaku.models.linear import SVDQW4A4Linear
        from nunchaku.utils import get_precision
        if get_precision() != 'fp4' or torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError('This native protocol requires a Blackwell SM120 NVFP4 GPU')
        model = NunchakuFluxTransformer2DModelV2.from_pretrained(str(NATIVE_FILE), device='cuda', torch_dtype=torch.bfloat16).eval()
        layers = [layer for layer in model.modules() if isinstance(layer, SVDQW4A4Linear)]
        if len(layers) != 304 or any(layer.precision != 'nvfp4' or layer.rank != 32 for layer in layers):
            raise ValueError('Unexpected runtime packed NVFP4 precision/rank')
        extra['transformer'] = model
    pipe = FluxPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16, local_files_only=True, **extra).to('cuda')
    if not pipe.transformer.config.guidance_embeds:
        raise ValueError('Expected guidance-distilled FLUX.1-dev')
    pipe.set_progress_bar_config(disable=True)
    pipe._dev_encoder_sha256 = proof['encoder_provenance']['sha256']
    return pipe


@torch.inference_mode()
def generate_one(pipe, row, *, steps=STEPS, resolution=1024):
    if steps < 1 or resolution < 16 or resolution % 16:
        raise ValueError('Expected positive steps and resolution divisible by 16')
    embeddings = read_embeddings(row, pipe._dev_encoder_sha256)
    return pipe(**{k: v.to('cuda') for k, v in embeddings.items()},
                height=resolution, width=resolution, guidance_scale=GUIDANCE, num_inference_steps=steps,
                max_sequence_length=MAX_LENGTH, generator=torch.Generator(device='cpu').manual_seed(row['seed'])).images[0]
