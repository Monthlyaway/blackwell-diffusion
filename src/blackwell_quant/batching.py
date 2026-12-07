"""Batched cached-text generation with one independent CPU RNG per sample."""
import torch
from .runtime import ROOT, encoder_cache_key, embedding_provenance


@torch.inference_mode()
def generate_batch(pipe, model, rows, resolution, steps):
    if not rows:
        raise ValueError('Empty generation batch')
    expected = embedding_provenance(model)['sha256']
    records = []
    for row in rows:
        saved = torch.load(ROOT/'artifacts/embeddings'/model/(encoder_cache_key(row)+'.pt'),
                           map_location='cpu', weights_only=True)
        if (saved['prompt'] != row['prompt'] or saved['model'] != model
                or saved.get('encoder_provenance_sha256') != expected):
            raise ValueError('Embedding provenance mismatch')
        records.append(saved['kwargs'])
    keys = set(records[0])
    if any(set(record) != keys for record in records):
        raise ValueError('Embedding fields differ within batch')
    kwargs = {}
    for key in sorted(keys):
        tensors = [record[key] for record in records]
        if any(value.shape[0] != 1 or value.shape[1:] != tensors[0].shape[1:] for value in tensors):
            raise ValueError(f'Incompatible cached embedding shapes: {key}')
        kwargs[key] = torch.cat(tensors, dim=0).to('cuda')
    kwargs.update(height=resolution, width=resolution, num_inference_steps=steps,
                  generator=[torch.Generator(device='cpu').manual_seed(row['seed']) for row in rows])
    if model == 'flux':
        kwargs.update(guidance_scale=0., max_sequence_length=256)
    else:
        kwargs.update(guidance_scale=4.5, use_resolution_binning=False, negative_prompt=None)
    images = pipe(**kwargs).images
    if len(images) != len(rows):
        raise RuntimeError('Pipeline returned wrong image count')
    return images
