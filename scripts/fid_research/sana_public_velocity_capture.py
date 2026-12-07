"""Observe same-input BF16 and repeated native flow predictions along released SANA trajectories."""
import argparse
import fcntl
import hashlib
from pathlib import Path

import torch
from diffusers import SanaTransformer2DModel
from safetensors.torch import load_file, save_file

from benchmark_frozen_runs import exclusive
from blackwell_quant.runtime import generate_one, model_path
import sana_public_bias_fid as fold
import sana_public_bias_repeat as repeat

stock, study = fold.stock, fold.study
read, digest, require, freeze = fold.read, fold.digest, fold.require, stock.freeze
OUT = fold.OUT.parent / 'public_velocity_v1'
CACHE = fold.ROOT / 'artifacts/calibration/sana/public_velocity_v1'
BF16 = model_path('sana') / 'transformer'


def prepare():
    response = stock.OUT / 'bias_response/result.json'
    identifiers = read(response)['prompt_ids']
    by_id = {r['id']: r for r in read(fold.ROOT / 'artifacts/data/calibration.json')}
    rows = [by_id[key] for key in identifiers]
    require(len(set(identifiers)) == len(rows) == 16 and all(r['split'] == 'calibration' for r in rows),
            'Expected 16 archived calibration prompts')
    reference = read(stock.OUT / 'weights.json')['local_reference']
    require(digest(BF16 / 'config.json') == reference['config_sha256'] and
            digest(BF16 / 'diffusion_pytorch_model.bf16.safetensors') == reference['weights_sha256'],
            'BF16 reference checkpoint differs from the released-weight audit')
    spec = read(stock.OUT / 'protocol.json')
    require(stock.release_identity() == spec['physical'][stock.PUBLIC], 'Different public checkpoint')
    plan = dict(fit=identifiers[:8], heldout=identifiers[8:], rows_sha256=study.objhash(rows),
                embeddings_sha256=fold.masked.embedding_hash(rows), source_sha256=digest(Path(__file__)),
                response_sha256=digest(response), teacher=reference, public=spec['physical'][stock.PUBLIC],
                settings=spec['settings'], tf32=spec['gen_tf32'], wheel=repeat.wheel(),
                measurement='On each ordinary stock native trajectory, replay BF16 and a second stock forward on copies of the same latent, text, mask and timestep. Record both CFG branch flow predictions before guidance, and 16 spatial positions of the released BF16 output-head input. Only the original native prediction advances the solver.',
                analysis='Fit static output-channel affine corrections on the first eight prompts; use the next eight only for mechanistic checks. If a direction transfers, compare plain and corrected physical heads using ordinary real-vs-generated FID with at least 320 distinct selection prompts. All 160 native FP4 projections stay in place.')
    freeze(OUT / 'design.json', plan)
    return rows, plan


def capture(pipe, teacher, row, run):
    staged = {}
    data = {k: [] for k in ('latent', 'timestep', 'native', 'native_repeat', 'teacher', 'head_input')}
    saved = []
    ix = torch.randperm(1024, generator=torch.Generator().manual_seed(row['seed']))[:16].sort().values
    def before(_module, args, kwargs):
        require(not staged and len(args) == 1 and kwargs.get('return_dict') is False,
                'Unexpected SANA forward arguments')
        staged['args'] = (args[0].detach().clone(),)
        staged['kwargs'] = {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in kwargs.items()}
        require(kwargs.get('attention_kwargs') in (None, {}), 'Unexpected additional attention inputs')
    def head(_module, args):
        x = args[0]
        require(x.shape == (2, 1024, 2240) and x.dtype == torch.bfloat16, 'Unexpected output-head input')
        saved.append(x[:, ix].detach().cpu())
    def after(module, args, kwargs, result):
        original = result[0].detach().clone()
        inputs = staged.pop('args')
        keys = staged.pop('kwargs')
        require(torch.equal(inputs[0], args[0]) and all(torch.equal(keys[k], v) for k, v in kwargs.items() if torch.is_tensor(v)),
                'Original native forward modified a paired input')
        reference = teacher(*inputs, **keys)[0]
        # Calling forward directly bypasses the top-level observers while retaining the head observer.
        other = module.forward(*inputs, **keys)[0]
        require(len(saved) == 2 and original.shape == reference.shape == other.shape == (2, 32, 32, 32) and
                original.dtype == reference.dtype == other.dtype == torch.bfloat16, 'Incomplete paired native or teacher outputs')
        values = (inputs[0][0], keys['timestep'], original, other, reference, saved[0])
        require(torch.equal(inputs[0][0], inputs[0][1]), 'CFG latent pairing changed')
        for key, value in zip(data, values, strict=True):
            data[key].append(value.detach().cpu())
        saved.clear()
    transformer = pipe.transformer
    hooks = [transformer.register_forward_pre_hook(before, with_kwargs=True),
             transformer.proj_out.register_forward_pre_hook(head),
             transformer.register_forward_hook(after, with_kwargs=True)]
    try:
        image = generate_one(pipe, 'sana', row, 1024, 20)
    finally:
        for hook in hooks:
            hook.remove()
    require(all(len(entries) == 20 for entries in data.values()), 'Incomplete denoising trajectory')
    arrays = {k: torch.stack(entries).contiguous() for k, entries in data.items()}
    require(all(torch.isfinite(x).all() for x in arrays.values()), 'Nonfinite capture')
    arrays['spatial_positions'] = ix
    file = CACHE / (row['filename'] + '.safetensors')
    tmp = file.with_suffix('.tmp')
    save_file(arrays, str(tmp), metadata={'run': run, 'id': row['id'], 'seed': str(row['seed'])})
    tmp.replace(file)
    return dict(run=run, id=row['id'], seed=row['seed'], file=str(file.relative_to(fold.ROOT)),
                sha256=digest(file), rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest())


def execute(stage):
    rows, plan = prepare()
    if stage == 'prepare':
        return
    run = digest(OUT / 'design.json')
    CACHE.mkdir(parents=True, exist_ok=True)
    receipts = []
    pipe = teacher = None
    for row in rows:
        path = OUT / 'captures' / (row['filename'] + '.json')
        if not path.exists():
            require(stage == 'capture', 'Missing native velocity capture')
            if pipe is None:
                exclusive()
                torch.backends.cuda.matmul.allow_tf32 = plan['tf32']['matmul']
                torch.backends.cudnn.allow_tf32 = plan['tf32']['cudnn']
                pipe = stock.load_public()
                teacher = SanaTransformer2DModel.from_pretrained(BF16, variant='bf16', torch_dtype=torch.bfloat16,
                                                                   local_files_only=True).eval().requires_grad_(False).to('cuda')
                a, b = pipe.transformer.proj_out, teacher.proj_out
                require(torch.equal(a.weight, b.weight) and torch.equal(a.bias, b.bias) and a.out_features == 32,
                        'Expected identical 32-channel BF16 output heads')
                head_path = OUT / 'stock_head.safetensors'
                if not head_path.exists():
                    tmp = head_path.with_suffix('.tmp')
                    save_file({k: v.detach().cpu() for k, v in a.state_dict().items()}, str(tmp))
                    tmp.replace(head_path)
                stored = load_file(str(head_path))
                require(all(torch.equal(stored[k], v.cpu()) for k, v in a.state_dict().items()), 'Wrong stock head')
            freeze(path, capture(pipe, teacher, row, run))
        saved = read(path)
        source = CACHE / (row['filename'] + '.safetensors')
        require(saved['run'] == run and saved['id'] == row['id'] and saved['seed'] == row['seed'] and
                saved['file'] == str(source.relative_to(fold.ROOT)) and saved['sha256'] == digest(source),
                'Invalid native velocity capture receipt')
        receipts.append(digest(path))
    freeze(OUT / 'capture.json', dict(status='measured', design_sha256=run, prompt_count=len(rows),
           steps=20, ordered_receipts=receipts, stock_head_sha256=digest(OUT / 'stock_head.safetensors')))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'capture', 'verify'))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.capture.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(cli.parse_args().stage)
