"""Replay SANA text cross-attention on fixed pretrained denoising queries and masked captions."""
import argparse
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from diffusers.models.normalization import RMSNorm
from diffusers.models.transformers import sana_transformer
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from audit_next_round_data import lexical
import sana_masked_kv_proposal as fit
from pixart_terminal_gradient import record

ROOT, read, digest = fit.ROOT, fit.read, fit.digest
OUT = ROOT / 'results/sana/masked_attention_replay_v1'
CAPTURE = ROOT / 'artifacts/calibration/sana/heldout_activations'
CONFIG = fit.decoder.MODEL.parent / 'config.json'
BLOCKS, PROMPTS, STEPS, SAMPLES, HEADS, DIM = 20, 8, 20, 13, 20, 112
BRANCHES = ('negative', 'positive')
AXES = ('block', 'prompt', 'step', 'branch')


def branch_rows(per_image=1024, n=SAMPLES):
    """Rebuild the capture hook's flattened [negative, positive] image-row indices."""
    indices = torch.linspace(0, 2 * per_image - 1, n, dtype=torch.float32).long()
    if len(indices.unique()) != n:
        raise ValueError('Capture samples must index distinct image rows')
    return indices, [torch.where(indices // per_image == i)[0] for i in range(2)]


def sdpa(q, k, v, heads):
    """Independent attention for each step using that branch's actual valid caption tokens."""
    if q.ndim != 3 or k.ndim != 2 or k.shape != v.shape or k.shape[-1] != q.shape[-1] or q.shape[-1] % heads or not len(k):
        raise ValueError('Incompatible prompt/step rows or head dimensions')
    steps, samples, dim = q.shape
    # Caption K/V stay constant for the 20 steps; SDPA does not mix query rows.
    queries = q.float().reshape(steps * samples, heads, dim // heads).transpose(0, 1).contiguous()
    keys = k.float().view(-1, heads, dim // heads).transpose(0, 1).contiguous()
    values = v.float().view(-1, heads, dim // heads).transpose(0, 1).contiguous()
    attended = F.scaled_dot_product_attention(queries[None], keys[None], values[None], dropout_p=0.)
    return attended[0].transpose(0, 1).reshape(steps, samples, dim)


def mse_steps(a, b):
    return (a.double() - b.double()).square().mean((1, 2))


def source_design():
    manifest = read(CAPTURE / 'manifest.json')
    meta = manifest['metadata']
    rows = meta['prompts']
    fit.require((meta['model'], meta['sample_count'], meta['denoising_steps'], meta['execution_kind'],
                 meta['resolution'], meta['tokens'], meta['offset']) == ('sana', 8, 20, 'bf16', 1024, 2048, 8),
                'Expected the eight archived held-out QDiff BF16 trajectories')
    fit.require(meta['state_dir'] is None and digest(ROOT / meta['manifest']) == meta['manifest_sha256']
                and read(ROOT / meta['manifest'])[8:16] == rows
                and all(r['id'].startswith('qdiff:') for r in rows), 'Changed archived QDiff rows')
    receipt = read(fit.OUT / 'calibration_receipt.json')
    development = sum((read(fit.OUT / f) for f in fit.MANIFEST.values()), [])
    fit.require(not ({lexical(r['prompt']) for r in rows} & {lexical(r['prompt']) for r in development})
                and not ({r['id'] for r in rows} & {r['id'] for r in development}),
                'Replay overlaps the candidate training or diagnostic texts')
    coverage = read(fit.decoder.MASK / 'coverage.json')
    old = coverage['results']['heldout_activations']['rows']
    fit.require([r['id'] for r in old] == [r['id'] for r in rows]
                and meta['encoder_provenance']['sha256'] == coverage['encoder_sha256'] == receipt['encoder_sha256']
                and digest(fit.decoder.MODEL) == coverage['model_sha256'] == receipt['teacher_sha256'],
                'Capture, caption cache or teacher identity differs')
    cfg = read(CONFIG)
    fit.require((cfg['num_layers'], cfg['num_cross_attention_heads'], cfg['cross_attention_head_dim'],
                 cfg['cross_attention_dim'], cfg.get('qk_norm')) == (20, 20, 112, 2240, None), 'Unexpected SANA head layout')
    indices, branches = branch_rows()
    paths = [CAPTURE / f'transformer_blocks.{i}.attn2.to_{suffix}.pt' for i in range(BLOCKS) for suffix in ('q', 'out.0')]
    files = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    embeddings = {r['id']: digest(fit.cache_path(r)) for r in rows}
    fit.require(all(embeddings[r['id']] == r['embedding_sha256'] for r in old), 'Changed archived text embedding')
    src = [Path(__file__).resolve(), Path(fit.__file__), Path(fit.decoder.__file__), Path(sana_transformer.__file__),
           ROOT / 'src/blackwell_quant/runtime.py', ROOT / 'src/blackwell_quant/quantizer.py']
    design = dict(capture_manifest=digest(CAPTURE / 'manifest.json'), capture_files=files,
                  archived_rows=rows, embeddings=embeddings, coverage_sha256=digest(fit.decoder.MASK / 'coverage.json'),
                  teacher_sha256=receipt['teacher_sha256'], model_config_sha256=digest(CONFIG),
                  proposal_sha256=digest(fit.OUT / 'proposals.safetensors'),
                  fit_receipt_sha256=digest(fit.OUT / 'calibration_receipt.json'),
                  source_config_sha256=digest(fit.decoder.CFG), code={str(p.relative_to(ROOT)): digest(p) for p in src},
                  torch=str(torch.__version__), sample_indices=indices.tolist(), branches=list(BRANCHES),
                  indices_within_slab=[b.tolist() for b in branches], array_axes=list(AXES),
                  projection='BF16 CPU teacher q and caption projections. Decoded NVFP4 plus BF16 residual boundaries for each K/V factor.',
                  endpoint='Per-head FP32 SDPA over actual valid tokens, then BF16 rounding before the output projection. '
                           'Compare against both the same CPU teacher and the matched archived GPU BF16 to_out.0 input.',
                  counterfactual='All 8 prompts, 20 blocks and 20 steps. Teacher Q fixed throughout. '
                                 'K-only holds V at teacher, V-only holds K at teacher. Centered transfer changes only K.',
                  scope='Uniformly sampled historical pretrained spatial query rows. No student trajectory, output projection, image or FID.',
                  aggregation='MSE per block/prompt/step/branch averaged over sampled queries and channels; equal block, prompt, step weights.',
                  diagnostics='Report per branch means plus ranges aggregated by block, prompt and step, and paired counts. '
                              'Track teacher replay versus archived GPU attention and exact single-token K invariant.')
    record(OUT / 'design.json', design, immutable=True)
    return rows, meta, old


def captures(block, meta, teacher):
    stem = f'transformer_blocks.{block}.attn2.to_'
    pair = []
    for suffix in ('q', 'out.0'):
        z = fit.decoder.load(CAPTURE / (stem + suffix + '.pt'))
        info = z['token_info']
        fit.require(z['metadata'] == meta and info['shapes'] == [(2, 1024, 2240)] and info['steps'] == STEPS
                    and info['calls'] == PROMPTS * STEPS and info['sampling'] == 'uniform rows per full denoising call'
                    and z['x'].dtype == torch.bfloat16 and z['x'].shape == (PROMPTS * STEPS * SAMPLES, 2240),
                    'Captured query/output rows or denoising order differs')
        if suffix == 'q':
            for tag in ('weight', 'bias'):
                fit.require(torch.equal(z[tag], teacher.get_tensor(stem + suffix + '.' + tag)), 'Different archived query teacher')
            y = F.linear(z['x'], z['weight'], z['bias'])
        else:
            y = z['x']
        pair.append(y.reshape(PROMPTS, STEPS, SAMPLES, 2240))
    return pair


def captions(teacher, rows, meta, old):
    projection = [teacher.get_tensor('caption_projection.' + k).bfloat16()
                  for k in ('linear_1.weight', 'linear_1.bias', 'linear_2.weight', 'linear_2.bias')]
    norm = RMSNorm(2240, eps=1e-5, elementwise_affine=True).bfloat16()
    norm.weight.copy_(teacher.get_tensor('caption_norm.weight'))
    parts, offsets = [], []
    n = 0
    for row, witness in zip(rows, old, strict=True):
        text, counts = fit.active_caption_tokens(fit.decoder.load(fit.cache_path(row)), row, meta['encoder_provenance']['sha256'])
        fit.require(witness['valid_tokens'] == counts and counts[0] == 1, 'Captured CFG mask differs')
        projected = norm(F.linear(F.gelu(F.linear(text, *projection[:2]), approximate='tanh'), *projection[2:]))
        parts.append(projected)
        offsets.append([slice(n, n + counts[0]), slice(n + counts[0], n + sum(counts))])
        n += sum(counts)
    return torch.cat(parts), offsets


def projections(name, x, teacher, state_dir, pairs, centered=None):
    state = fit.decoder.load(state_dir / (name + '.pt'))
    fit.require(state['layer'] == name and torch.equal(state['up'].bfloat16(), pairs[name][0]), 'Wrong native logical baseline')
    w, bias = [teacher.get_tensor(name + '.' + tag) for tag in ('weight', 'bias')]
    residual, lowrank, target, _ = fit.decoder.project(x, state, w, bias)
    down = (state['down'].bfloat16().double() / state['smooth'].bfloat16().double()).bfloat16()
    hidden = fit.decoder.rounded(x.float() @ down.float().T)
    fit.require(torch.equal(hidden @ pairs[name][0].float().T, lowrank), 'Wrong decoded frozen hidden')
    values = dict(teacher=target, base=fit.decoder.predict(residual, lowrank, bias, 1.))
    values['joint'] = fit.decoder.predict(residual, hidden @ pairs[name][1].float().T, bias, 1.)
    if centered is not None:
        fit.require(torch.equal(pairs[name][0], centered[name][0]), 'Different centered baseline')
        values['centered'] = fit.decoder.predict(residual, hidden @ centered[name][1].float().T, bias, 1.)
    return values


def stats(x):
    return dict(min=float(x.min()), median=float(np.median(x)), max=float(x.max()))


def summarize(metrics, arms):
    result = {}
    for axis, baseline, proposal in arms:
        item = {}
        for index, branch in enumerate(BRANCHES):
            a, b = [metrics[k].numpy()[..., index] for k in (baseline, proposal)]
            agg = dict(original=float(a.mean()), proposed=float(b.mean()), delta=float((b - a).mean()),
                       relative=float(b.mean() / a.mean() - 1) if a.mean() else None)
            for name, reduce in (('block', (1, 2)), ('prompt', (0, 2)), ('step', (0, 1)), ('cell', ())):
                old, new = a.mean(axis=reduce), b.mean(axis=reduce)
                nonzero = old > 0
                agg[name] = dict(total=int(old.size), lower=int((new < old).sum()), equal=int((new == old).sum()),
                                 relative=stats(new[nonzero] / old[nonzero] - 1) if nonzero.any() else None)
            item[branch] = agg
        result[axis] = item
    return result


@torch.inference_mode()
def run(stage):
    rows, meta, old = source_design()
    if stage == 'register':
        return
    centered = None
    binding = dict(design_sha256=digest(OUT / 'design.json'))
    if stage == 'centered':
        import sana_centered_key_fit as candidate
        centered = candidate.load_proposals()
        binding.update(centered_fit_sha256=digest(candidate.RECEIPT), centered_weights_sha256=digest(candidate.ARCHIVE))
    registry = OUT / (stage + '_design.json')
    record(registry, binding, immutable=True)
    bank = fit.load_proposals()
    state_dir = ROOT / read(fit.decoder.CFG)['state_dir']
    receipt = read(fit.OUT / 'calibration_receipt.json')
    fit.require(all(digest(state_dir / (name + '.pt')) == receipt['layers'][name]['state_sha256'] for name in fit.NAMES), 'Changed source projections')
    pairs = [('k_joint', 'k_base', 'k_joint'), ('v_joint', 'v_base', 'v_joint')]
    if centered is not None:
        pairs.append(('k_centered', 'k_base', 'k_centered'))
    labels = list(dict.fromkeys(k for _, base, new in pairs for k in (base, new)))
    metrics = {k: torch.zeros((BLOCKS, PROMPTS, STEPS, 2), dtype=torch.float64) for k in labels + ['replay_gpu_mse', 'gpu_power']}
    _, branches = branch_rows()
    negative_key_max = 0.
    with safe_open(fit.decoder.MODEL, framework='pt', device='cpu') as teacher:
        x, offsets = captions(teacher, rows, meta, old)
        for block in range(BLOCKS):
            prefix = f'transformer_blocks.{block}.attn2.to_'
            q, archive = captures(block, meta, teacher)
            key = projections(prefix + 'k', x, teacher, state_dir, bank, centered)
            value = projections(prefix + 'v', x, teacher, state_dir, bank)
            for p, spans in enumerate(offsets):
                for b, span in enumerate(spans):
                    qbranch = q[p, :, branches[b]]
                    observed = archive[p, :, branches[b]]
                    teacher_k, teacher_v = key['teacher'][span], value['teacher'][span]
                    target = sdpa(qbranch, teacher_k, teacher_v, HEADS)
                    if b == 0:
                        fit.require(torch.equal(target, teacher_v.expand_as(target)), 'Single-token teacher differs from V')
                    rounded = target.bfloat16()
                    idx = block, p, slice(None), b
                    metrics['replay_gpu_mse'][idx] = mse_steps(rounded, observed)
                    metrics['gpu_power'][idx] = observed.double().square().mean((1, 2))
                    for label in labels:
                        axis, mode = label.split('_')
                        k, v = (key[mode][span], teacher_v) if axis == 'k' else (teacher_k, value[mode][span])
                        y = sdpa(qbranch, k, v, HEADS)
                        if b == 0 and axis == 'k':
                            negative_key_max = max(negative_key_max, float((y - target).abs().max()))
                        metrics[label][idx] = mse_steps(rounded, y.bfloat16())
            print(stage, block + 1, '/', BLOCKS, flush=True)
    fit.require(negative_key_max == 0 and all(torch.isfinite(m).all() for m in metrics.values()), 'Invariant failed or invalid replay')
    dest = OUT / (stage + '_mse.safetensors')
    if dest.exists():
        saved = load_file(str(dest))
        fit.require(set(saved) == set(metrics) and all(torch.equal(saved[k], t) for k, t in metrics.items()), 'Different replay on rerun')
    else:
        with TemporaryDirectory(dir=OUT) as tmp:
            stagefile = Path(tmp) / dest.name
            save_file(metrics, str(stagefile))
            stagefile.replace(dest)
    mse, energy = (metrics[k].numpy() for k in ('replay_gpu_mse', 'gpu_power'))
    agreement = {branch: dict(relative_l2=float(np.sqrt(mse[..., i].mean() / energy[..., i].mean())),
                              block_relative_l2=stats(np.sqrt(mse[..., i].mean(axis=(1, 2)) / energy[..., i].mean(axis=(1, 2)))))
                 for i, branch in enumerate(BRANCHES)}
    result = dict(**binding, frozen_stage_sha256=digest(registry), mse_file_sha256=digest(dest), axes=list(AXES),
                  array_shape=list(mse.shape), branch_order=list(BRANCHES), summary=summarize(metrics, pairs),
                  matched_gpu_attention_input=agreement, negative_teacher_and_all_key_variants_max_abs=negative_key_max,
                  sampled_queries_by_branch={b: BLOCKS * PROMPTS * STEPS * len(ix) for b, ix in zip(BRANCHES, branches, strict=True)},
                  positive_valid_key_counts=[r['valid_tokens'][1] for r in old], generated_images=0)
    record(OUT / (stage + '.json'), result, immutable=True)
    print('negative-key invariant', negative_key_max, 'BF16 replay to GPU', agreement, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register', 'joint', 'centered'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.stage)
