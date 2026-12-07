"""Replay four frozen V factors with the FID-selected K on eight archived SANA trajectories."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

import sana_masked_attention_replay as replay
import sana_masked_kv_deploy as deploy
import sana_null_value_fit as fit
from audit_next_round_data import lexical
from pixart_terminal_gradient import record

parent, ROOT = fit.parent, replay.ROOT
OUT = fit.OUT / 'attention'
GUIDANCE = 4.5
METRICS = ('positive', 'negative', 'positive_term', 'negative_term', 'cross_term', 'local_cfg',
           'positive_vs_archive', 'negative_vs_archive')


def components(positive, negative, scale):
    """One step per row. The empty caption has one V, shared by every spatial position."""
    if positive.ndim != 3 or negative.shape != (positive.shape[0], 1, positive.shape[2]):
        raise ValueError('Expected a step × query × channel positive error and one empty V error per step')
    positive, negative = positive.double(), negative.double()
    a, b = scale * positive, (1 - scale) * negative
    meansq = lambda x: x.square().mean((1, 2))
    scores = dict(positive=meansq(positive), negative=meansq(negative),
                  positive_term=meansq(a), negative_term=meansq(b),
                  cross_term=2 * (a * b).mean((1, 2)), local_cfg=meansq(a + b))
    torch.testing.assert_close(scores['local_cfg'], scores['positive_term'] + scores['negative_term']
                               + scores['cross_term'], atol=1e-17, rtol=1e-11)
    return scores


def inputs():
    design = replay.read(replay.OUT / 'design.json')
    agreement = replay.read(replay.OUT / 'joint.json')
    original_cells = replay.OUT / 'joint_mse.safetensors'
    require, digest = parent.require, replay.digest
    require(agreement['design_sha256'] == digest(replay.OUT / 'design.json') and
            agreement['mse_file_sha256'] == digest(original_cells), 'Changed archived teacher replay')
    meta = replay.read(replay.CAPTURE / 'manifest.json')['metadata']
    rows = meta['prompts']
    cal = replay.read(fit.OUT / 'fit_design.json')
    receipt = replay.read(fit.OUT / 'fit_receipt.json')
    source = cal['calibration']
    cfg = replay.read(parent.decoder.CFG)
    state_dir = ROOT / cfg['state_dir']
    require(design['capture_manifest'] == digest(replay.CAPTURE / 'manifest.json') and
            design['teacher_sha256'] == source['teacher_sha256'] == digest(parent.decoder.MODEL) and
            design['model_config_sha256'] == digest(replay.CONFIG) and
            design['source_config_sha256'] == source['source_config_sha256'] == digest(parent.decoder.CFG)
            and source['state_fingerprint'] == cfg['state_fingerprint'], 'Changed teacher, capture or native source')
    require(rows == design['archived_rows'] == replay.read(ROOT / meta['manifest'])[8:16] and
            digest(ROOT / meta['manifest']) == meta['manifest_sha256'] and len(rows) == 8 and
            all(r['id'].startswith('qdiff:') for r in rows) and
            all(digest(parent.cache_path(r)) == design['embeddings'][r['id']] for r in rows)
            and source['encoder_sha256'] == meta['encoder_provenance']['sha256'], 'Changed replay rows or text encoder')
    development = []
    for split, manifest in parent.MANIFEST.items():
        path = parent.OUT / manifest
        require(digest(path) == source[split + '_manifest_sha256'], 'Changed fit captions')
        development.extend(replay.read(path))
    require(not ({r['id'] for r in rows} & {r['id'] for r in development}) and
            not ({lexical(r['prompt']) for r in rows} & {lexical(r['prompt']) for r in development}),
            'Archived captions overlap V fitting or projection diagnostics')
    for paths in (design['capture_files'], design['code'], source['sources']):
        require(all(digest(ROOT / name) == sha for name, sha in paths.items()), 'Changed archived data or software')
    require(all(digest(state_dir / (name + '.pt')) == source['state_layer_sha256'][name] for name in parent.NAMES)
            and cal['driver'] == digest(Path(fit.__file__)) and cal['arms'] == list(fit.ARMS)
            and receipt['fit_n'] == 250 and receipt['diagnostic_n'] == 60, 'Changed local calibration')
    oldpath = parent.decoder.MASK / 'coverage.json'
    require(digest(oldpath) == design['coverage_sha256'] == source['caption_coverage_sha256'], 'Changed coverage')
    old = replay.read(oldpath)['results']['heldout_activations']['rows']
    require([r['id'] for r in rows] == [r['id'] for r in old], 'Unmatched caption witnesses')
    selection = replay.read(parent.OUT / 'selection.json')
    require(digest(parent.OUT / 'selection.json') == cal['parent_selection_sha256'] and
            selection['winner'] == min(selection['scores'], key=lambda k: selection['scores'][k]['fid']) == 'k4_v0'
            and selection['gains'] == [1., 0.] and selection['n'] == 128, 'Wrong measured K parent')
    proposals, ups = parent.load_proposals(), fit.load_directions()
    bank = deploy.packed_weights(proposals, 1., 0.)
    packed = {}
    for arm in fit.ARMS:
        for name in fit.NAMES:
            bank[name] = deploy.pack_up(ups[name][arm])
        packed[arm] = deploy._hash_bank(bank)
    require(packed['original'] == selection['physical_sha256'] == cal['parent_packed_sha256']
            and all(torch.equal(ups[n]['original'].view(torch.int16), proposals[n][0].view(torch.int16))
                    for n in fit.NAMES), 'V baseline or selected packed K differs')
    files = [Path(__file__).resolve(), Path(deploy.__file__), fit.OUT / 'fit_design.json', fit.OUT / 'fit_receipt.json',
             fit.OUT / 'values.safetensors', parent.OUT / 'selection.json', replay.OUT / 'design.json',
             replay.OUT / 'joint.json', original_cells]
    binding = dict(sources={str(p.relative_to(ROOT)): digest(p) for p in files}, packed_kv_sha256=packed,
                   arms=list(fit.ARMS), metrics=list(METRICS), axes=['arm','block','prompt','step'],
                   guidance=GUIDANCE, torch=str(torch.__version__), cpu_threads=torch.get_num_threads(),
                   endpoint='Fixed BF16 query, CPU FP32 headwise SDPA and BF16 rounding at the to_out.0 input. '
                            'All arms use the same FID128-selected native K proposal. Quantized V changes alone.',
                   cfg='Local hypothetical 4.5 * positive error - 3.5 * empty error before the output projection. '
                       'Broadcast the unique empty V error at the six matched positive spatial positions.',
                   aggregation='Mean over channels and sampled positions within branch, then equal block, prompt and step. '
                               'Empty caption is one condition despite repeated steps/queries/prompts.')
    record(OUT / 'design.json', binding, immutable=True)
    return rows, meta, old, state_dir, proposals, ups, load_file(str(original_cells))


def value_outputs(name, x, teacher, state_dir, ups):
    state = parent.decoder.load(state_dir / (name + '.pt'))
    parent.require(torch.equal(ups['original'].view(torch.int16), state['up'].bfloat16().view(torch.int16)),
                   'V differs from native state at ' + name)
    w, bias = [teacher.get_tensor(name + '.' + tag) for tag in ('weight', 'bias')]
    residual, low, reference, _ = parent.decoder.project(x, state, w, bias)
    down = (state['down'].bfloat16().double() / state['smooth'].bfloat16().double()).bfloat16()
    hidden = parent.decoder.rounded(x.float() @ down.float().T)
    parent.require(torch.equal(hidden @ ups['original'].float().T, low), 'V low-rank reconstruction differs')
    return reference, {arm: parent.decoder.predict(residual, hidden @ matrix.float().T, bias, 1.)
                       for arm, matrix in ups.items()}


@torch.inference_mode()
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, meta, old, state_dir, proposals, ups, previous = inputs()
    _, branches = replay.branch_rows()
    shape = (replay.BLOCKS, replay.PROMPTS, replay.STEPS)
    scores = {name: torch.empty((len(fit.ARMS), *shape), dtype=torch.float64) for name in METRICS}
    witness = {name: torch.empty((*shape, 2), dtype=torch.float64) for name in ('replay_gpu_mse', 'gpu_power')}
    with safe_open(parent.decoder.MODEL, framework='pt', device='cpu') as teacher:
        x, offsets = replay.captions(teacher, rows, meta, old)
        for block in range(replay.BLOCKS):
            stem = f'transformer_blocks.{block}.attn2.to_'
            q, archive = replay.captures(block, meta, teacher)
            key = replay.projections(stem + 'k', x, teacher, state_dir, proposals)
            reference, values = value_outputs(stem + 'v', x, teacher, state_dir, ups[stem+'v'])
            for p, spans in enumerate(offsets):
                errors, archived = {}, {}
                for b, span in enumerate(spans):
                    qs, observed = q[p, :, branches[b]], archive[p, :, branches[b]]
                    target = replay.sdpa(qs, key['teacher'][span], reference[span], replay.HEADS).bfloat16()
                    witness['replay_gpu_mse'][block,p,:,b] = replay.mse_steps(target, observed)
                    witness['gpu_power'][block,p,:,b] = observed.double().square().mean((1,2))
                    for arm in fit.ARMS:
                        output = replay.sdpa(qs, key['joint'][span], values[arm][span], replay.HEADS).bfloat16()
                        if b == 0:
                            parent.require(torch.equal(target, reference[span].bfloat16().expand_as(target))
                                           and torch.equal(output, values[arm][span].bfloat16().expand_as(output)),
                                           'Single-token output depends on empty-branch query')
                        errors[b, arm] = output.double() - target.double()
                        archived[b, arm] = replay.mse_steps(output, observed)
                for i, arm in enumerate(fit.ARMS):
                    vals = components(errors[1, arm], errors[0, arm][:,:1], GUIDANCE)
                    vals.update(negative_vs_archive=archived[0, arm], positive_vs_archive=archived[1, arm])
                    for metric, data in vals.items():
                        scores[metric][i,block,p] = data
            print(f'QDiff trajectories: {block+1}/{replay.BLOCKS} blocks', flush=True)
    for name, data in witness.items():
        torch.testing.assert_close(data, previous[name], atol=1e-10, rtol=1e-5)
    for name, tensor in {**scores, **witness}.items():
        parent.require(tensor.isfinite().all(), 'Nonfinite ' + name)
    arrays = {k: v.numpy() for k, v in {**scores, **witness}.items()}
    dest = OUT / 'per_step.npz'
    if dest.exists():
        with np.load(dest, allow_pickle=False) as saved:
            parent.require(set(saved.files) == set(arrays) and all(np.array_equal(saved[k],v) for k,v in arrays.items()),
                           'New replay differs from recorded arrays')
    else:
        with NamedTemporaryFile(dir=OUT, suffix='.npz', delete=False) as t:
            np.savez_compressed(t, **arrays)
        Path(t.name).replace(dest)
    results = {}
    for i, arm in enumerate(fit.ARMS):
        means = {k: float(v[i].mean()) for k,v in scores.items()}
        better = {}
        for name in ('positive','negative','local_cfg'):
            delta = scores[name][i] - scores[name][0]
            better[name] = dict(blocks=int((delta.mean((1,2)) < 0).sum()), prompts=int((delta.mean((0,2)) < 0).sum()),
                                steps=int((delta.mean((0,1)) < 0).sum()))
        results[arm] = dict(mean=means, lower_than_original=better)
    agreement = {branch: float((witness['replay_gpu_mse'][...,b].mean()/witness['gpu_power'][...,b].mean()).sqrt())
                 for b,branch in enumerate(replay.BRANCHES)}
    result = dict(design_sha256=replay.digest(OUT/'design.json'), per_step_sha256=replay.digest(dest),
                  scores=results, teacher_vs_archived_gpu_relative_l2=agreement,
                  max_cell_delta_to_prior_witness={k:float((v-previous[k]).abs().max()) for k,v in witness.items()},
                  shape=list(shape), queries={k: int(np.prod(shape)*len(ix)) for k,ix in zip(replay.BRANCHES,branches)},
                  projection_mse_60_prompt=replay.read(fit.OUT/'fit_receipt.json')['heldout'], generated_images=0)
    record(OUT/'results.json', result, immutable=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run()
