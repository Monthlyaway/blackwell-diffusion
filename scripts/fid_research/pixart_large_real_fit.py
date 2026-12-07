"""Optimize native PixArt rank32 with exact FID of 400 generated and 2500 real images."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import load_pipeline, replace_layers
from compare_flux_supervisors import read_feature
from paired_fid_sensitivity import paired_sensitivity
from pixart_fid_cotangent import fid_cotangent
from pixart_fullpanel_fit import OUT as PARENT, prepare as fullpanel
from pixart_last_step_fit import STATE, read, sha_tensor
from pixart_scale_fit import checked_prefixes
from pixart_shrunk_fid import OUT as MATCHED, direction
from pixart_terminal_gradient import checked_checkpoint, digest, load_tensors, record, save_tensors
from pixart_terminal_up import canonical_up, replay_up, up_vjp
from pixart_up_fit import FRACTIONS
from real_fit_reference import CACHE, OUT as REAL
from search_fid_features import fid_terms

OUT = PARENT.parent / 'large_real_shrunk_fid400_v1'


def prepare():
    rows, train, rank, real = fullpanel()
    parent = read(PARENT / 'design.json')['design']
    plan = read(REAL / 'protocol.json')
    real_rows = read(REAL / 'manifest.json')
    if (len(real_rows) != 2500 or set(plan['category_counts'].values()) != {250}
            or digest(REAL / 'manifest.json') != plan['manifest_sha256']
            or {r['id'] for r in real_rows} & {r['id'] for r in rows}):
        raise ValueError('Independent real training bank differs from its registered panel')
    spec = dict(parent=digest(PARENT / 'design.json'), training=parent['fit_manifest_sha256'],
                development=parent['rerank_manifest_sha256'], settings=parent['settings'],
                original_up_sha256=parent['original_up_sha256'], fractions=list(FRACTIONS),
                matched_fit_sha256=digest(MATCHED / 'selection.json'), real_protocol_sha256=digest(REAL / 'protocol.json'),
                rationale_sha256=digest(PARENT.parent / 'fid_context_gradient/study.json'),
                budget=dict(physical_vjps=400, maximum_fit_suffix_replays=1600, maximum_development_suffix_replays=160),
                loss='Exact sample FID between all 400 training generations and 2500 independent MJHQ real images. '
                     'Differentiate all generated rows. Shrink in the same activation eigenbasis and use the identical '
                     'physical RMS budget and signed BF16 step grid as the 400 matched-real shrinkage training.',
                selection='Minimum actual training FID, zero first on ties. Freeze weights, then compare to original '
                          'and matched-real shrinkage on the existing 160-prompt development panel at ordinary FID160. '
                          'Advance to ordinary deployment if candidate improves original by more than 1e-6. '
                          'The 160 and previous FID400 results are known when this contrast is designed.',
                reference='Training reference size, identities, pairing and CPU-extracted versus GPU-extracted reference '
                          'features change together. Final quality always uses the original matched-reference evaluation.',
                source={p:digest(Path(__file__).with_name(p)) for p in
                        [Path(__file__).name,'pixart_shrunk_fid.py','pixart_terminal_up.py','pixart_fid_cotangent.py']})
    path = OUT / 'design.json'
    if path.exists():
        if read(path)['design'] != spec:
            raise ValueError('Large-reference design changed')
    else:
        if (OUT / 'gradients').exists() or (OUT / 'fit_selection.json').exists():
            raise ValueError('Register the objective before fitting')
        record(path, dict(registered_utc=datetime.now(timezone.utc).isoformat(), design=spec), immutable=True)
    return rows, train, rank, real, real_rows


def real_bank(real_rows):
    receipt = read(REAL / 'real_fit2500.json')
    plan = read(REAL / 'protocol.json')
    if (receipt['count'] != len(real_rows) or receipt['source']['protocol_sha256'] != digest(REAL / 'protocol.json')
            or receipt['image_hashes_sha256'] != plan['ordered_image_hashes_sha256']):
        raise ValueError('Incorrect training reference receipt')
    matrix, _ = read_feature(CACHE, real_rows, receipt['sha256'], {**receipt['source'], **plan['scoring']})
    return matrix


def fit(data):
    rows, train, rank, real, real_rows = data
    target = real_bank(real_rows)
    study = digest(OUT / 'design.json')
    parent = digest(PARENT / 'design.json')
    entries = checked_prefixes(rows, train, parent)
    base = np.stack([entries[i][2] for i in train])
    f0, cot = fid_cotangent(base, target)
    if abs(f0 - fid_terms(base, target)['fid']) > 1.e-7:
        raise ValueError('Training gradient and score differ')
    exclusive()
    torch.set_num_threads(4)
    pipe = load_pipeline('pixart')
    replace_layers(pipe.transformer, STATE, 'native')
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    pipe.vae.enable_gradient_checkpointing()
    gpu, cpu = ImageEvaluator(device='cuda', batch_size=1), ImageEvaluator(device='cpu', batch_size=1)
    cpu._inception().eval().requires_grad_(False)
    original = canonical_up(pipe)
    original_id = sha_tensor(original)
    if original_id != read(OUT / 'design.json')['design']['original_up_sha256']:
        raise ValueError('Native initial weights differ')
    gradients, moments = [], []
    for j, i in enumerate(train):
        path, signature, feature = entries[i]
        keys = dict(run=study, id=rows[i]['id'], capture_sha256=signature, original_up_sha256=original_id,
                    cotangent_sha256=sha_tensor(torch.from_numpy(cot[j])))
        cache = OUT / 'gradients' / path.name
        if not cache.exists():
            g, moment, audit = up_vjp(pipe, load_tensors(path), original, gpu, cpu, cot[j], feature)
            save_tensors(cache, {**keys, 'gradient':g, 'second_moment':moment, 'audit':audit})
        item = checked_checkpoint(cache, keys)
        gradients.append(item['gradient'])
        moments.append(item['second_moment'])
    rms = read(PARENT / 'gradient_diagnostics.json')['statistics']['equivalent_output_rms']
    update, stats = direction(torch.stack(gradients).double(), torch.stack(moments).double().mean(0), rms)
    weights = [(original.double()+f*update).bfloat16().contiguous() for f in FRACTIONS]
    record(OUT / 'direction.json', dict(design_sha256=study, real_features_sha256=digest(CACHE),
           physical_candidate_sha256=[sha_tensor(w) for w in weights], statistics=stats), immutable=True)

    def generate(weight, indices):
        wid = sha_tensor(weight)
        if wid == original_id:
            return np.stack([entries[i][2] for i in indices])
        features = []
        for i in indices:
            path, signature, _ = entries[i]
            cache = OUT / 'features' / wid / path.name
            keys = dict(run=study, id=rows[i]['id'], weight=wid, capture_sha256=signature)
            if not cache.exists():
                _, value = replay_up(pipe, load_tensors(path), weight, gpu)
                save_tensors(cache, {**keys, 'feature':torch.from_numpy(value).reshape(2048)})
            features.append(checked_checkpoint(cache, keys)['feature'].numpy())
        return np.stack(features)

    trials = []
    for fraction, weight in zip(FRACTIONS, weights, strict=True):
        x = generate(weight, train)
        trials.append(dict(fraction=fraction, weight=sha_tensor(weight), fid=fid_terms(x, target)['fid'],
                           descriptive_matched_fid400=fid_terms(x, real[train])['fid']))
        print('LARGE REAL FIT', trials[-1], flush=True)
    winner = min(range(len(trials)), key=lambda i:trials[i]['fid'])
    chosen = weights[winner]
    checkpoint = OUT / 'frozen_up.safetensors'
    if not checkpoint.exists():
        temp = checkpoint.with_suffix('.tmp')
        save_file(dict(logical_up=chosen.clone(), original_up=original.clone()), str(temp))
        temp.replace(checkpoint)
    saved = load_file(str(checkpoint))
    if not torch.equal(saved['logical_up'], chosen) or not torch.equal(saved['original_up'], original):
        raise ValueError('Frozen large-reference checkpoint changed')
    lock = dict(design_sha256=study, training=trials, fit_winner_index=winner, fraction=FRACTIONS[winner],
                checkpoint_sha256=digest(checkpoint), reference_features_sha256=digest(CACHE))
    record(OUT / 'fit_selection.json', lock, immutable=True)
    entries.update(checked_prefixes(rows, rank, parent))
    baseline = generate(original, rank)
    candidate = generate(chosen, rank)
    sel = read(MATCHED / 'selection.json')
    control_id = sel['training'][sel['fit_winner_index']]['weight']
    matched = np.stack([checked_checkpoint(MATCHED/'features'/control_id/entries[i][0].name,
                 dict(run=sel['design_sha256'], weight=control_id, id=rows[i]['id'],
                      capture_sha256=entries[i][1]))['feature'].numpy() for i in rank]) if control_id != original_id else baseline
    if abs(fid_terms(matched, real[rank])['fid'] - sel['rerank_fid']) > 1.e-7:
        raise ValueError('Matched comparator features changed')
    base_fid = fid_terms(baseline, real[rank])['fid']
    fid = fid_terms(candidate, real[rank])['fid']
    contrasts = {}
    for name, control in [('original', baseline), ('matched_real_shrinkage', matched)]:
        s = paired_sensitivity(candidate, control, real[rank], 8, 20261207)
        contrasts[name] = dict(delta=s['full']['difference'], approximate_t95=s['approximate_t95'])
    record(OUT / 'selection.json', {**lock, 'fit_selection_sha256':digest(OUT / 'fit_selection.json'),
           'rerank_count':len(rank), 'rerank_baseline_fid':base_fid, 'rerank_fid':fid, 'rerank_delta':fid-base_fid,
           'contrasts':contrasts, 'run_independent':bool(fid<base_fid-1.e-6)}, immutable=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.lock').open('a+b') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepared = prepare()
        if not args.prepare:
            fit(prepared)
