"""Fit a frozen FLUX feed-forward gain policy using mean projected T5 and native image FID."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from safetensors import safe_open
from scipy.stats import spearmanr
import torch
from torch.nn.functional import linear

from blackwell_quant.flux_fused import flux_group_specs
from blackwell_quant.research import flux_dev
from blackwell_quant.runtime import encoder_cache_key
import flux_prompt_response as policy
from flux_schnell_prompt_verify import bank as schnell_bank
from verify_flux_prompt_gain import digest, open_bank as dev_bank, read, require


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/reports/flux_context_gain_fid_v1'
DIRS = {'dev': ROOT/'results/flux_dev', 'schnell': ROOT/'results/flux'}
DONOR = {'dev': DIRS['dev']/'prompt_gain_fid_v1', 'schnell': DIRS['schnell']/'prompt_gain_transfer_v1'}
REAL = ROOT/'results/fid_protocol/real_fit2500/features.npz'
TRAIN = ROOT/'artifacts/data/search.json'
PANELS = {'dev': DIRS['dev']/'pooled_fid_v1/new_fit128.json', 'schnell': ROOT/'artifacts/data/search_confirm256.json'}
DEV_START = DIRS['dev']/'pooled_fid_v1/extra128/execution.json'


def save(path, data):
    """Atomically freeze JSON; preserve the original registration timestamp on reruns."""
    if path.exists():
        require(read(path) == data, 'Different frozen file ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')
    Path(f.name).replace(path)


def timestamp(path, key, data):
    previous = read(path)[key] if path.exists() else datetime.now(timezone.utc).isoformat()
    save(path, {key: previous, **data})


def array_hash(x):
    return sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def design_path(model):
    return DIRS[model]/'direct_fid_gains_v1/design.json'


def protocol():
    p = OUT/'protocol.json'
    dependencies = [Path(__file__), Path(policy.__file__), Path(policy.FixedReference.__module__.replace('.', '/'))]
    dependencies[-1] = Path(policy.__file__).with_name('sana_budget_fid_math.py')
    dependencies += [TRAIN, *PANELS.values(), *(design_path(m) for m in DIRS)]
    for d in DONOR.values():
        dependencies.extend(d/name for name in ('protocol.json','selection.json','train_sources.json'))
    state = dict(sources={str(f.relative_to(ROOT)):digest(f) for f in dependencies},
                 real2500_sha256=digest(REAL),
                 input='All positions, BF16 T5 arithmetic mean, then native context_embedder W and bias in FP64.',
                 fit='Use original native unit and FF gain 1.0625 archived PNG features and the fixed real2500. '
                     'Same four-fold replacement-cost ridge, fold hash, and unit/challenger/adaptive minimum OOF '
                     'FID selection with insertion-order ties as flux_prompt_response.fit. Fit both before evaluation.',
                 evaluation='Independent prompts. Full ordinary matched-JPEG image FID of folded adaptive, selected '
                            'policy, local CLIP adaptive, unit, challenger and schnell official when available. '
                            'Eight paired equal deletion groups; schnell seed 20261206, dev seed 20261208. '
                            'Compare adaptive and selected with each physical comparator and local CLIP adaptive. '
                            'Schnell holdout previously evaluated for other policies. Dev extra128 prospective. '
                            'No GPU timing or online mixed-route inference in this replay.')
    timestamp(p, 'registered_utc', state)
    return state


def read_weights(model, full):
    d = read(design_path(model))
    src = d['source']
    p = Path(src['checkpoint_path'])
    expected = src['official']['native_checkpoint_sha256']
    if full:
        require(digest(p) == expected, 'Unexpected native checkpoint for ' + model)
    if model == 'schnell':
        custom = src['custom']
        manifest = Path(custom['groups'])/'manifest.json'
        specs = {name for name, _, _ in flux_group_specs()}
        require(digest(manifest) == custom['groups_manifest_sha256'] and len(specs) == 304
                and 'context_embedder' not in specs and d['train_base'] == 'custom', 'Wrong schnell custom scope')
    else:
        require(d['train_base'] == 'official' and not src['custom'], 'Wrong dev model')
    with safe_open(p,framework='pt',device='cpu') as f:
        w, b = (f.get_tensor('context_embedder.'+key) for key in ('weight','bias'))
    require(w.shape == (3072,4096) and b.shape == (3072,) and w.dtype == b.dtype == torch.bfloat16,
            'Unexpected physical projection')
    info = dict(checkpoint=str(p.relative_to(ROOT)), checkpoint_sha256=expected,
                source=src['official']['encoder_provenance']['sha256'], dtype='bfloat16',
                weight_shape=list(w.shape), bias_shape=list(b.shape),
                weight_sha256=array_hash(w.view(torch.uint16).numpy()),
                bias_sha256=array_hash(b.view(torch.uint16).numpy()))
    return w,b,info


def read_text(model, row, encoder):
    if model == 'dev':
        return flux_dev.read_embeddings(row, encoder)
    p = ROOT/'artifacts/embeddings/flux'/(encoder_cache_key(row)+'.pt')
    saved = torch.load(p, weights_only=True, map_location='cpu')
    x = saved['kwargs']
    require(saved['prompt'] == row['prompt'] and saved['model'] == 'flux' and
            saved['encoder_provenance_sha256'] == encoder and x['prompt_embeds'].shape == (1,256,4096)
            and x['pooled_prompt_embeds'].shape == (1,768) and all(t.dtype == torch.bfloat16 for t in x.values()),
            'Unexpected schnell cache at '+row['id'])
    return x


def gather(model, rows, w, b, info, clip=None, reference_forward=False):
    means, pooled, evidence = [], [], []
    diagnostic = None
    for i, row in enumerate(rows):
        tensors = read_text(model, row, info['source'])
        x = tensors['prompt_embeds'][0]
        pooled.append(tensors['pooled_prompt_embeds'][0].float().numpy())
        means.append(x.mean(dim=0, dtype=torch.float64).numpy())
        evidence.append({'id': row['id'], 'cache_key':encoder_cache_key(row),
                         't5_bf16_sha256':array_hash(x.view(torch.uint16).numpy())})
        if i == 0 and reference_forward:
            diagnostic = linear(x, w, b).mean(dim=0, dtype=torch.float64).numpy()
    mean, pooled = np.stack(means), np.stack(pooled)
    if clip is not None:
        require(np.array_equal(pooled,clip), 'CLIP cache differs from signed image bank')
    h = mean @ w.double().numpy().T + b.double().numpy()
    require(np.isfinite(h).all() and np.isfinite(mean).all(), 'Nonfinite T5 moment')
    proof = dict(rows=evidence, tokens=x.shape[0], mean_sha256=array_hash(mean),
                 projected_sha256=array_hash(h), pooled_sha256=array_hash(pooled))
    if diagnostic is not None:
        error = h[0] - diagnostic
        proof['cpu_bf16_forward'] = dict(id=rows[0]['id'], relative_l2=float(np.linalg.norm(error)/np.linalg.norm(diagnostic)),
                                         maximum_abs=float(np.abs(error).max()))
    return mean,h,pooled,proof


def fold_model(w, b, head):
    v = np.asarray(head['weights'])
    return {'weights':(w.T @ v).tolist(), 'intercept':float(b @ v + head['intercept'])}


def check_fold(mean, h, head, folded):
    costs, reduced = policy.response(h,head), policy.response(mean,folded)
    error = float(np.abs(costs-reduced).max())
    require(error < 1e-8 and np.array_equal(costs<0,reduced<0), 'Folded costs or decisions changed')
    return error, reduced


def comparison(a, b):
    a, b = np.asarray(a,dtype=np.float64), np.asarray(b,dtype=np.float64)
    dot = np.einsum('ij,ij->i',a,b)
    cosine = dot/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    offset = np.linalg.norm(a-b,axis=1)/np.linalg.norm(a,axis=1)
    return dict(n=len(a),exact=int(np.equal(a,b).all(1).sum()),mean_cosine=float(cosine.mean()),
                mean_relative_l2_to_dev=float(offset.mean()), median_relative_l2_to_dev=float(np.median(offset)),
                max_abs=float(np.abs(a-b).max()))


def corr(a,b):
    return float(spearmanr(a,b).statistic)


def train():
    p = OUT/'selection.json'
    if not p.exists():
        require(not DEV_START.exists(), 'Prospective dev image generation has started before fit')
        require(not any(OUT.glob('outcome*.json')), 'Holdout already evaluated')
    plan = protocol()
    with np.load(REAL,allow_pickle=False) as f:
        real = f['features']
    rows = read(TRAIN)
    ids = [r['id'] for r in rows]
    results, moments, matrices = {},{},{}
    for model,d in DONOR.items():
        dsn = read(design_path(model))
        require(digest(TRAIN) == dsn['search']['sha256'], 'Changed training panel')
        old = read(d/'selection.json')
        require(old['protocol'] == digest(d/'protocol.json')
                and read(d/'protocol.json')['plan']['real2500'] == plan['real2500_sha256'], 'Different upstream fit')
        if model == 'schnell':
            bank_ids,bank = schnell_bank('train', old['training_sources'],len(rows))
            old = old['local']
        else:
            bank_ids,bank = dev_bank('train', old['sources'])
        require(ids == bank_ids and len(ids) == 128, 'Misaligned training IDs')
        w,b,info = read_weights(model,full=True)
        matrices[model] = w,b
        mean,h,clip,proof = gather(model,rows,w,b,info,bank['pooled_clip'],reference_forward=True)
        moments[model] = mean,h,clip
        candidate = policy.fit(h,bank['unit'],bank['challenger'],real,ids)
        require(candidate['folds'] == old['folds'] and
                np.allclose(candidate['symmetrized_cost'], old['symmetrized_cost'],atol=1e-7,rtol=0),
                'Different image labels or fold definition from CLIP')
        folded = fold_model(w.double().numpy(),b.double().numpy(),candidate['model'])
        err,_ = check_fold(mean,h,candidate['model'],folded)
        delta = bank['challenger'].astype(float) - bank['unit']
        displacements = np.einsum('ij,ij->i',delta,delta)
        def summarize(fit):
            return dict(oof_fids=fit['oof_scores'],oof_challenger=fit['oof_challenger_count'],winner=fit['winner'],
                        cost_spearman=corr(fit['oof_predicted_cost'], fit['symmetrized_cost']),
                        oof_cost_vs_displacement_spearman=corr(fit['oof_predicted_cost'],displacements))
        results[model] = dict(checkpoint=info,train_conditions=proof,fit=candidate,folded=folded,
                              maximum_fold_error=err, image_feature_mean_squared_l2=float(displacements.mean()),
                              displacement_vs_signed_cost_spearman=corr(displacements,candidate['symmetrized_cost']),
                              clip=summarize(old),context=summarize(candidate))
    shared = {k:comparison(a,b) for k,a,b in zip(('mean_t5','projected_t5','pooled_clip'),
              moments['dev'],moments['schnell'],strict=True)}
    for i,key in enumerate(('weight','bias')):
        a,b = (matrices[m][i].double().numpy().reshape(1,-1) for m in ('dev','schnell'))
        shared[key] = comparison(a,b)
    shared['cross_model_signed_cost_spearman'] = corr(*(results[m]['fit']['symmetrized_cost'] for m in ('dev','schnell')))
    if not p.exists():
        require(not DEV_START.exists(), 'Dev started during training')
    timestamp(p,'frozen_utc',dict(protocol_sha256=digest(OUT/'protocol.json'), models=results,cross_model=shared))
    print(json.dumps({m:r['context'] for m,r in results.items()},indent=2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('fit',))
    cli.parse_args()
    train()
