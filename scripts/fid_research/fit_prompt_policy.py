"""Fit a prompt-only choice between two observed native NVFP4 checkpoints by exact clean FID.

All counterfactual images come from a previously reported MJHQ5000 benchmark.
The new partitions evaluate reproducibility within this historical archive.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np
from scipy import sparse
from scipy.cluster.vq import kmeans2
from scipy.sparse.linalg import svds

from atomic_metadata import atomic_write_text
from audit_next_round_data import lexical
from paired_fid_sensitivity import feature_data, paired_sensitivity
from search_fid_features import digest, fid_terms

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {'sana': ('svd_iter_r32', 'i3_output_mse'),
           'flux': ('custom_svd_iter_r32', 'custom_i3_output_mse')}
SEED = 37029
GROUPS = 4


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    value = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if path.exists() and json.loads(path.read_text()) != obj:
        raise ValueError(f'Run identity or measurement changed at {path}')
    atomic_write_text(path, value)


def hash_number(key, text):
    return int.from_bytes(hashlib.sha256((key + '\0' + text).encode()).digest()[:8], 'little')


def token_counts(text):
    return Counter(re.findall(r"[a-z]{2,}", text.casefold()))


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def vectorize(prompts, words, idf):
    lookup = {word: i for i, word in enumerate(words)}
    data, indices, indptr = [], [], [0]
    for prompt in prompts:
        values = [(lookup[w], (1 + np.log(c)) * idf[lookup[w]]) for w, c in token_counts(prompt).items() if w in lookup]
        norm = max(sum(v*v for _, v in values)**.5, 1e-12)
        indices.extend(i for i, _ in values)
        data.extend(v/norm for _, v in values)
        indptr.append(len(data))
    return sparse.csr_matrix((data, indices, indptr), shape=(len(prompts), len(words)))


def clusters(prompts, model):
    x = normalized(vectorize(prompts, model['words'], model['idf']) @ model['vectors'])
    distance = ((x[:, None, :] - model['centers'][None, :, :])**2).sum(-1)
    return distance.argmin(1)


def fit_clusters(prompts, path):
    if not path.exists():
        counts = Counter(word for prompt in prompts for word in token_counts(prompt))
        words = np.array(sorted(w for w, n in counts.items() if 4 <= n <= len(prompts)*.30))
        idf = np.array([np.log((1+len(prompts))/(1+counts[w]))+1 for w in words])
        matrix = vectorize(prompts, words, idf)
        _, _, vt = svds(matrix, k=24, rng=np.random.default_rng(SEED))
        vectors = vt.T.copy()
        projected = normalized(matrix @ vectors)
        centers, _ = kmeans2(projected, GROUPS, iter=60, minit='++', rng=np.random.default_rng(SEED))
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            np.savez_compressed(f, words=words, idf=idf, vectors=vectors, centers=centers)
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as obj:
        return dict(obj)


def split_rows(rows):
    keys = [lexical(r['prompt']) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: hash_number('native-prompt-policy-fold-1', keys[i]))
    selected, used = [], set()
    for i in order:
        if keys[i] and keys[i] not in used:
            selected.append(i)
            used.add(keys[i])
    return {k: np.asarray(v) for k, v in [('fit', selected[:1600]), ('rerank', selected[1600:3000]), ('holdout', selected[3000:])]}


def choices(rows, model):
    prompts = [r['prompt'] for r in rows]
    groups = clusters(prompts, model)
    uniform = np.array([hash_number('native-policy-mixture-1', p)/2**64 for p in prompts])
    masks = {f'cluster_{i:02d}': ((1 << groups) & i) != 0 for i in range(1 << GROUPS)}
    for pct in (25, 50, 75):
        masks[f'hash_{pct}'] = uniform < pct/100
    return masks, groups, uniform


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT/'results/reports/prompt_policy_historical')
    p.add_argument('--model', choices=SOURCES, required=True)
    args = p.parse_args()
    directory = args.output/args.model
    directory.mkdir(parents=True, exist_ok=True)
    manifest = ROOT/'artifacts/data/test5000.json'
    archive = ROOT/'results/reports/historical5000_fid_sensitivity/summary.json'
    receipt = json.loads(archive.read_text())['artifacts']
    rows = json.loads(manifest.read_text())
    partitions = split_rows(rows)
    assert len(rows) == 5000 and len(partitions['holdout']) >= 1990
    arms = SOURCES[args.model]
    selected_paths = []
    for label in ('mjhq', *(args.model+'_'+name for name in arms)):
        item = receipt[label]
        source = ROOT/item['cache']
        if digest(source) != item['sha256']:
            raise ValueError(f'Unregistered features: {source}')
        selected_paths.append((source, item['sha256']))
    write(directory/'design.json', dict(
        model=args.model, manifest_sha256=digest(manifest), driver_sha256=digest(Path(__file__)),
        feature_caches={str(path.relative_to(ROOT)):sha for path,sha in selected_paths}, arms=list(arms),
        prompt_features='TF-IDF train vocabulary df >=4 and <=30%, uncentered rank24 SVD, L2-normalize, four k-means clusters; no reference/category input',
        distribution_objective='Exact 2048-dimensional empirical clean FID on generated rows selected by a hard prompt-only rule',
        candidate_space='16 assignments of four lexical groups to two native checkpoints plus three fixed prompt-hash mixtures',
        selection='Fit FID1600, rerank two best nonconstant lexical masks, best hash mixture, and both constants by FID1400. Tie favors constants. Freeze before historical holdout.',
        evaluation='Preexisting historical benchmark with previously observed aggregate scores. Independent within this fit only. Previously reported scores inform archive choice.',
        seed=SEED, partitions={k:[rows[i]['id'] for i in ix] for k,ix in partitions.items()}))
    text_model = fit_clusters([rows[i]['prompt'] for i in partitions['fit']], directory/'text_model.npz')
    masks, groups, uniform = choices(rows, text_model)
    ids = [r['id'] for r in rows]
    matrices = []
    for path, _ in selected_paths:
        feature_ids, features, _ = feature_data(path)
        if feature_ids.tolist() != ids:
            raise ValueError(f'Feature ID mismatch: {path}')
        matrices.append(features)
    real, baseline, alternate = matrices
    constants = ['cluster_00', f'cluster_{(1<<GROUPS)-1:02d}']

    def assemble(mask, ix):
        return np.where(mask[ix, None], alternate[ix], baseline[ix])

    def measure(split, keys):
        ix = partitions[split]
        scores = {}
        for key in keys:
            path = directory/split/(key+'.json')
            if path.exists():
                scores[key] = json.loads(path.read_text())['fid']
                continue
            mask = masks[key]
            score = fid_terms(assemble(mask, ix), real[ix])['fid']
            write(path, dict(policy=key, fid=score, count=len(ix), alternate_count=int(mask[ix].sum()),
                             design_sha256=digest(directory/'design.json'), text_model_sha256=digest(directory/'text_model.npz')))
            scores[key] = score
            print(args.model, split, key, score, flush=True)
        return scores

    fit = measure('fit', list(masks))
    lexical_keys = [k for k in fit if k.startswith('cluster_') and k not in constants]
    hash_keys = [k for k in fit if k.startswith('hash_')]
    finalists = constants + sorted(lexical_keys, key=fit.get)[:2] + [min(hash_keys, key=fit.get)]
    rerank = measure('rerank', finalists)
    winner = min(finalists, key=rerank.get)
    lexical_winner = min(finalists[2:4], key=rerank.get)
    constant = min(constants, key=rerank.get)
    rate = float(masks[lexical_winner][partitions['fit']].mean())
    masks['hash_matched_to_lexical'] = uniform < rate
    frozen = dict(winner=winner, best_lexical=lexical_winner, best_constant=constant, best_fit_hash=finalists[-1],
                  matched_rate=rate, fit=fit, rerank=rerank, model_sha256=digest(directory/'text_model.npz'),
                  cluster_counts=np.bincount(groups[partitions['fit']], minlength=GROUPS).tolist(),
                  top_terms=[[str(w) for w in text_model['words'][np.argsort(text_model['vectors'] @ c)[-8:][::-1]]]
                             for c in text_model['centers']])
    write(directory/'selection.json', frozen)
    keys = list(dict.fromkeys([winner, lexical_winner, *constants, finalists[-1], 'hash_matched_to_lexical']))
    holdout = measure('holdout', keys)
    ix = partitions['holdout']
    report = dict(count=len(ix), winner=winner, best_constant=constant, realized_fids=holdout,
                  delta_selected_vs_fixed=holdout[winner]-holdout[constant],
                  delta_lexical_vs_matched_mixture=holdout[lexical_winner]-holdout['hash_matched_to_lexical'],
                  selection_sha256=digest(directory/'selection.json'))
    if winner != constant:
        n = len(ix)
        buckets = next(k for k in range(10,2,-1) if n % k == 0)
        ci = paired_sensitivity(assemble(masks[winner], ix), assemble(masks[constant], ix), real[ix], buckets, SEED)
        report['paired_delete_group_interval'] = {k:v for k,v in ci.items() if k!='omitted_indices'}
    write(directory/'holdout.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
