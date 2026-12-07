"""Replay a fixed generation budget, comparing uniform FID queries to two-stage allocation."""
from collections import Counter
from pathlib import Path

import numpy as np

from benchmark_paired_objectives import BUDGETS, METHODS, SEED, split_rows
from selector_rank_audit import DATA, EXTRA, OUT as ARCHIVE, OnQuery, load_manifest, read, source
from search_fid_features import ROOT, digest
from search_flux_gains import save

OUT = ROOT / 'results/reports/fid_query_allocation'
N_EARLY, N_FIXED, N_FINAL = 64, 128, 160
T7 = 2.364624251


def run(model):
    previous_file = ARCHIVE / (model + '_rank.json')
    previous = read(previous_file)
    rows = load_manifest(DATA / 'test5000.json')
    challenger, base = METHODS[model]
    arms = [base, challenger, *EXTRA[model][:-1]]
    ref, sha = source('mjhq',rows)
    if sha != previous['archive_sha256']['reference'] or len(arms)!=3 or 3*N_FIXED!=3*N_EARLY+2*(N_FINAL-N_EARLY):
        raise ValueError('Historical inputs or generation budget differ')
    mats = {}
    for arm in arms:
        mats[arm], sha = source(model+'_'+arm,rows)
        if sha != previous['archive_sha256'][arm]:
            raise ValueError('Wrong historical generated images')
    old = {(d['fold'],d['rep']):d['estimates'] for d in previous['draws'] if d['n']==N_FIXED}
    draws = []
    for fold, (_, query, test) in enumerate(split_rows(rows)):
        if len(query)!=1000 or len(test)!=2499:
            raise ValueError('Unexpected historical partition')
        real = ref[query].astype(np.float64)
        rr = real @ real.T
        metrics = {k:OnQuery(mats[k][query].astype(np.float64),real,rr) for k in arms}
        rng = np.random.default_rng(SEED+fold+100)
        target = previous['fold_targets'][fold]
        best = min(arms,key=target.get)
        for rep in range(64):
            order = rng.choice(len(query),max(BUDGETS),replace=False)
            early = order[:N_EARLY]
            fixed = {k:metrics[k](order[:N_FIXED])['fid'] for k in arms}
            if any(abs(v-fixed[base]-old[fold,rep][k]['FID'])>1e-7 for k,v in fixed.items()):
                raise ValueError('Reconstructed fixed-budget scores disagree with their previous audit')
            first = {k:metrics[k](early)['fid'] for k in arms}
            ranked = sorted(arms,key=first.get)
            pair = ranked[:2]
            # The final query only computes the surviving two configurations for either individual policy.
            # Cache scores across policies during replay. Each policy receives only the scores it requests.
            cache = {}
            def final(arm):
                if arm not in cache:
                    cache[arm] = metrics[arm](order[:N_FINAL])['fid']
                return cache[arm]
            keep = [base, min(arms[1:],key=first.get)]
            gap = first[ranked[2]]-first[ranked[1]]
            deltas = []
            for i in range(8):
                ix = early[np.arange(N_EARLY)//8 != i]
                deltas.append(metrics[ranked[2]](ix)['fid']-metrics[ranked[1]](ix)['fid'])
            se = float(np.std(deltas,ddof=0)*np.sqrt(7))
            # This is a deterministic screen after inspecting three arms, not a coverage claim.
            confident = gap > T7*se
            picks = dict(uniform=min(arms,key=fixed.get), race=min(pair,key=final),
                         keep_baseline_race=min(keep,key=final))
            picks['guarded_race'] = picks['race'] if confident else picks['uniform']
            draws.append(dict(fold=fold,repeat=rep, query_ids=[rows[query[j]]['id'] for j in order[:N_FINAL]],
                stage1=first, margin=gap, delete_se=se, guarded_pruned=bool(confident),
                early_eliminated_best=ranked[2]==best, best=best, picks=picks,
                regret={k:target[v]-target[best] for k,v in picks.items()}))
    summary = {k:dict(best_fraction=float(np.mean([d['picks'][k]==d['best'] for d in draws])),
                      mean_heldout_regret=float(np.mean([d['regret'][k] for d in draws])),
                      choices=dict(Counter(d['picks'][k] for d in draws))) for k in draws[0]['picks']}
    prev=previous['summary']['native']['128']['FID']
    if (abs(prev['mean_heldout_regret']-summary['uniform']['mean_heldout_regret'])>1e-7 or
            prev['best_fraction']!=summary['uniform']['best_fraction']):
        raise ValueError('Original FID128 choices were not reproduced')
    save(OUT/(model+'.json'),dict(summary=summary, draws=draws, raw_fid_queries_per_policy=384,
             early_eliminated_best_fraction=float(np.mean([d['early_eliminated_best'] for d in draws])),
             guarded_prune_fraction=float(np.mean([d['guarded_pruned'] for d in draws])),
             prior_sha256=digest(previous_file), source_sha256=digest(Path(__file__)),
             fid_implementation_sha256=digest(Path(__file__).with_name('selector_rank_audit.py')),
             scope='Retrospective three-arm replay. All proposals are previously generated 1024px native quantized images. '
                   'Uniform scores three configurations on 128 matched prompts each. Race scores all three on 64 and '
                   'extends two to 160. Keep-baseline always retains original SVD32. Guarded racing prunes only when the '
                   'early worst-minus-second difference exceeds 2.365 paired delete-group SE. The opposite fold of 2499 prompts '
                   'sets the evaluation target and never enters a decision. Repeated draws overlap; published endpoints were known.'))
    print(model,summary,flush=True)


if __name__=='__main__':
    for model in METHODS:
        run(model)
