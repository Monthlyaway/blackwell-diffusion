"""Audit pooled-PCA width-16 Gaussian FID on archived SANA and FLUX native configurations."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from block_gaussian_fid import BlockFID, pooled_basis
from selector_rank_audit import BUDGETS, DATA, EXTRA, HIST, METHODS, OUT, SEED, ROOT, digest, load_manifest, read, source, split_rows
from search_flux_gains import save
from search_fid_features import fid_terms


def run(model):
    rows = load_manifest(DATA/'test5000.json')
    history = read(HIST/'summary.json')
    cert = OUT/(model+'_rank.json')
    old = read(cert)
    if (old['parent_summary_sha256']!=digest(HIST/'summary.json') or
            old['source_sha256']!=digest(Path(__file__).with_name('selector_rank_audit.py')) or
            history['manifest_sha256']!=digest(DATA/'test5000.json') or history['repetitions']!=64):
        raise ValueError('Historical audit identity changed')
    variant,baseline = METHODS[model]
    names = [baseline,variant,*EXTRA[model][:-1]]
    if len(names)!=3 or EXTRA[model][-1]!='bf16':
        raise ValueError('Invalid native comparison set')
    real,sha = source('mjhq',rows)
    if sha!=old['archive_sha256']['reference']:
        raise ValueError('Historical real feature bank changed')
    banks = {}
    for name in names:
        banks[name],sha = source(model+'_'+name,rows)
        if sha!=old['archive_sha256'][name]:
            raise ValueError('Historical generated feature bank changed')
    prior = {(a['fold'],a['rep']):a for a in old['draws'] if a['n']==128}
    draws, anchors = [],[]
    for fold,(anchor,query,test) in enumerate(split_rows(rows)):
        hashes = {k:hashlib.sha256('\n'.join(rows[i]['id'] for i in ix).encode()).hexdigest()
                  for k,ix in [('anchor',anchor),('query',query),('test',test)]}
        if hashes!=history['split_ids_sha256'][fold] or (len(anchor),len(test))!=(1499,2499):
            raise ValueError('Historical fold changed')
        basis = pooled_basis(banks[baseline][anchor],real[anchor])
        metric = BlockFID(basis,real[anchor],16)
        projected = {k:metric.project(x[query]) for k,x in banks.items()}
        anchors.append(dict(fold=fold,split_sha256=hashes,basis_sha256=hashlib.sha256(np.ascontiguousarray(basis)).hexdigest()))
        target = old['fold_targets'][fold]
        best = min(names,key=target.get)
        rng = np.random.default_rng(SEED+fold+100)
        for rep in range(64):
            ix = rng.choice(len(query),max(BUDGETS),replace=False)[:128]
            historical = prior[fold,rep]['estimates']
            if rep in (0,63):
                panel = query[ix]
                bfid = fid_terms(banks[baseline][panel],real[panel])['fid']
                for name in names:
                    delta = fid_terms(banks[name][panel],real[panel])['fid']-bfid
                    if abs(delta-historical[name]['FID'])>1e-7:
                        raise ValueError('Reconstructed samples differ from archived draw')
            scores = {k:metric.score_projected(z[ix]) for k,z in projected.items()}
            picks = {k:min(names,key=lambda j:historical[j][k]) for k in ('FID','fixed_real_FID','KID')}
            picks.update(block_FID=min(names,key=scores.get),keep_SVD=baseline)
            draws.append(dict(fold=fold,rep=rep,ids_sha256=hashlib.sha256('\n'.join(rows[query[i]]['id'] for i in ix).encode()).hexdigest(),
                block_scores=scores,choices=picks,best=best,regret={k:target[v]-target[best] for k,v in picks.items()}))
    stats = {}
    for m in draws[0]['choices']:
        stats[m] = dict(best_fraction=float(np.mean([s['choices'][m]==s['best'] for s in draws])),
                        mean_heldout_regret=float(np.mean([s['regret'][m] for s in draws])),
                        choices={k:sum(s['choices'][m]==k for s in draws) for k in names})
        if m!='block_FID' and stats[m] != old['summary']['native']['128'][m]:
            raise ValueError(f'Archived {m} choices/regret inconsistent with reconstructed draws')
    output = ROOT/'results/reports/block_fid128'/(model+'.json')
    save(output,dict(model=model,source_audit_sha256=digest(cert),source_sha256=digest(Path(__file__)),
         math_sha256=digest(Path(__file__).with_name('block_gaussian_fid.py')),feature_sha256=old['archive_sha256'],
         fold_targets=[{k:t[k] for k in names} for t in old['fold_targets']],anchors=anchors,statistics=stats,draws=draws,
         design='Three native configurations, 128 generated features each. Fit the pooled baseline/real within-source PCA '
                'and real block covariance only on the 1499 anchor rows. Keep all 2048 dimensions in descending contiguous '
                'blocks of 16. Opposite 2499-row full standard FID determines regret. Sixty-four draws per fold reuse the '
                'same subsets as the historical audit and are not independent repetitions. Historical KID is anchored paired KID.'))
    print(model,stats,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=tuple(METHODS))
    run(p.parse_args().model)
