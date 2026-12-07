"""Compare FID supervisors by the held-out FID regret of their selected physical checkpoints."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.linalg import svdvals

from benchmark_paired_objectives import BUDGETS, METHODS, PairedKID, SEED, split_rows
from compare_flux_supervisors import AUDIT, DATA, read, read_feature
from paired_size_fid import extrapolate, half_splits
from radius_fid_supervisor import HIST, components, decompose
from reference_bank_fid import FixedRealBank
from search_fid_features import ROOT, digest, fid_terms
from search_flux_gains import save
from selector_controls import EXTRA, OUT, load_manifest


class OnQuery:
    def __init__(self,x,r,rr):
        self.xx=x@x.T
        self.xr=x@r.T
        self.rr=rr

    def __call__(self,ix):
        pos=np.ix_(ix,ix)
        xx,xr,rr=self.xx[pos],self.xr[pos],self.rr[pos]
        n=len(ix)
        mean=float(xx.mean()+rr.mean()-2*xr.mean())
        gx=float((xx.trace()-n*xx.mean())/(n-1))
        gr=float((rr.trace()-n*rr.mean())/(n-1))
        cross=xr-xr.mean(0)-xr.mean(1,keepdims=True)+xr.mean()
        root=float(svdvals(cross,check_finite=False).sum()/(n-1))
        return components(dict(fid=mean+gx+gr-2*root,mean_squared_distance=mean,
            generated_trace=gx,reference_trace=gr,cross_root_trace=root))


def source(key,rows):
    file=AUDIT/(key+'.json')
    if not file.exists():
        file=OUT/(key+'.json')
    receipt=read(file)
    mat,_=read_feature(ROOT/receipt['cache'],rows,receipt['sha256'],
                       dict(**receipt['source'],manifest_sha256=digest(DATA/'test5000.json')))
    return mat,receipt['sha256']


def run(model):
    rows=load_manifest(DATA/'test5000.json')
    info=read(HIST/'summary.json')
    if digest(DATA/'test5000.json')!=info['manifest_sha256']:
        raise ValueError('Historical manifest changed')
    i3,baseline=METHODS[model]
    names=[baseline,i3,*EXTRA[model]]
    archive={}
    matrix={}
    r,archive['reference']=source('mjhq',rows)
    for key in names:
        matrix[key],archive[key]=source(model+'_'+key,rows)
    all_draws=[]
    targets=[]
    metrics=['FID','radius','fixed_real_FID','fixed_real_radius','KID','sample_size']
    for fold,(anchor,query,test) in enumerate(split_rows(rows)):
        roles={k:hashlib.sha256('\n'.join(rows[i]['id'] for i in ix).encode()).hexdigest()
               for k,ix in [('anchor',anchor),('query',query),('test',test)]}
        if roles!=info['split_ids_sha256'][fold]:
            raise ValueError('Historical folds differ')
        target={k:fid_terms(matrix[k][test],r[test])['fid'] for k in names}
        target_delta=target[i3]-target[baseline]
        if abs(target_delta-info['models'][model]['folds'][fold]['target']['full']['difference'])>1.e-6:
            raise ValueError('Independent historical I3 differential disagrees')
        targets.append(target)
        rq,ra=r[query].astype(np.float64),r[anchor].astype(np.float64)
        rr=rq@rq.T
        bq,ba=matrix[baseline][query].astype(np.float64),matrix[baseline][anchor].astype(np.float64)
        rho=components(fid_terms(ba,ra))['rho']
        standard, fixed, kid = {},{},{}
        for k in names:
            x=matrix[k][query].astype(np.float64)
            standard[k]=OnQuery(x,rq,rr)
            fixed[k]=FixedRealBank(x,ra)
            kid[k]=PairedKID(x,bq,ba,ra)
            direct=fid_terms(x[:23],rq[:23])
            if abs(standard[k](np.arange(23))['fid']-direct['fid'])>1.e-7:
                raise ValueError('Query-Gram and direct FID differ')
        rng=np.random.default_rng(SEED+fold+100)
        part_rng=np.random.default_rng(SEED+fold+432)
        for rep in range(info['repetitions']):
            sample=rng.choice(len(query),max(BUDGETS),replace=False)
            for n in BUDGETS:
                ix=sample[:n]
                half=half_splits(ix,part_rng)
                query_scores={k:standard[k](ix) for k in names}
                fixed_scores={k:components(fixed[k].terms(ix)) for k in names}
                smaller={k:np.mean([standard[k](h)['fid'] for h in half]) for k in names}
                estimates={}
                for k in names:
                    raw=decompose(query_scores[baseline],query_scores[k],rho)
                    larger=decompose(fixed_scores[baseline],fixed_scores[k],rho)
                    estimates[k]=dict(FID=raw['delta_fid'],radius=raw['corrected_delta'],
                       fixed_real_FID=larger['delta_fid'],fixed_real_radius=larger['corrected_delta'],
                       KID=float(kid[k](ix)),sample_size=extrapolate(raw['delta_fid'],
                           [smaller[k]-smaller[baseline]],n,len(test)))
                all_draws.append(dict(fold=fold,rep=rep,n=n,estimates=estimates))
    summary={}
    for cohort in [names[:-1],names]:
        label='native' if len(cohort)==3 else 'including_BF16'
        summary[label]={}
        for n in BUDGETS:
            entries=[s for s in all_draws if s['n']==n]
            at_n={}
            for metric in metrics+['keep_SVD']:
                correct,regret,choice=[],[],[]
                for s in entries:
                    scores=targets[s['fold']]
                    picked=baseline if metric=='keep_SVD' else min(cohort,key=lambda k:s['estimates'][k][metric])
                    best=min(scores[k] for k in cohort)
                    correct.append(scores[picked]==best)
                    regret.append(scores[picked]-best)
                    choice.append(picked)
                at_n[metric]=dict(best_fraction=float(np.mean(correct)),mean_heldout_regret=float(np.mean(regret)),
                                  choices={k:choice.count(k) for k in cohort})
            summary[label][n]=at_n
    save(OUT/(model+'_rank.json'),dict(model=model,archive_sha256=archive,source_sha256=digest(Path(__file__)),
         parent_summary_sha256=digest(HIST/'summary.json'),fold_targets=targets,summary=summary,draws=all_draws,
         method='All selectors see the same generated query features. Anchor-based selectors also use 1499 '
                'baseline/real pairs. Targets are opposite folds of 2499 prompts. First-listed SVD wins exact ties.',
         interpretation='Previously published benchmark; models share prompts. Repeated subsets overlap. '
                        'Rank-zero/official native and BF16 expand the physical interventions beyond I3. '
                        'BF16 only enters the separately labeled quality-only selection comparison.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=tuple(EXTRA))
    run(parser.parse_args().model)
