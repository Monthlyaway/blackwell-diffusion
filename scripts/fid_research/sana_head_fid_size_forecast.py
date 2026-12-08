"""Estimate the transfer of matched-image FID differences across sample sizes on three archived SANA heads."""
import argparse
from collections import Counter
import fcntl
import inspect
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from pixart_poll_winner import store_result
from sana_budget_fid_register import DONOR, HEAD, HIST_ARMS, OUT as BUDGET, PASSES, ROOT, SEARCH, objhash, read, require, sha
from sana_budget_fid_study import historical_holdout
import second_order_transport_public as native
from selector_rank_audit import OnQuery
from verify_deployment_table import gaussian_fid

OUT = ROOT/'results/reports/sana_head_fid_size_forecast_v1'
ARMS = HIST_ARMS
SESSIONS = (*PASSES,'mean')
SIZES = (50,100,200,400)
REPS = 16
SALT = 'sana-public-three-head-size-forecast-v1'
PAIRS = [(a,b) for b,a in combinations(ARMS,2)]


def partitions(rows, rep):
    """Eight complementary 50-prompt leaves, then sibling unions of size 100, 200 and 400."""
    groups = {}
    for i,row in enumerate(rows):
        groups.setdefault(row['category'],[]).append(i)
    require(sorted(map(len,groups.values())) == [40]*10 and len({r['id'] for r in rows}) == 400, 'Wrong 10-category search population')
    strata = [sorted(groups[key],key=lambda i:sha256(f'{SALT}/{rep}/{rows[i]["id"]}'.encode()).digest()) for key in sorted(groups)]
    leaves = [[j for s in strata for j in s[5*k:5*(k+1)]] for k in range(8)]
    return {n:[sorted(sum(leaves[k:k+n//50],[])) for k in range(0,8,n//50)] for n in SIZES}


def forecast(by_size,target):
    """Unweighted least squares on the mean paired contrast at each distinct 1/n, with a free intercept."""
    sizes = np.array(sorted(by_size),dtype=np.float64)
    require(len(sizes)>=2 and sizes[0] >= 2 and (target == np.inf or target >= 2), 'Invalid sample-size fit')
    x = 1./sizes
    y = np.asarray([by_size[int(n)] for n in sizes])
    require(y.shape == (len(sizes),len(ARMS)) and np.isfinite(y).all(), 'Missing arm contrast')
    xc = x-x.mean()
    slope = xc @ y / (xc @ xc)
    return y.mean(axis=0) + (1./target-x.mean())*slope


def assess(estimated,truth):
    require(set(truth)==set(ARMS) and np.shape(estimated)==(3,) and np.isfinite(estimated).all(), 'Incomplete prediction')
    score = dict(zip(ARMS,map(float,estimated),strict=True))
    order = sorted(ARMS,key=score.__getitem__)
    actual = sorted(ARMS,key=truth.__getitem__)
    edges = {a+'_minus_'+b:dict(estimate=score[a]-score[b],measured=truth[a]-truth[b]) for a,b in PAIRS}
    for edge in edges.values():
        edge['error'] = edge['estimate']-edge['measured']
    return dict(predicted_minus_stock=score,order=order,winner=order[0],regret=truth[order[0]]-truth[actual[0]],
                observed_best=order[0]==actual[0],exact_order=order==actual,edges=edges,
                margin_mae=float(np.mean([abs(e['error']) for e in edges.values()])))


def predictions(nested,start,count,truth):
    """start and count specify a disjoint block of 50-prompt leaves to query."""
    block = {}
    for n in SIZES:
        width=n//50
        if width<=count:
            require(start%width==0 and count%width==0,'Non-nested split')
            block[n] = np.mean(nested[n][start//width:(start+count)//width],axis=0)
    largest=count*50
    if largest==400:
        sub={n:v for n,v in block.items() if n<400}
        # The max-200 fit uses all 400 prompt identities in disjoint folds at each smaller size.
        candidates={'raw400':block[400], 'ols_to400_from50_100_200':forecast(sub,400),
                    'ols_to_infinity_from50_100_200_400':forecast(block,np.inf)}
    else:
        require(largest==200,'Unexpected generation budget')
        candidates={'raw200':block[200],'ols_to400_from50_100_200':forecast(block,400),
                    'ols_to_infinity_from50_100_200':forecast(block,np.inf)}
    return {k:assess(v,truth) for k,v in candidates.items()}


def summarize(records,truth):
    methods = list(records[0])
    summary = {}
    for m in methods:
        data = [r[m] for r in records]
        mean = [np.mean([r['predicted_minus_stock'][a] for r in data]) for a in ARMS]
        counts = Counter(r['winner'] for r in data)
        summary[m] = dict(draws=len(data),choices={a:counts[a] for a in ARMS},observed_best=sum(r['observed_best'] for r in data),
                          exact_orders=sum(r['exact_order'] for r in data),mean_regret=float(np.mean([r['regret'] for r in data])),
                          mean_margin_mae=float(np.mean([r['margin_mae'] for r in data])),
                          range_margin_mae=[min(r['margin_mae'] for r in data),max(r['margin_mae'] for r in data)],
                          partition_averaged_prediction=assess(mean,truth))
    return summary


def bind(rows):
    source=read(BUDGET/'historical.json')
    head_spec=read(HEAD/'protocol.json')
    require(sha(SEARCH)==head_spec['panels']['search']['manifest_sha256'] and len(rows)==400
            and source['confirmation_sha256']==sha(HEAD/'confirmation.json') and source['protocol_sha256']==sha(BUDGET/'protocol.json')
            and source['confirm_manifest_sha256']==head_spec['panels']['confirm']['manifest_sha256'] and
            not any(v for pair in source['overlap'].values() for v in pair.values()), 'Changed disjoint panel binding')
    metadata=dict(assessment='Retrospective, after independent confirmation FID400 and prior full-panel winners were known.',
        arms=list(ARMS),physical=head_spec['physical'],protocols={k.name:sha(k/'protocol.json') for k in (HEAD,DONOR,BUDGET)},
        search_manifest_sha256=sha(SEARCH),observed_holdout_source=sha(HEAD/'confirmation.json'),prior_budget_study=sha(BUDGET/'historical.json'),
        partition_salt=SALT,repetitions=REPS,descriptive_partition_hashes=[objhash(partitions(rows,i)) for i in range(REPS)],
        groups='Hash-sort within category for each of 16 fixed partitions, 5 prompts per category within each of eight leaves. Sibling unions have 100, 200 and 400 prompts. Index both native and matched real features identically across arms, sizes and passes. Use all complementary folds within a budget.',
        fit='At each size average candidate-minus-stock paired differences across available disjoint prompt groups. Unweighted OLS fits their means vs 1/n. At the full 400-prompt budget predict independent FID400 using n=50,100,200 only. Compare actual search FID400; also compute n=infinity intercept using 50,100,200,400. At each nested 200-prompt budget fit 50,100,200 to predict independent FID400 and n=infinity vs raw200. Infinity is a separate estimand evaluated heuristically on a finite target.',
        reporting='Show each physical generation pass separately and paired arithmetic mean; same PRNG seeds, distinct native processes. Exact score ties follow stock/static/moment. Report ranking, independent confirmation FID400 regret and three-margin MAE. Report mean of per-partition metrics and ranking after averaging predictions. Overlapping partitions/pairs/passes do not establish independent replication.',
        code={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),Path(native.__file__))})
    # Bind the actual imported implementations for standalone reproducibility.
    for fn in (OnQuery,gaussian_fid,historical_holdout):
        file=Path(inspect.getfile(fn)); metadata['code'][str(file.relative_to(ROOT))]=sha(file)
    native.study.record(OUT/'protocol.json',metadata,immutable=True)


def run():
    rows=read(SEARCH)
    bind(rows)
    old=read(BUDGET/'historical.json')
    spec=read(BUDGET/'protocol.json')['design']['historical']
    hold,truth,report=historical_holdout(spec)
    require(all(abs(truth[a]-old['fids400'][a])<1e-7 for a in ARMS) and len(hold)==len(rows)==400,
            'Independent confirmation margins differ')
    choice,gate=read(HEAD/'selection.json'),read(HEAD/'both_selections.json')
    scorers,full={},{}
    checks={}
    refs=[]
    for p in PASSES:
        data,real=native.search_data(p,rows,np.arange(len(rows)),gate,choice)
        refs.append(real)
        rr=real@real.T
        scorers[p]={a:OnQuery(data[a],real,rr) for a in ARMS}
        ix=np.asarray(partitions(rows,0)[50][0])
        direct={a:abs(gaussian_fid(data[a][ix],real[ix])-scorers[p][a](ix)['fid']) for a in ARMS}
        checks[p]=max(direct.values())
        full[p]={a:scorers[p][a](np.arange(400))['fid'] for a in ARMS}
        require(max(abs(full[p][a]-choice['fids'][p][a]) for a in ARMS)<1e-7 and checks[p]<1e-7, 'Failed to reproduce actual full or subset FID')
    require(np.array_equal(*refs) and choice['sessions']==old['source_search'], 'Source passes or references changed')
    partition_results=[]
    for rep in range(REPS):
        split=partitions(rows,rep)
        matrices={}
        for p in PASSES:
            matrices[p]={}
            for n,blocks in split.items():
                raw=np.array([[full[p][a] if n==400 else scorers[p][a](ix)['fid'] for a in ARMS] for ix in blocks])
                matrices[p][n]=raw-raw[:,:1]
        matrices['mean']={n:(matrices[PASSES[0]][n]+matrices[PASSES[1]][n])*.5 for n in SIZES}
        results={}
        for p,values in matrices.items():
            results[p]=dict(size_contrasts={str(n):v.tolist() for n,v in values.items()},
                            budget400=predictions(values,0,8,truth),budget200=[predictions(values,i,4,truth) for i in (0,4)])
        partition_results.append(dict(rep=rep,partition_sha256=objhash(split),sessions=results))
    summaries={p:{'budget400':summarize([s['sessions'][p]['budget400'] for s in partition_results],truth),
                  'budget200':summarize([r for s in partition_results for r in s['sessions'][p]['budget200']],truth)} for p in SESSIONS}
    store_result(OUT/'result.json',dict(protocol_sha256=sha(OUT/'protocol.json'),processes=old['generation_processes'],
        holdout_process=report['process'],source_search=choice['sessions'],disjointness=old['overlap']['query_holdout'],
        measured_full_search=full, measured_holdout_fid400=truth,independent_subset_error=checks,new_generated_images=0,
        summary=summaries,partitions=partition_results))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('bind','run'))
    stage=parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.analysis.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if stage=='bind':
            bind(read(SEARCH))
        else:
            run()
