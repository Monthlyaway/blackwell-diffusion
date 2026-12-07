"""Compare paired first- and second-order image-FID supervisors on sealed decisions."""
import argparse
from collections import Counter
import csv
import fcntl
from hashlib import sha256
from pathlib import Path

import numpy as np

import paired_block_transfer as old
import benchmark_paired_objectives as influence
from selector_rank_audit import OnQuery
from second_order_transport import Transport
from search_fid_features import fid_terms
from atomic_metadata import atomic_write_text

ROOT,read,digest,record,require=old.ROOT,old.read,old.digest,old.record,old.require
OUT=ROOT/'results/reports/second_order_transport_fid_v1'
SRC=ROOT/'results/sana'
STOCK=SRC/'public_nvfp4_baseline_v1'
HEAD=SRC/'public_velocity_fd_fid_v1'
DONOR=SRC/'public_velocity_fid_v1'
METHODS=('raw','first','second')
RANK,N=64,128
CSV=ROOT/'results/reports/paired_objectives_historical5000/queries.csv'


def strata(rows):
    cats=sorted({r['category'] for r in rows})
    require(len(cats)==10 and all(sum(r['category']==c for r in rows)==40 for c in cats),'Expected balanced 400 search prompts')
    ix=[]
    for i,c in enumerate(cats):
        group=[j for j,r in enumerate(rows) if r['category']==c]
        group.sort(key=lambda j:sha256(('second-order-transport-v1/'+rows[j]['id']).encode()).digest())
        ix.extend(group[:12+(i<8)])
    return sorted(ix)


def register():
    design=read(old.OUT/'protocol.json')
    rows=old.archived.load_manifest(old.archived.DATA/'test5000.json')
    folds=old.archived.split_rows(rows)
    for f,(a,q,t) in enumerate(folds):
        require((len(a),len(q),len(t))==(1499,1000,2499)
            and [old.idhash(rows,v) for v in (a,q,t)]==[design['folds'][f][k] for k in ('anchor','query','target')],'Different historical split')
    static=read(HEAD/'protocol.json')
    panels=static['panels']
    search,confirm,anchor=[read(ROOT/panels[k]['manifest']) for k in ['search','confirm','previous_public_confirm400']]
    for k,p in ((k,panels[k]) for k in ['search','confirm','previous_public_confirm400']):
        require(digest(ROOT/p['manifest'])==p['manifest_sha256'],'Changed prospective '+k+' manifest')
    ids=[{r['id'] for r in pop} for pop in (search,confirm,anchor)]
    require(all(len(v)==400 for v in ids) and sum(map(len,ids))==len(set.union(*ids)),'Prospective cohorts overlap')
    refs=[{digest(Path(r['reference_image'])) for r in pop} for pop in (search,confirm,anchor)]
    require(all(len(v)==400 for v in refs) and sum(map(len,refs))==len(set.union(*refs)),'Prospective MJHQ images overlap')
    ix=strata(search)
    paths=[old.OUT/'protocol.json',Path(influence.__file__),Path(old.__file__),Path(old.archived.__file__),
           Path(__file__).with_name('selector_rank_audit.py'),CSV,old.archived.DATA/'test5000.json']
    prospect=dict(arms=['stock','static','moment'],anchor_manifest=panels['previous_public_confirm400']['manifest'],
        anchor_protocol_sha256=digest(STOCK/'protocol.json'),anchor_completion_sha256=digest(STOCK/'completion.json'),
        anchor_verified_sha256=digest(STOCK/'verified.sha256'),head_protocol_sha256=digest(HEAD/'protocol.json'),
        donor_protocol_sha256=digest(DONOR/'protocol.json'),panels={k:panels[k]['manifest_sha256'] for k in ('search','confirm','previous_public_confirm400')},
        query_subset_ids=[search[i]['id'] for i in ix], counts=dict(Counter(search[i]['category'] for i in ix)),
        search='Use the same 128 category-stratified rows in each search realization. Take 13 per alphabetic category for first eight categories, 12 in remaining two, sorted within category by SHA256(second-order-transport-v1/ + ID). For each selector minimize the arithmetic mean of its signed deltas across runs, first-listed tie order. Stock and static share a process within each donor realization; moment has its own process. No pooling of repeated prompts.',
        target='Freeze all three choices before reading the new three-arm static-head confirmation. Independently check each score, winner regret and any native-minus-selected FID400 differences on the scheduled 400 disjoint prompts. Held-out three-arm study executes irrespective of our choices; no extra images or modified checkpoint. Internal selection already uses all 400; our matched selection uses only the 128 identified pairs.')
    spec=dict(models=design['models'],folds=design['folds'],method_order=list(METHODS),rank=RANK,n=N,repetitions=64,
        scope='Historical selector replay on the original 4998 unique prompts. Each fold has 1499 matched incumbent/reference anchors, query pool of 1000, test of 2499; 64 original overlapping query draws. Opposite-fold results have been studied historically.',
        ridge='Add (tr(C)+tr(R))/(4*d) to each covariance diagonal, d=2048. Both empirical anchor covariances use n-1. Same anchor for both transported methods.',
        first='Usual exact full-space Gaussian influence. G=I-T; T=R^0.5 (R^0.5 C R^0.5)^-0.5 R^0.5; C and R include the common archived ridge. Delta M is the raw-second-moment difference about fixed anchor mean.',
        second='Add dm^T T dm plus half sum H_ij^2/(sqrt(lambda_i)*sqrt(lambda_j)*(sqrt(lambda_i)+sqrt(lambda_j))) for the top 64 eigenvectors of R^0.5 C R^0.5 only. H is R^0.5 dM R^0.5 in that basis. Each quadratic is the sum of off-diagonal ordered query-prompt inner products divided by n(n-1), conditional on the anchor; do not clip negative estimates. Record retained fraction of ridge sandwich trace.',
        controls='Incumbent minus itself, full BF16 checkpoint as a diagnostic and reference-as-candidate. Only the three native methods enter selection. Verify archived raw scores and archived first-order I3 minus SVD for all 64 draws.',
        evaluation='Seal query predictions/choices for both models before scoring against true full 2048-D opposite-fold FID for native, BF16 and reference. Report mean regret, choice counts, best fraction and difference estimation signed bias, MAE, RMSE and sign fraction per contrast. Negative FID difference favors candidate. All model/fold comparisons descriptive. No target-tuning rank or ridge.',
        prospective=prospect,source_sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in paths})
    if not (OUT/'protocol.json').exists():
        require(not any((folder/stage).exists() for folder in (HEAD,DONOR) for stage in ('search-a','search-b','confirm')),
                'Register before new image search or confirmation starts')
    record(OUT/'protocol.json',spec,immutable=True)
    return rows,folds,design,spec


def fold_queries(anchor_b,anchor_r,base,real,data,draws,*,audit):
    metric=Transport(anchor_b,anchor_r,RANK)
    arms=list(data)
    paired={k:metric.paired(x,base) for k,x in data.items()}
    rr=real@real.T
    raw={k:OnQuery(x,real,rr) for k,x in data.items()}
    if audit:
        # Existing reference uses the mathematically equivalent incumbent-root formula.
        mb,mr,_,g,ridge,_=influence.covariance_basis(anchor_b,anchor_r)
        error=max(float(np.abs(influence.gaussian_influence(x,base,mb,mr,g)-paired[k].linear).max()) for k,x in data.items())
        require(abs(metric.ridge-ridge)<1e-10 and error<1e-7,'Actual Gaussian influence implementation disagrees')
    else:
        error=None
    rows=[]
    for ix in draws:
        scores={k:raw[k](ix)['fid'] for k in arms}
        estimates={k:paired[k](ix)|dict(raw=float(scores[k]-scores[arms[0]])) for k in arms}
        require(all(v==0. for v in estimates[arms[0]].values()),'Nonzero identity effect')
        rows.append(dict(estimates=estimates,raw_fid=scores))
    return rows,dict(ridge=float(metric.ridge),top_sandwich_trace_fraction=metric.trace_fraction,
                     actual_first_order_max_error=error)


def blind(model,rows,folds,design):
    names,real,data,proof=old.inputs(model,rows,design)
    data['bf16'],proof['bf16']=old.archived.source(model+'_bf16',rows)
    data['reference_as_candidate']=real
    output=[]
    for f,(a,q,_) in enumerate(folds):
        rng=np.random.default_rng(influence.SEED+f+100)
        draws=[rng.choice(len(q),max(influence.BUDGETS),replace=False)[:N] for _ in range(64)]
        require([old.idhash(rows,q[ix]) for ix in draws]==design['folds'][f]['ids_sha256'],'Historical row draw changed')
        pop={k:v[q].astype(np.float64) for k,v in data.items()}
        records,diag=fold_queries(data[names[0]][a].astype(np.float64),real[a].astype(np.float64),pop[names[0]],pop['reference_as_candidate'],pop,draws,audit=True)
        for rec in records:
            rec['choices']={m:min(names,key=lambda k:rec['estimates'][k][m]) for m in METHODS}
        output.append(dict(fold=f,diagnostics=diag,draws=records))
        print('Locked historical query scores',model,f,flush=True)
    return dict(eligible=names,sources=proof,folds=output)


def summarize(predicted,target,names):
    best=min(names,key=target.get)
    result={}
    for m in METHODS:
        picks=[v['choices'][m] for v in predicted]
        stats={}
        for arm in target:
            truth=target[arm]-target[names[0]]
            estimates=np.array([v['estimates'][arm][m] for v in predicted])
            diff=estimates-truth
            stats[arm]=dict(true_delta=truth,mean_delta=float(estimates.mean()),bias=float(diff.mean()),
                mae=float(abs(diff).mean()),rmse=float(np.sqrt(np.mean(diff**2))),
                sign_fraction=float(np.mean(np.sign(estimates)==np.sign(truth))))
        result[m]=dict(choices={k:picks.count(k) for k in names},best_fraction=picks.count(best)/len(picks),
            mean_regret=float(np.mean([target[k]-target[best] for k in picks])),errors=stats)
    return result


def target_eval(model,rows,folds,design,choice):
    names,real,data,source=old.inputs(model,rows,design)
    data['bf16'],source['bf16']=old.archived.source(model+'_bf16',rows)
    require(source==choice['sources'],'Different source bank after selection')
    old_rank=read(old.archived.OUT/(model+'_rank.json'))
    raw_draws={(e['fold'],e['rep']):e for e in old_rank['draws'] if e['n']==N}
    with CSV.open() as f:
        archival={(int(d['fold']),int(d['repetition'])):float(d['estimate']) for d in csv.DictReader(f)
                  if d['model']==model and int(d['q'])==N and d['metric']=='ridge_FID_influence'}
    out=[]
    for f,(_,_,test) in enumerate(folds):
        target={k:fid_terms(x[test],real[test])['fid'] for k,x in data.items()}
        require(max(abs(target[k]-old_rank['fold_targets'][f][k]) for k in target)<1e-6,'Historical target FID changed')
        target['reference_as_candidate']=fid_terms(real[test],real[test])['fid']
        require(abs(target['reference_as_candidate'])<1e-7,'Reference FID self-distance failed')
        records=choice['folds'][f]['draws']
        raw_error=max(abs(d['estimates'][k]['raw']-raw_draws[f,i]['estimates'][k]['FID']) for i,d in enumerate(records) for k in data)
        lin_error=max(abs(d['estimates'][names[1]]['first']-archival[f,i]) for i,d in enumerate(records))
        require(max(raw_error,lin_error)<1e-7,'Original raw FID or I3 influence does not reproduce')
        terms={k:{t:dict(mean=float(np.mean(v)),negative_fraction=float(np.mean(np.array(v)<0)))
                  for t in ('mean_cross','covariance_cross') for v in [[d['estimates'][k][t] for d in records]]} for k in target}
        out.append(dict(target=target,summary=summarize(records,target,names),terms=terms,
                        worst_raw_reproduction_error=raw_error,worst_archived_influence_error=lin_error))
    return out


def historical():
    rows,folds,design,spec=register()
    locked={}
    for model in old.MODELS:
        locked[model]=blind(model,rows,folds,design)
        record(OUT/(model+'_choices.json'),locked[model],immutable=True)
    seal=dict(protocol=digest(OUT/'protocol.json'),implementation=code_proof(),
              choices={m:digest(OUT/(m+'_choices.json')) for m in old.MODELS})
    record(OUT/'both_historical_choices.json',seal,immutable=True)
    results={m:target_eval(m,rows,folds,design,locked[m]) for m in old.MODELS}
    record(OUT/'results.json',dict(choices=digest(OUT/'both_historical_choices.json'),models=results),immutable=True)
    return results


def code_proof():
    return {n:digest(Path(__file__).resolve().with_name(n)) for n in ('second_order_transport_study.py','second_order_transport.py')}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('register','historical'))
    stage=cli.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if stage=='register':
            register()
        else:
            historical()
