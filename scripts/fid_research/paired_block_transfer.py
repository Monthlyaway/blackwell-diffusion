"""Paired conditional-moment block FID on historical SANA and FLUX selector folds."""
import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import inspect
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atomic_metadata import atomic_write_text
from block_gaussian_fid import BlockFID, pooled_basis
import selector_block_fid as archived
from search_gains import record
from search_fid_features import fid_terms

ROOT, digest, read = archived.ROOT, archived.digest, archived.read
OUT=ROOT/'results/reports/paired_block_transfer128'
WIDTH=16
N=128
REPS=64
MODELS=('sana','flux')
METHODS=('raw_fid','raw_block','conditional_block')


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def idhash(rows,ix):
    return sha256('\n'.join(rows[i]['id'] for i in ix).encode()).hexdigest()


def register():
    rows=archived.load_manifest(archived.DATA/'test5000.json')
    folds=archived.split_rows(rows)
    sources=[Path(archived.__file__),Path(inspect.getsourcefile(BlockFID)),Path(inspect.getsourcefile(archived.source)),
             Path(inspect.getsourcefile(archived.split_rows)),archived.DATA/'test5000.json',archived.HIST/'summary.json']
    sources+=sum(([archived.OUT/(m+'_rank.json'),ROOT/'results/reports/block_fid128'/(m+'.json')] for m in MODELS),[])
    names={m:[archived.METHODS[m][1],archived.METHODS[m][0],*archived.EXTRA[m][:-1]] for m in MODELS}
    draws=[]
    for f,(a,q,t) in enumerate(folds):
        require((len(a),len(q),len(t))==(1499,1000,2499) and not (set(a)&set(q) or set(t)&(set(q)|set(a))), 'Incorrect historical partition')
        rng=np.random.default_rng(archived.SEED+f+100)
        picks=[rng.choice(len(q),max(archived.BUDGETS),replace=False)[:N] for _ in range(REPS)]
        draws.append(dict(anchor=idhash(rows,a),query=idhash(rows,q),target=idhash(rows,t),ids_sha256=[idhash(rows,q[ix]) for ix in picks]))
    spec=dict(historical_panel='Original test5000.json archive used in selector_block_fid; only the named historical feature sources are eligible.',
              models=names,folds=draws,width=WIDTH,n=N,repetitions=REPS,methods=list(METHODS),
              basis='Pooled incumbent and real within-source PCA from the 1499-row anchor, descending sign-normalized, all 2048 dimensions in consecutive width16 blocks. The independent real anchor supplies the real moments.',
              transfer='At the 128 paired query rows center X and Y within each block. M=(Xc.T Xc)^-1, B=M Xc.T Yc, E=Yc-Xc B, R=E.T E/(128-1-16). Predict mu=ybar+(mu0−xbar)B and C=B.T C0 B+(1−tr(C0 M))R from baseline anchor moments mu0,C0. Exact identity uses the empirical baseline anchor moments.',
              scores='Sum blockwise Gaussian Frechet squared distances. Raw FID uses the matched query reference. Raw block FID uses empirical query candidate moments and the same independent anchor real moments. Tie order incumbent, variant, other native.',
              failure='SVD rank cutoff eps*max(n,k)*largest singular value. Record rank, affected block IDs, coefficient and minimum eigenvalue. If any queried block is rank deficient, has nonpositive residual coefficient, or projected covariance is non-PSD beyond 128*eps*k*max(abs(eigenvalues),tiny), close that conditional decision at incumbent. Clip only negative roundoff eigenvalues within the stated tolerance and report them.',
              evaluation='Seal all choices, scores and query moment predictions for BOTH models before computing target scores or errors. Compare against standard empirical full-2048D FID on each opposite 2499 rows. Reproduce archived raw FID and all raw block draws. Record paired per-draw regret, fraction best and per-fold differences. Average the Frobenius error of the predicted block-diagonal candidate-minus-incumbent covariance change and L2 error of the corresponding mean change against held-out moments. No cross-block covariances in that error. Repeated overlapping query draws are descriptive.',
              gate='Propose a separate frozen validation only if mean conditional regret is strictly less than both raw methods separately in both models and no conditional draw closed.',
              sources={str(p.resolve().relative_to(ROOT)):digest(p) for p in sources})
    record(OUT/'protocol.json',spec,immutable=True)
    return rows,folds,spec


def array_hash(x):
    return sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def moments(x):
    mean=x.mean(1)
    xc=x-mean[:,None,:]
    return mean,xc.transpose(0,2,1)@xc/(x.shape[1]-1)


def root_psd(a):
    a=(a+a.transpose(0,2,1))*.5
    w,v=np.linalg.eigh(a)
    scale=np.maximum(abs(w).max(1),np.finfo(float).tiny)
    tol=128*np.finfo(float).eps*a.shape[1]*scale
    bad=np.flatnonzero(w[:,0] < -tol)
    if len(bad):
        raise InvalidBlocks(dict(cause='non_positive_semidefinite',blocks=bad.tolist(),min_eigenvalue=float(w.min()),
                                 min_eigenvalue_by_block=w[bad,0].tolist(),tolerance=tol[bad].tolist()))
    return (v*np.sqrt(np.maximum(w,0.))[:,None,:])@v.transpose(0,2,1),dict(min_eigenvalue=float(w.min()),roundoff_clips=int((w<0.).sum()))


class InvalidBlocks(ValueError):
    def __init__(self, details):
        super().__init__(str(details))
        self.details=details


def prepare_transfer(x,anchor):
    x=np.asarray(x,dtype=np.float64)
    require(x.ndim==3 and x.shape[1]>x.shape[2]+1 and np.isfinite(x).all(),'Require multiple centered residual degrees of freedom')
    mu,cov=anchor
    k,n,p=x.shape
    require(mu.shape==(k,p) and cov.shape==(k,p,p),'Wrong incumbent anchor moments')
    bar=x.mean(1)
    centered=x-bar[:,None,:]
    u,s,vh=np.linalg.svd(centered,full_matrices=False)
    ranks=(s>np.finfo(float).eps*max(n,p)*s[:,:1]).sum(1)
    bad=np.flatnonzero(ranks!=p)
    if len(bad):
        raise InvalidBlocks(dict(cause='rank',blocks=bad.tolist(),rank=ranks[bad].tolist(),min_rank=int(ranks.min())))
    vi=vh.transpose(0,2,1)/s[:,None,:]
    inv=vi@vi.transpose(0,2,1)
    coeff=1.-np.einsum('bij,bji->b',cov,inv)
    bad=np.flatnonzero((coeff<=0)|~np.isfinite(coeff))
    if len(bad):
        raise InvalidBlocks(dict(cause='coefficient',blocks=bad.tolist(),coefficient=coeff[bad].tolist(),minimum=float(coeff.min())))
    return dict(x=x,bar=bar,xc=centered,inverse=vi@u.transpose(0,2,1),coefficient=coeff,anchor=anchor,
                diagnostic=dict(min_rank=int(ranks.min()),max_rank=int(ranks.max()),min_residual_coefficient=float(coeff.min()),
                                max_residual_coefficient=float(coeff.max()),worst_design_condition=float((s[:,0]/s[:,-1]).max())))


def transfer(y,fit):
    y=np.asarray(y,dtype=np.float64)
    require(y.shape==fit['x'].shape and np.isfinite(y).all(),'Misaligned candidate feature blocks')
    mu0,c0=fit['anchor']
    if np.array_equal(y,fit['x']):
        return mu0.copy(),c0.copy()
    n,k=y.shape[1:]
    ybar=y.mean(1)
    yc=y-ybar[:,None,:]
    b=fit['inverse']@yc
    e=yc-fit['xc']@b
    residual=e.transpose(0,2,1)@e/(n-1-k)
    mean=ybar+np.einsum('bi,bij->bj',mu0-fit['bar'],b)
    cov=b.transpose(0,2,1)@c0@b+fit['coefficient'][:,None,None]*residual
    cov=(cov+cov.transpose(0,2,1))*.5
    unchanged=np.all(y==fit['x'],axis=(1,2))
    mean[unchanged]=mu0[unchanged]
    cov[unchanged]=c0[unchanged]
    return mean,cov


def frechet(mean,cov,metric):
    root,diagnostic=root_psd(cov)
    # The nuclear norm of C^(1/2) R^(1/2) avoids spuriously positive square roots for singular products.
    overlap=np.linalg.svd(root@metric.root,compute_uv=False).sum()
    value=float(np.vdot(mean,mean)+np.trace(cov,axis1=1,axis2=2).sum()+metric.real_trace-2*overlap)
    require(np.isfinite(value) and value>=-1e-8,'Invalid blockwise Fréchet distance')
    return value,diagnostic


def inputs(model,rows,spec):
    names=spec['models'][model]
    real,h=archived.source('mjhq',rows)
    data={}
    proof={'reference':h}
    for name in names:
        data[name],proof[name]=archived.source(model+'_'+name,rows)
    require(all(x.shape==(len(rows),2048) and np.isfinite(x).all() for x in [*data.values(),real]),'Wrong historical feature bank')
    return names,real,data,proof


def blind(model,rows,folds,spec):
    names,real,data,sources=inputs(model,rows,spec)
    baseline=names[0]
    decisions=[]
    cache=[]
    for f,(a,q,_) in enumerate(folds):
        basis=pooled_basis(data[baseline][a],real[a])
        metric=BlockFID(basis,real[a],WIDTH)
        m0=moments(metric._blocks(metric.project(data[baseline][a])))
        z={k:metric.project(v[q]) for k,v in data.items()}
        rng=np.random.default_rng(archived.SEED+f+100)
        anchor_score,_=frechet(*m0,metric)
        summaries=[]
        query_real=real[q].astype(np.float64)
        rr=query_real@query_real.T
        from selector_rank_audit import OnQuery
        full={k:OnQuery(v[q].astype(np.float64),query_real,rr) for k,v in data.items()}
        for rep in range(REPS):
            ix=rng.choice(len(q),max(archived.BUDGETS),replace=False)[:N]
            ids=idhash(rows,q[ix])
            require(ids==spec['folds'][f]['ids_sha256'][rep],'Different historical query draw')
            blocks={k:metric._blocks(v[ix]) for k,v in z.items()}
            raw_m={k:moments(v) for k,v in blocks.items()}
            raw_scores={k:metric.score_projected(v[ix]) for k,v in z.items()}
            raw_full={k:e(ix)['fid'] for k,e in full.items()}
            scores=dict(raw_fid=raw_full,raw_block=raw_scores)
            trans_m={}
            issue=None
            diag={}
            try:
                fit=prepare_transfer(blocks[baseline],m0)
                diag=fit['diagnostic'].copy()
                score={}
                minev=[]
                clips=0
                for k,v in blocks.items():
                    trans_m[k]=transfer(v,fit)
                    score[k],psd=frechet(*trans_m[k],metric)
                    minev.append(psd['min_eigenvalue'])
                    clips+=psd['roundoff_clips']
                require(all(np.array_equal(x,y) for x,y in zip(trans_m[baseline],m0,strict=True)) and score[baseline]==anchor_score,
                        'Identity candidate did not preserve exact anchor moments')
                diag.update(min_covariance_eigenvalue=min(minev),roundoff_eigenvalue_clips=clips)
                scores['conditional_block']=score
            except InvalidBlocks as exc:
                issue=exc.details
                trans_m={}
            picks={m:min(names,key=v.get) for m,v in scores.items()}
            if issue is not None:
                picks['conditional_block']=baseline
            def diff(m):
                return {k:(m[k][0]-m[baseline][0],m[k][1]-m[baseline][1]) for k in names[1:]}
            delta={'raw_block':diff(raw_m)}
            if trans_m:
                delta['conditional_block']=diff(trans_m)
            hashes={m:{k:[array_hash(t) for t in pair] for k,pair in choices.items()} for m,choices in delta.items()}
            summaries.append(dict(fold=f,rep=rep,rows_sha256=ids,scores=scores,choices=picks,diagnostics=diag,closed=issue,moment_delta_sha256=hashes))
            cache.append(delta)
        decisions.append(dict(fold=f,anchor_sha256=spec['folds'][f]['anchor'],basis_sha256=array_hash(basis),
                              anchor_score=anchor_score,draws=summaries))
        print('sealed fold computations',model,f,flush=True)
    return dict(model=model,names=names,sources=sources,protocol_sha256=digest(OUT/'protocol.json'),
                code_sha256=digest(Path(__file__).resolve()),folds=decisions),cache


def summarize(scores):
    return {m:dict(mean_regret=float(np.mean([s['regret'][m] for s in scores])),best_fraction=float(np.mean([s['choices'][m]==s['best'] for s in scores])),
                   choices=dict(Counter(s['choices'][m] for s in scores))) for m in METHODS}


def summarize_errors(records,names):
    result={}
    for k in names[1:]:
        result[k]={}
        for method in ('raw_block','conditional_block'):
            entries=[r['moment_error'][method][k] for r in records if method in r['moment_error']]
            result[k][method]=dict(count=len(entries),mean_l2=float(np.mean([v['mean_l2'] for v in entries])) if entries else None,
                                   covariance_frobenius=float(np.mean([v['covariance_frobenius'] for v in entries])) if entries else None)
    return result


def evaluate(model,rows,folds,spec,blind_result,cache):
    names,real,data,sources=inputs(model,rows,spec)
    require(blind_result['sources']==sources,'Feature banks changed after locking both models')
    baseline=names[0]
    old=read(ROOT/'results/reports/block_fid128'/(model+'.json'))
    rank=read(archived.OUT/(model+'_rank.json'))
    require(old['source_audit_sha256']==digest(archived.OUT/(model+'_rank.json')) and
            old['source_sha256']==digest(Path(archived.__file__)) and old['math_sha256']==digest(Path(inspect.getsourcefile(BlockFID)))
            and all(old['feature_sha256'][k]==h==rank['archive_sha256'][k] for k,h in sources.items()),'Archived source hashes differ')
    stored={(r['fold'],r['rep']):r for r in old['draws']}
    raw={(r['fold'],r['rep']):r for r in rank['draws'] if r['n']==N}
    results=[]
    for f,(anchor,_,test) in enumerate(folds):
        data_fold=blind_result['folds'][f]
        basis=pooled_basis(data[baseline][anchor],real[anchor])
        metric=BlockFID(basis,real[anchor],WIDTH)
        require(array_hash(basis)==data_fold['basis_sha256'],'PCA basis changed after query freeze')
        hashes=old['anchors'][f]['split_sha256']
        require(all(hashes[k]==spec['folds'][f][v] for k,v in [('anchor','anchor'),('query','query'),('test','target')]),'Wrong archived fold')
        target={k:fid_terms(data[k][test],real[test])['fid'] for k in names}
        require(all(np.isclose(target[k],old['fold_targets'][f][k],rtol=1.e-9,atol=1.e-6) for k in names),'Independent historical full FID targets differ')
        truth={k:moments(metric._blocks(metric.project(data[k][test]))) for k in names}
        best=min(names,key=target.get)
        draws=[]
        worst_raw=worst_block=0.
        for r in data_fold['draws']:
            idx=f,r['rep']
            ref=stored[idx]
            require(r['rows_sha256']==ref['ids_sha256'] and all(r['choices'][k]==ref['choices'][m] for k,m in
                    [('raw_block','block_FID'),('raw_fid','FID')]),'Existing query draw or measured baseline winner changed')
            worst_block=max(worst_block,max(abs(v-ref['block_scores'][k]) for k,v in r['scores']['raw_block'].items()))
            rf=r['scores']['raw_fid']
            worst_raw=max(worst_raw,max(abs(rf[k]-rf[baseline]-raw[idx]['estimates'][k]['FID']) for k in names))
            deltas=cache[f*REPS+r['rep']]
            errors={}
            for method,d in deltas.items():
                errors[method]={}
                for k,(mu,cov) in d.items():
                    require([array_hash(mu),array_hash(cov)]==r['moment_delta_sha256'][method][k],'Changed sealed moment prediction')
                    mt,ct=truth[k][0]-truth[baseline][0],truth[k][1]-truth[baseline][1]
                    errors[method][k]=dict(mean_l2=float(np.linalg.norm(mu-mt)),covariance_frobenius=float(np.linalg.norm(cov-ct)))
            draws.append(dict(fold=f,rep=r['rep'],best=best,choices=r['choices'],regret={m:target[k]-target[best] for m,k in r['choices'].items()},moment_error=errors))
        require(worst_block<1e-6 and worst_raw<1e-7,'Existing raw block or raw full query score failed to reproduce')
        results.append(dict(fold=f,target=target,best=best,summary=summarize(draws),moment_errors=summarize_errors(draws,names),
                            target_delta_norms={k:dict(mean_l2=float(np.linalg.norm(truth[k][0]-truth[baseline][0])),
                                covariance_frobenius=float(np.linalg.norm(truth[k][1]-truth[baseline][1]))) for k in names[1:]},
                            archive_basis_sha_matches=(old['anchors'][f]['basis_sha256']==array_hash(basis)),
                            worst_raw_delta_reproduction_error=worst_raw,worst_raw_block_reproduction_error=worst_block,draws=draws))
        print('verified historical held-out',model,f,flush=True)
    all_draws=[r for part in results for r in part['draws']]
    summary=summarize(all_draws)
    closed=sum(r['closed'] is not None for part in blind_result['folds'] for r in part['draws'])
    valid=[r['diagnostics'] for part in blind_result['folds'] for r in part['draws'] if r['closed'] is None]
    return dict(names=names,folds=results,summary=summary,moment_errors=summarize_errors(all_draws,names),
                closed_draws=closed,min_rank=min(z['min_rank'] for z in valid) if valid else None,
                min_residual_coefficient=min(z['min_residual_coefficient'] for z in valid) if valid else None,
                min_covariance_eigenvalue=min(z['min_covariance_eigenvalue'] for z in valid) if valid else None,
                numeric_psd_clips=sum(z['roundoff_eigenvalue_clips'] for z in valid),better_than_both=(not closed and
                summary['conditional_block']['mean_regret']<min(summary[k]['mean_regret'] for k in METHODS[:2])))


def report(res):
    lines=['# 历史低预算配对条件矩 FID 监督实验','',
           '每个候选仅使用相同的 128 条查询提示词。条件矩法在 128 个 16 维 PCA 块中拟合候选对原生 SVD32 基线的线性变化，'
           '用 1,499 条基线与真实图像锚点估计总体矩。每模型两折、每折 64 个重叠抽样。下表的遗憾值为所选配置在相反 2,499 条提示词上的标准 FID 减去三项候选中的最低标准 FID，越低越好。',
           '', '| 模型与折 | 原始 FID 平均遗憾 / 选择最佳占比 | 原始块 FID | 配对条件矩块 FID | 配对法减原始 FID 遗憾 | 配对法减原始块 FID 遗憾 |',
           '|---|---:|---:|---:|---:|---:|']
    for model in MODELS:
        row=res['models'][model]
        for lab,m in [(str(z['fold']),z['summary']) for z in row['folds']]+[('两折',row['summary'])]:
            cells=[f"{m[k]['mean_regret']:.5f} / {m[k]['best_fraction']:.1%}" for k in METHODS]
            ds=[m['conditional_block']['mean_regret']-m[k]['mean_regret'] for k in METHODS[:2]]
            lines.append(f"| {model} · {lab} | "+' | '.join(cells)+f' | {ds[0]:+.5f} | {ds[1]:+.5f} |')
    lines.extend(['','## 候选相对基线的矩误差','','以下与独立 2,499 行的实测候选差分比较。协方差采用所有对角块拼成的 Frobenius 范数，均值采用全部 2,048 维的 L2 范数。表中为 128 个查询抽样的平均误差。',
                  '','| 模型与候选 | 原始块协方差误差 | 配对块协方差误差 | 原始均值误差 | 配对均值误差 |','|---|---:|---:|---:|---:|'])
    for model in MODELS:
        r=res['models'][model]
        for name,d in r['moment_errors'].items():
            a,b=d['raw_block'],d['conditional_block']
            def fmt(x): return f'{x:.5f}' if x is not None else '未估计'
            lines.append(f"| {model} · {name} | {fmt(a['covariance_frobenius'])} | {fmt(b['covariance_frobenius'])} | {fmt(a['mean_l2'])} | {fmt(b['mean_l2'])} |")
    lines.extend(['','## 诊断与结论',''])
    for model in MODELS:
        s=res['models'][model]
        lines.append(f"- {model} 最小查询设计秩 {s['min_rank']}/16，最小残差系数 {s['min_residual_coefficient']}，"
                     f"关闭 {s['closed_draws']}/128 个抽样，负特征值数值舍入 {s['numeric_psd_clips']} 次。")
    lines.extend(['','公式假设基线到候选的块内线性关系和同方差残差。分块舍弃块间协方差，历史折交叉使用相同数据，两折内的重复抽样重叠。'
                  '这四个已知折上的平均遗憾只描述回溯优化选择；研究没有新增原生部署或读取统一终评数据。','',
                  ('配对法在两个模型上均同时低于原始 FID 与原始块 FID 的平均遗憾，达到冻结标准。可以在更新且独立测量的数据上另行验证本配方。'
                   if res['criterion_met'] else '配对法未达到预先冻结的双模型遗憾改善标准。'),
                  '', '[冻结方案](protocol.json) · [锁定的查询选择](blind.json) · [逐抽样误差与结果](result.json)',''])
    atomic_write_text(OUT/'report.md','\n'.join(lines))


def main(stage):
    rows,folds,spec=register()
    if stage=='prepare':
        return
    locked={}
    memory={}
    for model in MODELS:
        locked[model],memory[model]=blind(model,rows,folds,spec)
        record(OUT/(model+'_blind.json'),locked[model],immutable=True)
    seal=dict(protocol_sha256=digest(OUT/'protocol.json'),code_sha256=digest(Path(__file__).resolve()),
              decisions={m:digest(OUT/(m+'_blind.json')) for m in MODELS})
    record(OUT/'blind.json',seal,immutable=True)
    result={m:evaluate(m,rows,folds,spec,locked[m],memory[m]) for m in MODELS}
    output=dict(blind_sha256=digest(OUT/'blind.json'),models=result,criterion_met=all(r['better_than_both'] for r in result.values()))
    record(OUT/'result.json',output,immutable=True)
    report(output)
    print('Historical evaluation complete', {m:r['summary'] for m,r in result.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','run'))
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args.stage)
