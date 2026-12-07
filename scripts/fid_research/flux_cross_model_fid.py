"""Use cheap measured schnell FID fluctuations to estimate matched expensive dev FID differences."""
import json
from math import floor
from pathlib import Path

import numpy as np

from atomic_metadata import atomic_write_text
import flux_direction_stability as source
from search_fid_features import ROOT, digest, fid_terms
from selector_rank_audit import OnQuery

OUT = ROOT/'results/flux_dev/cross_model_fid_v1'
FOLDS_SEED, DRAWS_SEED, DRAWS = 436007, 156109, 256
N = 32
ARMS = list(source.NAMES)
MODELS = ('schnell', 'dev')
POLICIES = ('dev', 'paired', 'dev_matched_time')


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    previous = source.OUT/'protocol.json'
    if digest(previous) != source.PROTOCOL_SHA:
        raise ValueError('Round-0 feature audit changed')
    folders = ['flux', 'flux_dev']
    timing = [ROOT/f'results/{folder}/direct_fid_gains_v1/latency.json' for folder in folders]
    seconds = [source.read(path)['measurements'][control]['baseline']['median_seconds']
               for path, control in zip(timing, ('custom','official'), strict=True)]
    raw_budget = N + 64*seconds[0]/seconds[1]
    evidence = dict(schnell=seconds[0], dev=seconds[1], matched_time_count=floor(raw_budget+.5),
                    dev_equivalent_count_unrounded=raw_budget)
    record = dict(paired_rows=128, halves=64, n=N, attempts=DRAWS, fold_seed=FOLDS_SEED, subset_seed=DRAWS_SEED,
                  parent=digest(previous), source= digest(Path(__file__)), arms=ARMS, timing=evidence,
                  inputs={str(p.relative_to(ROOT)):digest(p) for p in [*timing, Path(source.__file__)]},
                  rule='Per configuration estimate a scalar beta in the opposite 64-row fold, using covariance of dev and schnell matched delta FID32 across paired stratified draws, divided by schnell variance. On the evaluation fold subtract beta times the deviation of cheap delta FID32 from its own finite-design mean on that fold. Center the correction at zero. Ties keep unit then original four axes in registered order.',
                  evaluation='Evaluate relative FID error and winner regret for the full same-cohort FID64, then the opposite fold FID64 as a sensitivity check. The opposite target shares rows with beta fitting. Known historical FID128 endpoints, no new deployment claim. All live-render budgets count the 64 cheap images and 32 dev images per arm on a fresh evaluation pool and disclose the additional beta fitting cost separately.')
    source.freeze(OUT/'protocol.json',record)
    return record, source.read(previous)


def draws(categories, seed, larger):
    cats=np.asarray(categories)
    labels,counts=np.unique(cats,return_counts=True)
    rng=np.random.default_rng(seed+1)
    for small, others in source.category_splits(cats,DRAWS,seed):
        added=list(small)
        for _ in range(larger-len(small)):
            available=np.setdiff1d(others, added)
            current=np.array([np.count_nonzero(cats[added]==c) for c in labels])
            need=np.where(current<counts, larger*counts/len(cats)-current, -np.inf)
            ties=labels[np.isclose(need,need.max(),atol=1e-12,rtol=0)]
            cat=rng.choice(ties)
            added.append(int(rng.choice(available[cats[available]==cat])))
        yield small,np.sort(added)


def correct(train, test):
    """Each input is a (dev, schnell) tuple of paired delta-FID matrices, one column per arm."""
    y,x = train
    yp,xp = test
    x0=x-x.mean(0)
    denom=(x0*x0).sum(0)
    beta=np.divide((x0*(y-y.mean(0))).sum(0),denom,out=np.zeros(x.shape[1]),where=denom>1e-15)
    result=yp-(xp-xp.mean(0))*beta
    if not np.allclose(result.mean(0),yp.mean(0),atol=1e-12,rtol=0):
        raise ValueError('Control variate changed mean of the finite repeated-query design')
    return result,beta


def evaluate(scores, target):
    choice=np.argmin(scores,axis=1)
    regret=target[choice]-target.min()
    error=scores[:,1:]-target[None,1:]
    return dict(best_count=int(np.count_nonzero(regret==0)),mean_regret=float(regret.mean()),
                counts=np.bincount(choice,minlength=len(target)).tolist(), ma_error=float(np.abs(error).mean()),
                rms_error=float(np.sqrt((error**2).mean())), mae_by_contrast=np.abs(error).mean(0).tolist())


def main():
    protocol, previous=plan()
    data={name:source.load_inputs(name,previous) for name in MODELS}
    rows=data['dev'][2]
    if rows!=data['schnell'][2]:
        raise ValueError('Paired prompt IDs, seeds, categories and order must match')
    cats=np.array([row['category'] for row in rows])
    halves=next(source.category_splits(cats,1,FOLDS_SEED))
    n_equal=protocol['timing']['matched_time_count']
    if n_equal!=38:
        raise ValueError('Historical generation costs or equal-time comparator differ')
    assays=[]
    for f,ix in enumerate(halves):
        d=list(draws(cats[ix],DRAWS_SEED+f*17,n_equal))
        ids=[row['id'] for row in rows]
        part=dict(ids=[ids[i] for i in ix], subset_indices=[[a.tolist(),b.tolist()] for a,b in d])
        for name in MODELS:
            banks,real,_,audit=data[name]
            ref=real[ix]
            scores=[OnQuery(bank[ix],ref,ref@ref.T) for bank in banks]
            full=np.array([fid_terms(bank[ix],ref)['fid'] for bank in banks])
            generated={}
            for budget,j in [(N,0),(n_equal,1)]:
                if name=='schnell' and j:
                    continue
                raw=np.array([[score(z[j])['fid'] for score in scores] for z in d])
                direct=np.array([fid_terms(bank[ix][d[0][j]],ref[d[0][j]])['fid'] for bank in banks])
                if not np.allclose(raw[0],direct,rtol=0.,atol=1e-7):
                    raise ValueError('Subset score and direct FID differ')
                generated[budget]=raw-raw[:,:1]
            part[name]=dict(full_fid=full.tolist(), delta={k:v.tolist() for k,v in generated.items()},
                            reference=audit['real_feature_sha256'])
        assays.append(part)
    stats=[]
    for f,test in enumerate(assays):
        train=assays[1-f]
        pack=lambda part: tuple(np.array(part[m]['delta'][N]) for m in ('dev','schnell'))
        y,x=pack(test)
        paired,beta=correct(pack(train),(y,x))
        metrics=dict(dev=y, paired=paired, dev_matched_time=np.array(test['dev']['delta'][n_equal]))
        record=dict(fold=f,beta=beta.tolist(),correlation=[float(np.corrcoef(y[:,i],x[:,i])[0,1])
                        for i in range(1,len(ARMS))],
                    residual_variance_ratio=(paired[:,1:].var(0)/y[:,1:].var(0)).tolist())
        for target_name,part in [('same_cohort',test),('other_cohort',train)]:
            truth=np.array(part['dev']['full_fid'])
            record[target_name]={k:evaluate(v,truth-truth[0]) for k,v in metrics.items()}
        stats.append(record)
    combined={panel:{k:{metric:float(np.mean([s[panel][k][metric] for s in stats]))
                               for metric in ('mean_regret','ma_error','rms_error','best_count')} for k in POLICIES}
              for panel in ('same_cohort','other_cohort')}
    result=dict(protocol=digest(OUT/'protocol.json'),source={m:data[m][3] for m in MODELS}, per_fold=stats,
                combined=combined, assay=assays)
    source.freeze(OUT/'result.json',result)
    write_report(result,protocol)


def write_report(result,protocol):
    stat=result['combined']['same_cohort']
    opposite=result['combined']['other_cohort']
    rows=['# 用 schnell 的实测 FID 校正 dev 的小样本选参',
          '', '五种增益均按同一批提示词、种子和对应真实图评分。schnell 使用四步自定义原生 SVD32，dev 使用五十步官方原生 NVFP4。将 128 个搜索提示词按类别拆为两组，每组 64 条。用一组拟合四个校正系数，在另一组用 32 条 dev 图像的实际配对 ΔFID 与同位置的 schnell 分数估计完整 64 条 dev 的排序，然后交换两组。每个系数只校正相对单位增益的抽样波动。', '',
          '| 规则 | 同组完整 FID64 选参遗憾 ↓ | 最佳命中率 | 四个增益差的平均绝对误差 | 对侧 FID64 选参遗憾 ↓ |',
          '| --- | ---: | ---: | ---: | ---: |']
    labels=('dev 32 条','dev 32 条与 schnell 64 条','dev 38 条，近似相同生成时间')
    for k,title in zip(POLICIES,labels,strict=True):
        v=stat[k]
        rows.append(f"| {title} | {v['mean_regret']:.4f} | {100*v['best_count']/DRAWS:.1f}% | {v['ma_error']:.4f} | {opposite[k]['mean_regret']:.4f} |")
    rows+=['','| 验证半组 | 注意力−、注意力＋、前馈−、前馈＋的跨模型 ΔFID32 相关 | 校正后 / 原方差 |',
           '| --- | --- | --- |']
    for f in result['per_fold']:
        fmt=lambda x: '，'.join(f'{z:.3f}' for z in x)
        rows.append(f"| {f['fold']+1} | {fmt(f['correlation'])} | {fmt(f['residual_variance_ratio'])} |")
    tm=protocol['timing']
    rows+=['',f"两折各有 {DRAWS} 次重叠抽样。按既有 batch 1 中位延迟 schnell {tm['schnell']:.4f}、dev {tm['dev']:.4f} 秒/图估算，64 张 schnell 加 32 张 dev 相当于 {tm['dev_equivalent_count_unrounded']:.2f} 张 dev。这里每臂的查询费用假定另一组拟合样本已归档；从零建立本回顾实验还需另一组每臂 64 张 dev 与 64 张 schnell。单图耗时仅作生成预算折算，未计特征提取、打包或搜索控制开销。本次新增生成图为零。",'',
          '同组目标包含部分查询行，衡量已知有限面板内的决策误差。对侧目标包含拟合系数的数据，不能作为独立部署验证。五个已测 FID128 端点在设计前已知；本研究未查询共同终评图像。','',
          '[协议](protocol.json) · [逐次抽样、实测与估计](result.json) · [复现程序](../../../scripts/fid_research/flux_cross_model_fid.py)']
    atomic_write_text(OUT/'README.md','\n'.join(rows)+'\n')


if __name__=='__main__':
    main()
