"""Cross SANA generated and reference draws and attribute variance of frozen candidate FID contrasts."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atomic_metadata import atomic_write_text
from audit_next_round_data import lexical
import pixart_fid_crossed_sampling as crossed
import sana_masked_kv_fid as parent
from search_fid_features import fid_terms
from search_gains import record

ROOT=parent.ROOT
MASK=ROOT/'results/sana/masked_kv_fid_transfer_v1'
LOCAL=MASK.parent/'local_vs_image_fid_v1'
OUT=MASK.parent/'fid_moment_cross_v1'
REAL=ROOT/'results/fid_protocol/real_fit2500'
PAIR=('k4_v0','k2_v2')
FIVE=('k0_v0','k2_v2','k4_v4','k4_v0','k0_v4')
THREE=('k0_v0','k2_v2','k4_v0')
SIZES=(20,40,80,120)
DRAWS=24
SEED=202612071551
digest,read,objhash=parent.digest,parent.read,parent.objhash


def require(value,reason):
    if not value:
        raise ValueError(reason)


def draws(rows,n,stream):
    categories=sorted({r['category'] for r in rows})
    pools=[np.asarray([i for i,r in enumerate(rows) if r['category']==c]) for c in categories]
    require(len(pools)==10 and len({r['id'] for r in rows})==len(rows) and n%10==0 and n//10<=min(map(len,pools)),'Invalid stratified draw')
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED,len(rows),stream])))
    return [np.sort(np.concatenate([rng.permutation(p)[:n//10] for p in pools])).tolist() for _ in range(DRAWS)]


def register():
    paths=[MASK/p for p in ('selection.json','fid_implementation.json','search128.json','confirm400.json','probes128/execution.json','confirm400/execution.json','confirmation.json')]
    paths += [LOCAL/p for p in ('selection.json','completion.json','confirmation.json','implementation.json','confirm400/execution.json','search_budget_audit.json')]
    paths += [REAL/p for p in ('real_fit2500.json','protocol.json','manifest.json')]
    panels={stage:read(MASK/file) for stage,file in [('training','search128.json'),('development','confirm400.json')]}
    plan=dict(seed=SEED,budgets=list(SIZES),draws_per_axis=DRAWS,primary_pair=list(PAIR),five_search_arm_order=list(FIVE),three_development_arm_order=list(THREE),
              primary='Fixed K-only minus half K/V FID contrast. These candidates and the five-arm search are historically exposed. No other pair chosen from results.',
              grids='Independent PCG64 streams generate two stratified draw libraries; evaluate every G×R cell. In addition, evaluate each matched diagonal (G,G), the same G against the entire available real panel, and each R against the entire generated panel. Draws of a given size are shared across every candidate. Small budgets are nested in larger ones. Real subsets can overlap the generated prompt IDs.',
              decomposition='Uniform finite-grid population variance of delta FID, projected onto generated main effect, real main effect and interaction. Split each orthogonal component into variance of its mean-distance part, variance of its covariance-distance part and twice their covariance. Conditional reference variation is real + interaction. Actual fixed full-reference FID is nonlinear and need not equal marginalization.',
              covariance_intervention='Replace each generated subset covariance by that candidate’s full-panel covariance while retaining its subset mean and the same reference draw. A descriptive full-data counterfactual with no search-cost claim.',
              outcomes='Record exact per-arm FID/mean-distance cells, fixed two-arm sign and all available arm winners. Full ordinary panel is the target for ranking within each retrospective cohort. Only SVD32, half K/V, K-only are available on observed development400.',
              external='Compare all five unchanged 128 generated banks to the cached 2500 disjoint historical training-only real MJHQ images. Reference extractor uses the same clean weights and evaluation code on CPU. This supplemental cross-reference is unpaired; its absolute FID is not comparable to matched FID128.',
              sources={str(p.relative_to(ROOT)):digest(p) for p in paths},script=digest(Path(__file__).resolve()),
              helpers={p.name:digest(p) for p in [Path(crossed.__file__),Path(parent.__file__),Path(__file__).with_name('pixart_kv_fid_search.py'),ROOT/'scripts/search_fid_features.py']},
              indices={s:{str(n):{'g':draws(rows,n,0),'r':draws(rows,n,1)} for n in SIZES} for s,rows in panels.items()})
    record(OUT/'protocol.json',plan,immutable=True)
    return panels,plan


def load_banks(rows,stage):
    names=FIVE if stage=='training' else THREE
    selected=read(LOCAL/'selection.json')
    impl=read(MASK/'fid_implementation.json')
    base=read(MASK/'selection.json')
    dev=read(LOCAL/'confirmation.json') if stage=='development' else None
    require(selected['parent_selection_sha256']==digest(MASK/'selection.json') and
            (selected['roles']['five_fid'],selected['roles']['local'])==PAIR and base['winner']==PAIR[0], 'Changed locked optimization roles')
    proofs={}
    def panel(folder,expected_arms,impl_sha):
        ex=read(folder/'execution.json')
        require(ex['arms']==list(expected_arms) and ex['ordered_rows_sha256']==objhash(rows)
                and ex['implementation_sha256']==impl_sha and ex['physical']=={k:impl['physical_sha256'][k] for k in expected_arms}
                and ex['references_sha256']==objhash([digest(Path(r['reference_image'])) for r in rows])
                and ex['embeddings_sha256']==objhash([digest(ROOT/'artifacts/embeddings/sana'/(parent.encoder_cache_key(r)+'.pt')) for r in rows])
                and '5090' in ex['gpu'], 'Wrong frozen SANA ordinary panel')
        banks,measured=parent.measure(folder,rows,list(expected_arms),digest(folder/'execution.json'),impl['scorer'],None)
        proofs[str(folder.relative_to(ROOT))]=measured
        return banks,measured
    if stage=='training':
        b,m=panel(MASK/'probes128',FIVE,digest(MASK/'fid_implementation.json'))
        frozen=base['reports']['probes']
        require(m['run']==frozen['run'] and m['feature_sha256']==frozen['feature_sha256'] and m['ordered_receipts_sha256']==frozen['ordered_receipts_sha256']
                and all(np.isclose(m['scores'][a]['fid'],selected['five_probe_fid128'][a],atol=1e-7,rtol=1e-10) for a in names),
                'Archived FID128 scores, images or features differ')
    else:
        require(read(LOCAL/'completion.json')['confirmation_sha256']==digest(LOCAL/'confirmation.json') and dev['n']==400 and
                dev['selection_sha256']==digest(LOCAL/'selection.json'),'Incomplete development comparison')
        b,m=panel(MASK/'confirm400',(FIVE[0],PAIR[0]),digest(MASK/'fid_implementation.json'))
        extra,two=panel(LOCAL/'confirm400',(PAIR[1],),digest(LOCAL/'implementation.json'))
        require(np.array_equal(b['reference'],extra['reference']), 'Ordinary development reference differs across sources')
        b.update({PAIR[1]:extra[PAIR[1]]})
        for role,a in [('baseline',FIVE[0]),('five_fid',PAIR[0]),('local',PAIR[1])]:
            proof=two if a==PAIR[1] else m
            require(dev['roles'][role]==a and dev['features'][role]['sha256']==proof['feature_sha256'][a] and
                    np.isclose(dev['scores'][role]['fid'],proof['scores'][a]['fid'],atol=1e-7,rtol=1e-10),'Wrong developmental arm or FID')
    real=b.pop('reference')
    return {a:b[a] for a in names},real,proofs


def grams(banks,r):
    x=np.asarray(list(banks.values()),dtype=np.float64)
    y=np.asarray(r,dtype=np.float64)
    return x@x.transpose(0,2,1), x@y.T, y, x


def grid(gram,gsets,rsets):
    """Columns in the last axis are exact Gaussian FID and squared mean distance."""
    xx,xr,y,x=gram
    fids,_=crossed.score_panels((xx,xr,y),gsets,rsets)
    mx=np.stack([x[:,i].mean(1) for i in gsets])
    my=np.stack([y[i].mean(0) for i in rsets])
    mean=np.einsum('gad,gad->ga',mx,mx)[:,None,:]+np.einsum('rd,rd->r',my,my)[None,:,None]-2*np.einsum('gad,rd->gra',mx,my)
    return np.stack((fids,mean),axis=-1)


def decomposition(delta):
    """Orthogonal grid effects for mean/FID covariance and their signed cross-contributions."""
    total,mean=delta[...,0],delta[...,1]
    covariance=total-mean
    def project(x):
        center=x.mean()
        g=x.mean(1,keepdims=True)-center
        r=x.mean(0,keepdims=True)-center
        return {'generated':g,'reference':r,'interaction':x-center-g-r}
    p,q=project(mean),project(covariance)
    known=crossed.decompose(total)
    details={}
    for k in p:
        a,b=p[k],q[k]
        parts=dict(mean_distance=float((a*a).mean()),covariance_distance=float((b*b).mean()),twice_covariance=float(2*(a*b).mean()))
        require(np.isclose(sum(parts.values()),known['variance'][k],rtol=1e-8,atol=1e-12),'Variance component did not close')
        details[k]=parts
    return dict(**known,term_components=details,marginalized_reference_variance=float(total.mean(1).var()),
                conditional_reference_variance=float(total.var(1).mean()))


def describe(values,arms):
    delta=values[...,arms.index(PAIR[0]),0]-values[...,arms.index(PAIR[1]),0]
    first=np.argmin(values[...,0],axis=-1)
    return dict(cells=int(delta.size),delta_mean=float(delta.mean()),delta_sd=float(delta.std()),
                q10_q50_q90=np.quantile(delta,[.1,.5,.9]).tolist(),k_only_lower=int((delta<0).sum()),ties=int((delta==0).sum()),
                arm_wins={a:int((first==i).sum()) for i,a in enumerate(arms)})


def distribution(raw,arms,fullgen):
    i,j=[arms.index(a) for a in PAIR]
    diff=raw[:,:,i]-raw[:,:,j]
    result=decomposition(diff)
    hold=raw.copy()
    # Real distribution still varies by column. Only the candidate generated covariance is replaced.
    hold[...,0]=raw[...,1]+(fullgen[...,0]-fullgen[...,1])
    with_full_covariance=decomposition(hold[:,:,i]-hold[:,:,j])
    result['fixed_full_generated_covariance']=dict(total=with_full_covariance['total'],variance=with_full_covariance['variance'])
    return result


def score_stage(rows,banks,ref,plan):
    arm=list(banks)
    h=grams(banks,ref)
    all_rows=np.arange(len(rows))
    full=grid(h,[all_rows],[all_rows])[0,0]
    output=dict(n=len(rows),arms=arm,full={a:float(full[k,0]) for k,a in enumerate(arm)},budgets={})
    raw={}
    for n in SIZES:
        draws=plan[str(n)]
        gs,rs=draws['g'],draws['r']
        matrix=grid(h,gs,rs)
        matched=np.stack([grid(h,[g],[g])[0,0] for g in gs])
        pooled=grid(h,gs,[all_rows])[:,0]
        fixed_gen=grid(h,[all_rows],rs)
        for key,val in dict(crossed=matrix,matched=matched,pooled_real=pooled,pooled_gen=fixed_gen[0]).items():
            raw[f'n{n}_{key}']=val
        for g,r in ((0,0),(len(gs)-1,3)):
            for i,a in enumerate(arm):
                independent=fid_terms(banks[a][gs[g]],ref[rs[r]])
                require(np.allclose(matrix[g,r,i],[independent['fid'],independent['mean_squared_distance']],rtol=1e-10,atol=1e-7),'Fast crossed Gram disagrees with direct FID')
        i,j=[arm.index(a) for a in PAIR]
        joint=describe(matrix,arm)
        pools=describe(pooled,arm)
        ds=matrix[:,:,i,0]-matrix[:,:,j,0]
        dp=pooled[:,i,0]-pooled[:,j,0]
        dm=matched[:,i,0]-matched[:,j,0]
        output['budgets'][str(n)]=dict(crossed=joint,matched=describe(matched,arm),pooled_real=pools,full_generated=describe(fixed_gen[0],arm),
            variance=distribution(matrix,arm,fixed_gen),pooled_variance_reduction=1-float(dp.var()/ds.var()) if ds.var() else None,
            pooled_vs_matched_variance_reduction=1-float(dp.var()/dm.var()) if dm.var() else None,
            conditional_sign_reversals=int(((ds.min(1)<0)&(ds.max(1)>0)).sum()),
            pooled_sign_agrees_with_crossed_row_mean=int((np.sign(dp)==np.sign(ds.mean(1))).sum()))
    return output,raw


def external_reference(rows,banks):
    receipt=read(REAL/'real_fit2500.json')
    manifest=read(REAL/'manifest.json')
    path=ROOT/receipt['cache']
    policy=parent.policy()
    require(receipt['count']==len(manifest)==2500 and receipt['sha256']==digest(path) and
            receipt['source']['protocol_sha256']==digest(REAL/'protocol.json') and
            not ({r['id'] for r in rows}&{r['id'] for r in manifest}) and
            not ({lexical(r['prompt']) for r in rows}&{lexical(r['prompt']) for r in manifest}), 'Training reference changed or overlaps search')
    import json
    with np.load(path,allow_pickle=False) as f:
        provenance=json.loads(str(f['provenance']))
        real=f['features']
        require(f['ids'].tolist()==[r['id'] for r in manifest] and real.shape==(2500,2048) and real.dtype==np.float32
                and np.isfinite(real).all() and provenance['evaluation_source_sha256']==policy['extractor_sha256']
                and provenance['weights_sha256']==policy['weights'] and provenance['manifest_sha256']==digest(REAL/'manifest.json')
                and provenance['device']=='cpu' and provenance['image_hashes']==[digest(Path(r['reference_image'])) for r in manifest],
                'Different external real image bytes, extractor, or row order')
    scores={a:fid_terms(v,real)['fid'] for a,v in banks.items()}
    return dict(n_generated=len(rows),n_real=len(real),scores=scores,winner=min(scores,key=scores.get),
                k_only_minus_half=scores[PAIR[0]]-scores[PAIR[1]],receipt_sha256=digest(REAL/'real_fit2500.json'),
                feature_sha256=digest(path),reference_device=provenance['device'])


def report(result):
    a=result['training']
    b=result['development']
    text=['# SANA 小样本 FID 中生成行与参考行的影响','',
          '固定比较 K-only（K=1，V=0）与 half K/V（K=V=0.5）。差值为前者减后者，负值表示 K-only 的 FID 较低。'
          f"完整搜索面板 FID128 分别为 {a['full'][PAIR[0]]:.4f} 和 {a['full'][PAIR[1]]:.4f}，差值 {a['full'][PAIR[0]]-a['full'][PAIR[1]]:+.4f}。"
          f"在此前已观测的独立开发面板上，FID400 差值为 {b['full'][PAIR[0]]-b['full'][PAIR[1]]:+.4f}。",'',
          '每个预算在十个类别内分别抽取 24 组生成行、24 组独立参考行。下表的三项方差占比来自 576 个交叉单元的完整有限网格。'
          '匹配和全参考结果使用完全相同的 24 组生成行。表中 K-only 胜出次数只涉及两个冻结候选。','',
          '| 面板 | 每组生成数 | 生成主效应 | 参考主效应 | 交互 | 交叉胜出 /576 | 匹配胜出 /24 | 全参考胜出 /24 | 换全参考的差值 SD 变化 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for stage,name in [('training','搜索128'),('development','开发400')]:
        for n,d in result[stage]['budgets'].items():
            fr=d['variance']['fractions']
            change=d['pooled_real']['delta_sd']/d['crossed']['delta_sd']-1
            text.append(f"| {name} | {n} | {fr['generated']:.1%} | {fr['reference']:.1%} | {fr['interaction']:.1%} | "
                        f"{d['crossed']['k_only_lower']} | {d['matched']['k_only_lower']} | {d['pooled_real']['k_only_lower']} | {change:+.1%} |")
    text.extend(['','## 小样本决策与候选范围','',
                 '| 面板与预算 | 匹配时 K-only 在全部候选中胜出 | 固定全参考后胜出 | 参考抽样可使两臂排序翻转的生成组 | 固定各候选完整生成协方差后剩余的生成主效应方差 |',
                 '|---|---:|---:|---:|---:|'])
    for stage,name in [('training','搜索五臂'),('development','开发三臂')]:
        for n,d in result[stage]['budgets'].items():
            v=d['variance']
            text.append(f"| {name}，N={n} | {d['matched']['arm_wins'][PAIR[0]]}/24 | {d['pooled_real']['arm_wins'][PAIR[0]]}/24 | "
                        f"{d['conditional_sign_reversals']}/24 | {v['fixed_full_generated_covariance']['variance']['generated']/v['variance']['generated']:.2%} |")
    s=a['budgets']['40']
    d=b['budgets']['40']
    ext=result['external_training_reference']
    text.extend(['','## 数值解释','',
                 f"在搜索 N=40 网格中，生成行固定时仍有 {s['variance']['conditional_reference_variance']/s['variance']['total']:.1%} 的两臂差值方差来自参考行及其与生成行的交互。"
                 f"实际将参考池扩展到同一面板的 128 张后，差值标准差由 {s['crossed']['delta_sd']:.3f} 变为 {s['pooled_real']['delta_sd']:.3f}；"
                 f"在开发 N=40 网格上，用完整 400 张参考时，标准差从 {d['crossed']['delta_sd']:.3f} 变为 {d['pooled_real']['delta_sd']:.3f}。"
                 '对网格列求平均与直接计算全参考 FID 的差别，来自 FID 对协方差的非线性以及参考样本数变化。','',
                 f"保持五组搜索生成特征全部不变，改用 2,500 张不重叠的历史训练参考后，两臂差值为 {ext['k_only_minus_half']:+.4f}，"
                 f"五臂中 FID 最低者为 {ext['winner']}。该参考使用相同 Clean-FID 权重和预处理，原始特征在 CPU 提取，搜索参考在 GPU 提取。该比较同时改变参考样本数和构成。",'',
                 '固定一个预先登记、预计算的训练参考池不增加候选生成次数，能去掉参考随机抽样这一来源。'
                 '生成端主效应及符号翻转率决定仅扩大参考池能否分辨本例中的微小差距。网格频数来自既有图像的重叠子样本，不能视为独立试验或新候选的命中概率。'
                 '若筛选目标仍是同提示词匹配的 FID，固定池改变了优化目标，需继续在独立匹配面板上验证。','',
                 '此前 SANA 的预算审计同时移动生成和参考行，只观察匹配对角线。此前 PixArt 的 64×64 实验在独立 40 张生成与 2,500 张参考库上研究有限方差。'
                 '本次在同一 SANA 提示词库内分开移动两端，复算均值、协方差和交互贡献，并在另一批已曝光的开发图像上重复比较。'
                 '完整五臂排名频数、三项均值/协方差方差分解和所有网格分数可从 [result.json](result.json) 与 [cells.npz](cells.npz) 复算。',''])
    atomic_write_text(OUT/'report.md','\n'.join(text))


def main():
    panels,plan=register()
    archive={}
    result=dict(protocol_sha256=digest(OUT/'protocol.json'),feature_columns=['fid','mean_squared_distance'],
                pair=list(PAIR),primary='K-only minus half K/V, within this previously exposed candidate pair')
    for stage,rows in panels.items():
        banks,real,sources=load_banks(rows,stage)
        numbers,grids=score_stage(rows,banks,real,plan['indices'][stage])
        numbers['source_evidence']=sources
        result[stage]=numbers
        archive.update({stage+'_'+k:v for k,v in grids.items()})
        if stage=='training':
            result['external_training_reference']=external_reference(rows,banks)
        print(stage,'full',numbers['full'],flush=True)
    path=OUT/'cells.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as saved:
            require(set(saved)==set(archive) and all(np.allclose(saved[k],v,atol=1e-7,rtol=1e-10) for k,v in archive.items()),'Changed measured cells')
    else:
        with TemporaryDirectory(dir=OUT) as tmp:
            new=Path(tmp)/'cells.npz'
            np.savez_compressed(new,**archive)
            new.replace(path)
    result['cells_sha256']=digest(path)
    record(OUT/'result.json',result,immutable=True)
    report(result)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
