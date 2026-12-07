"""Retrospective midpoint FID predictions along three measured PixArt gain directions."""
import itertools
from pathlib import Path
import numpy as np

from atomic_metadata import atomic_write_text
import pixart_local_secant_evaluate as peer
from pixart_physical_line_search import embedding_receipt
from pixart_last_step_paired2000 import objhash
from pixart_poll_winner import store_result
from pixart_terminal_gradient import digest
from search_fid_features import fid_terms

parent = peer.parent
ROOT = parent.ROOT
OUT = parent.OUT.parent / 'trajectory_query_midpoint100_v1'
QUERY_MAP = parent.OUT.parent / 'trajectory_query_map_v1/result.json'
QUERY_SHA = '81e135c669f241d7f5baba48e6803a07a7c915966ed7754d189b462cbf308971'
FAMILIES = ('full','terminal','secant')
METHODS = ('scalar','paired_features','mixed_moments')
TITLES = dict(scalar='端点 FID 均值',paired_features='配对特征均值',mixed_moments='混合原始矩')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def proof(path):
    return dict(path=str(path.relative_to(ROOT)),sha256=digest(path))


def gain_midpoint(left, actual, right):
    lo,mid,hi = [np.asarray(v,dtype=np.float64) for v in (left,actual,right)]
    require(all(v.shape==(2,) and np.isfinite(v).all() and np.array_equal(v,v.astype(np.float32)) for v in (lo,mid,hi)),
            'Expected two finite deployed FP32 gains per point')
    exact = (lo+hi)/2
    rounded = exact.astype(np.float32).astype(np.float64)
    err = mid-exact
    return dict(exact_midpoint=exact.tolist(),actual=mid.tolist(),signed_error=err.tolist(),
                signed_float32_ulp=(err/np.abs(np.spacing(mid.astype(np.float32)))).tolist(),
                rounded_float32_midpoint=rounded.tolist(),equals_rounded_float32_midpoint=bool(np.array_equal(rounded,mid)))


def moment_mixture(left, right, real):
    """Equal empirical raw moments, then n/(n-1) covariance correction on the n-prompt scale."""
    x,y = np.asarray(left,dtype=np.float64),np.asarray(right,dtype=np.float64)
    require(x.ndim==2 and x.shape==y.shape and x.shape[0]>1,'Mixture endpoints must be aligned n-by-d matrices')
    n = len(x)
    stacked = np.concatenate((x,y),axis=0)
    mu = stacked.mean(axis=0)
    # fid_terms normalizes 2n rows by 2n-1. Rescaling yields exactly the desired 2(n-1) denominator.
    factors = mu + (stacked-mu)*np.sqrt((2*n-1)/(2*(n-1)))
    return fid_terms(factors,real)


def ranking(actual,pred):
    require(set(actual)==set(pred) and all(np.isfinite(x) for x in [*actual.values(),*pred.values()]),'Invalid FID ranking')
    order=sorted(pred,key=pred.__getitem__)
    correct=0
    pairs=list(itertools.combinations(actual,2))
    for a,b in pairs:
        correct+=int(np.sign(pred[a]-pred[b])==np.sign(actual[a]-actual[b]))
    return dict(order=order,chosen=order[0],true_fid_regret=float(actual[order[0]]-min(actual.values())),
                correct_pairs=correct,total_pairs=len(pairs))


def archived():
    require(digest(QUERY_MAP)==QUERY_SHA,'Changed archived query map')
    query = parent.read(QUERY_MAP)
    protocol = parent.OUT/'protocol.json'
    spec = parent.read(protocol)['spec']
    manifest = parent.OUT/'search.json'
    rows = parent.read(manifest)
    require(len(rows)==len({r['id'] for r in rows})==query['n']==100 and
            query['manifest']==spec['panels']['search']['manifest']==digest(manifest),'Changed FID100 prompts')
    emb = embedding_receipt(rows)
    catalog,real,h,_,peers = peer.peer_banks('search',spec,rows,emb)
    require(query['reference_sha256']==h and all(query['peers'][k]==v for k,v in peers.items()),'Changed reference or producer')
    sources,matrices = {}, {}
    for a in [parent.CENTER,*[f'{f}_{i}' for f in FAMILIES for i in (0,1)]]:
        p = query['points'][a]
        x,folder,name,sha = catalog[p['physical']]
        path = folder/'features'/(name+'.npz')
        require(name==a and p['source']==str(path.relative_to(ROOT)) and p['feature_sha256']==sha==digest(path)
                and x.shape==real.shape==(100,2048) and np.isfinite(x).all(),'Changed physical feature bank '+a)
        x = x.astype(np.float64)
        terms = fid_terms(x,real)
        require(abs(terms['fid']-p['scores']['matched100'])<1e-7,'Recorded FID100 does not reproduce')
        sources[a] = dict(gains=p['gains'],physical=p['physical'],archive=proof(path),terms=terms)
        matrices[a] = x
    metadata = dict(query_map=proof(QUERY_MAP),protocol=proof(protocol),manifest=proof(manifest),
        row_and_seed_sha256=objhash([[r['id'],r['seed']] for r in rows]),reference=proof(parent.OUT/'search/features/reference.npz'),
        scorer=spec['scorer'],settings=spec['settings'],embeddings=emb,peers=peers)
    return sources,matrices,real.astype(np.float64),metadata


def analyze(sources,matrices,real):
    left=parent.CENTER
    x=matrices[left]
    arms={}
    for f in FAMILIES:
        mid,far=f+'_0',f+'_1'
        y=matrices[far]
        geom=gain_midpoint(sources[left]['gains'],sources[mid]['gains'],sources[far]['gains'])
        require(np.max(np.abs(geom['signed_float32_ulp']))<=.5,'Measured gain differs by more than half an FP32 ULP')
        original,endpoint,actual=(sources[a]['terms'] for a in (left,far,mid))
        scalar={k:(original[k]+endpoint[k])/2 for k in original}
        predictions=dict(scalar=scalar,paired_features=fid_terms((x+y)/2,real),mixed_moments=moment_mixture(x,y,real))
        dmean_sq=float(np.sum((x.mean(0)-y.mean(0))**2))
        n=len(x)
        mixed_trace=scalar['generated_trace']+n*dmean_sq/(4*(n-1))
        np.testing.assert_allclose(mixed_trace,predictions['mixed_moments']['generated_trace'],rtol=0,atol=1e-9)
        np.testing.assert_allclose(predictions['paired_features']['mean_squared_distance'],
                                   predictions['mixed_moments']['mean_squared_distance'],rtol=0,atol=1e-9)
        best_end=min(original['fid'],endpoint['fid'])
        scores={}
        for method,pred in predictions.items():
            error={k:pred[k]-actual[k] for k in pred}
            scores[method]=dict(terms=pred,predicted_minus_actual=error,absolute_fid_error=abs(error['fid']),
                                predicted_improvement_vs_best_endpoint=best_end-pred['fid'])
        arms[f]=dict(center=left,midpoint=mid,endpoint=far,parameter_midpoint=geom,actual_terms=actual,
                     actual_improvement_vs_best_endpoint=best_end-actual['fid'],endpoint_mean_squared_difference=dmean_sq,
                     predictions=scores)
    actual={f:v['actual_terms']['fid'] for f,v in arms.items()}
    summary={}
    for method in METHODS:
        preds={f:v['predictions'][method]['terms']['fid'] for f,v in arms.items()}
        errs=np.array([preds[f]-actual[f] for f in FAMILIES])
        summary[method]=dict(**ranking(actual,preds),mean_absolute_error=float(np.abs(errs).mean()),mean_error=float(errs.mean()),
                             best_endpoint_improvement_signs_correct=sum(
                                 int(np.sign(v['predictions'][method]['predicted_improvement_vs_best_endpoint'])
                                     ==np.sign(v['actual_improvement_vs_best_endpoint'])) for v in arms.values()))
    identity=moment_mixture(x,x,real)
    err=max(abs(v-sources[left]['terms'][k]) for k,v in identity.items())
    require(err<1e-9,'Identical endpoint banks do not recover the original FID terms')
    return dict(directions=arms,actual_order=sorted(actual,key=actual.__getitem__),summary=summary,
                same_endpoint_check=dict(source=left,max_absolute_term_error=err,terms=identity))


def markdown(result):
    directions,summary=result['directions'],result['summary']
    lines=['# PixArt-Σ 的三次 FID100 中点预测','',
           '在同一批 100 条提示词和种子上，两个端点能否预测其间一次原生 NVFP4 生成查询的 FID？'
           '本次事后检验复算了七个已生成配置的 clean Inception 特征，三个方向共用网格中心 (0.5, 0.5)。'
           '每个方向的真实中点分数均来自完整的 20 步、1024 像素、固定归约生成，参考为 100 张匹配的 MJHQ 真实图。','',
           '| 方向 | 终点 FID | 实测中点 FID | 端点 FID 均值（绝对误差） | 配对特征均值（绝对误差） | 混合原始矩（绝对误差） |',
           '| --- | ---: | ---: | ---: | ---: | ---: |']
    for d,x in directions.items():
        estimates=[f"{x['predictions'][m]['terms']['fid']:.4f} ({x['predictions'][m]['absolute_fid_error']:.4f})" for m in METHODS]
        lines.append(f"| {d} | {result['sources'][x['endpoint']]['terms']['fid']:.4f} | {x['actual_terms']['fid']:.4f} | "+' | '.join(estimates)+' |')
    lines+=['',f"网格中心 FID 为 {result['sources'][parent.CENTER]['terms']['fid']:.4f}。实测中点从低到高依次为 "+'、'.join(result['actual_order'])+'。','',
            '| 预测方法 | 三方向平均绝对误差 | 预测顺序（低至高） | 排对的两两比较 | 按预测选点后，比实测最优点高出的 FID |',
            '| --- | ---: | --- | ---: | ---: |']
    for m,s in summary.items():
        lines.append(f"| {TITLES[m]} | {s['mean_absolute_error']:.4f} | {'、'.join(s['order'])} | {s['correct_pairs']}/3 | {s['true_fid_regret']:.4f} |")
    lines+=['','端点 FID 均值的绝对误差最小，但把三个方向的顺序全部排反。实测中点均优于同方向的两个端点，'
            '两端分数的均值无法表达这种内部改善。配对特征均值排对两组方向，却低估每个中点超过 10 FID。'
            '混合原始矩也在三个方向上均低估中点，并把真实最优的 secant 排在最后。两种特征预测具有相同的均值项，'
            '二者产生不同 FID 的原因全部来自协方差项。这里只有三条共享起点的方向。','',
            '## K/V 算术中点的精度','',
            '先将已部署的 FP32 增益精确提升至 FP64，再求两端的算术中点。下表误差为归档中点减算术中点。'
            'ULP 取该归档坐标所在量级的 FP32 间隔。','',
            '| 方向 | 归档中点 (K, V) | 坐标误差 (K, V) | 误差 (FP32 ULP) | 与算术中点再舍入到 FP32 相同 |',
            '| --- | --- | --- | --- | --- |']
    for f,d in directions.items():
        g=d['parameter_midpoint']
        pair=lambda xy,fmt: '('+', '.join(format(v,fmt) for v in xy)+')'
        lines.append(f"| {f} | {pair(g['actual'],'.10g')} | {pair(g['signed_error'],'.4g')} | {pair(g['signed_float32_ulp'],'g')} | {'是' if g['equals_rounded_float32_midpoint'] else '否'} |")
    lines+=['','full 的 V 恰好距离算术中点半个 FP32 ULP。把两个已舍入端点平均后再按最近偶数舍入，会落到另一侧。'
            '这些误差描述两个增益坐标。BF16 打包权重和最终图像特征各自经过额外的舍入或非线性变换。','',
            '## 两端分布的计算','',
            '逐提示词特征均值使用每行 $(x_i+y_i)/2$。混合原始矩则先平均两个端点的原始一阶、二阶矩，'
            '$\\mu=(\\mu_x+\\mu_y)/2$，$M_2=(X^T X+Y^T Y)/(2n)$。单个生成高斯的协方差为 '
            '$C=n(M_2-\\mu\\mu^T)/(n-1)$，真实参考也使用 $n-1$ 分母，$n=100$。'
            '等价地，$C=(C_x+C_y)/2+n(\\mu_x-\\mu_y)(\\mu_x-\\mu_y)^T/[4(n-1)]$。'
            '端点相同时，原均值与样本协方差严格恢复。实际数据上的所有 FID 分项复算误差最大为 '
            +f"{result['same_endpoint_check']['max_absolute_term_error']:.2g}。",'',
            '若共用的网格中心和三个远端的特征均已归档，三项预测都无需生成中点图。验证使用了三个已归档的真实中点，共 300 张图。'
            '本次新增生成数为零。以上误差和排序不足以证明在后续搜索中可以省去这些真实 FID 查询。','',
            '复算命令在仓库根目录执行。','',
            "```bash","CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONPATH=artifacts/software/triton34:src:scripts:scripts/fid_research:vendor/deepcompressor .venv/bin/python scripts/fid_research/pixart_query_midpoint100.py","```",'',
            '[完整原始分项、带符号误差、权重与特征来源](result.json) · [复算脚本](../../../scripts/fid_research/pixart_query_midpoint100.py)','']
    return '\n'.join(lines)


def main():
    sources,matrices,real,origin=archived()
    result=dict(scope='retrospective on the 100-prompt training search panel',new_generated_images=0,
                unique_existing_generated_images=700,existing_midpoint_images=300,matched_reference_count=100,
                generated_covariance_ddof=1,reference_covariance_ddof=1,
                mixture_covariance='n/(n-1)*(E_50_50[zz^T]-mu*mu^T), n=100 (two n-row banks)',
                implementation=proof(Path(__file__).resolve()),origin=origin,sources=sources,**analyze(sources,matrices,real))
    store_result(OUT/'result.json',result)
    atomic_write_text(OUT/'README.md',markdown(parent.read(OUT/'result.json')))
    print(OUT/'README.md',result['actual_order'],flush=True)


if __name__=='__main__':
    main()
