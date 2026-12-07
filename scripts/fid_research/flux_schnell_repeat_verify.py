"""Independently verify the native repeat diagnostic and the frozen holdout FID comparison."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import t
import torch

from atomic_metadata import atomic_write_text
from blackwell_quant.evaluation import ImageEvaluator
import flux_schnell_repeat_fid as study
from pixart_poll_winner import store_result
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import digest, read, require

ROOT,OUT,diag,ctx=study.ROOT,study.OUT,study.diag,study.ctx


def diagnostic():
    result=read(OUT/'diagnostic.json')
    require(result['feature_archive']==digest(OUT/'diagnostic_features.npz')
            and result['implementation']==digest(Path(diag.__file__)), 'Different diagnostic data')
    with np.load(OUT/'diagnostic_features.npz',allow_pickle=False) as x:
        ref,generated=x['reference'],x['generated']
        ids=x['ids'].tolist()
    rows=read(study.TRAIN)
    require(ref.shape==(132,2048) and generated.shape==(148,2048) and
            ids==[r['id'] for r in rows+result['inputs']],'Unexpected diagnostic population')
    smoke=read(study.native.OUT/'native_smoke.json')
    inputs=result['inputs']
    require([r['id'] for r in inputs]==[r['id'] for r in smoke['rows']]
            and digest(study.native.OUT/'native_timing.json')==result['clock'],'Different native smoke')
    kinds=tuple(result['kind_order'])
    paths=[ROOT/r['images'][k]['path'] for r in inputs for k in kinds]
    panel={r['id']:r for r in read(study.native.EXPLORE)}
    real_paths=[Path(panel[r['id']]['reference_image']) for r in inputs]
    require([digest(p) for p in paths]==[r['images'][k]['sha256'] for r in inputs for k in kinds]
            and [digest(p) for p in real_paths]==[r['reference'] for r in inputs],'Changed physical test images')
    torch.set_num_threads(4)
    scorer=ImageEvaluator(device='cpu',batch_size=8)
    reextracted=scorer.fid_features(paths)
    extra_error=float(np.abs(reextracted-generated[128:]).max())
    jpeg_error=float(np.abs(scorer.fid_features(real_paths)-ref[128:]).max())
    require(max(extra_error,jpeg_error)<1e-6,'CPU extraction differs from frozen diagnostic')
    archive_g=diag.history.SEARCH/'custom/search'/diag.history.label((1.,1.))
    donor=read(ctx.DONOR['schnell']/'train_sources.json')['rows']
    archive=ROOT/'artifacts/fid_features/flux_repeat_scale'/(diag.history.label((1.,1.))+'.npz')
    anchor,_=diag.history.archive(archive,rows,[ROOT/r['images']['unit']['image'] for r in donor],
                                  digest(archive_g/'config.json'))
    anchor_ref,_=diag.history.archive(diag.history.CACHE/'real.npz',rows,[Path(r['reference_image']) for r in rows])
    require(np.array_equal(anchor,generated[:128]) and np.array_equal(anchor_ref,ref[:128]),'Changed 128 anchor rows')
    extra=generated[128:].reshape(4,5,2048)
    orig=np.vstack([anchor,extra[:,kinds.index('archived_match')]])
    base=gaussian_fid(orig,ref)
    errors=[abs(base-result['base_fid132'])]
    for j,kind in enumerate(kinds):
        expected=result['comparisons'][kind]
        f=gaussian_fid(np.vstack([anchor,extra[:,j]]),ref)
        errors.extend([abs(f-expected['fid132']),abs(f-base-expected['delta'])])
        for i in range(4):
            single=orig.copy()
            single[128+i]=extra[i,j]
            errors.append(abs(gaussian_fid(single,ref)-base-expected['individual_delta'][i]))
    require(max(errors)<1e-7,'Anchor-substitution FID differs')
    proof=dict(diagnostic=digest(OUT/'diagnostic.json'),implementation=digest(Path(__file__)),independent_svd_fid_max_error=max(errors),
               repeated_clean_features=20,matched_clean_jpegs=4,reextraction_max_abs=max(extra_error,jpeg_error))
    store_result(OUT/'diagnostic_verification.json',proof)
    lines=['# 四条 FLUX.1-schnell 提示的原生重复生成','',
           '在历史探索面板上按原顺序选取两条使用单位增益、两条使用高增益的提示。每条提示有一张归档的同增益图像、一张归档的相反增益图像，以及三个同种子、同增益的新渲染。动态推理后的 152 个前馈投影均已逐值回读核对。','',
           '固定另 128 条搜索提示的单位增益图像，合为 132 张生成图和 132 张对应的真实 JPEG。表中每次只替换四个探索位置。同一次重新提取的 CPU clean Inception 特征用于所有替换。','',
           '| 四个位置的图像 | FID132 | 相对归档同增益的差值 |','| --- | ---: | ---: |']
    labels=dict(archived_match='归档同增益',adaptive='动态路由',forced='强制相同增益',forced_repeat='强制相同增益并重复一次',archived_opposite='归档相反增益')
    for kind,label in labels.items():
        x=result['comparisons'][kind]
        lines.append(f"| {label} | {x['fid132']:.6f} | {x['delta']:+.6f} |")
    dist=result['per_prompt_l2']
    same=np.median([r['forced_vs_forced_repeat'] for r in dist])
    opposite=np.median([r['archived_match_vs_archived_opposite'] for r in dist])
    lines+=['',f'强制相同增益的两次调用之间，四条提示的 Inception 特征 L2 距离中位数为 {same:.4f}；归档的相反增益与同增益之间为 {opposite:.4f}。四条提示的选取依赖已有路由，结论限于这些提示和渲染。','',
            '在覆盖全部 128 条训练提示的已有 FLUX 输出中，逐文件、逐 PNG 哈希以及生成配置和样本记录的核验找到一套独立单位增益复本。高增益只有此前用于训练的一套，因而复验安排同场重新生成两种静态增益。','',
            '[逐提示距离、FID 和运行来源](diagnostic.json) · [独立 CPU 重提和 SVD 复算](diagnostic_verification.json)']
    atomic_write_text(OUT/'diagnostic.md','\n'.join(lines)+'\n')
    print(proof)


def holdout():
    study.protocol()
    study.fit_models()
    study.evaluate()
    d=read(OUT/'outcome.json')
    rows,banks=study.generate('holdout',False)
    arms={a:banks[a] for a in study.ARMS}
    arms.update({k:np.where(np.asarray(flags)[:,None],banks['challenger'],banks['unit']) for k,flags in d['decisions'].items()})
    n=len(rows)
    groups=np.random.default_rng(20261208).permutation(n).reshape(8,-1)
    panels=[]
    for keep in [np.ones(n,dtype=bool)]+[~np.isin(np.arange(n),g) for g in groups]:
        metric=ctx.policy.FixedReference(banks['reference'][keep])
        panels.append({k:metric.bind(x[keep]).fid(np.arange(int(keep.sum()))) for k,x in arms.items()})
    errors=[abs(v-d['scores'][k]) for k,v in panels[0].items()]
    for pair,c in d['comparisons'].items():
        a,b=pair.split('_minus_')
        require(groups.tolist()==c['omitted_indices'] and c['seed']==20261208, 'Different deletion groups')
        delta=panels[0][a]-panels[0][b]
        values=np.array([p[a]-p[b] for p in panels[1:]])
        se=float(np.sqrt(7)*values.std())
        width=t.ppf(.975,7)*se
        errors.extend([abs(c['full']['difference']-delta),abs(se-c['delete_group_se']),
                      float(np.abs(values-c['leave_group_out_delta']).max()),
                      float(np.abs(np.asarray(c['approximate_t95'])-[delta-width,delta+width]).max())])
    require(max(errors)<1e-7,'Independent empirical FID or paired interval differs')
    record=dict(outcome=digest(OUT/'outcome.json'),report=digest(OUT/'README.md'),
                selection=digest(OUT/'selection.json'),protocol=digest(OUT/'protocol.json'),
                implementation=digest(Path(__file__)),comparisons=len(d['comparisons']),max_error=max(errors))
    store_result(OUT/'verification.json',record)
    atomic_write_text(OUT/'verified.sha256',digest(OUT/'verification.json')+'  '+diag.location(OUT/'verification.json')+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('diagnostic','holdout'))
    if cli.parse_args().stage=='diagnostic':
        diagnostic()
    else:
        holdout()
