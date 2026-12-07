"""Conditional paired-image orientation controls for two physical SANA output heads."""
import argparse
from pathlib import Path

import numpy as np

from atomic_metadata import atomic_write_text
from pixart_fid_cotangent import fid_cotangent
from pixart_poll_winner import store_result
import sana_anchored_physical_head as anchor
import sana_head_activation_transfer as original
from verify_deployment_table import gaussian_fid
from verify_sana_physical_head_fid import verify as verify_matched

panel=original.panel
ROOT=panel.ROOT
OUT=panel.OUT.parent/'paired_head_swap_geometry_v1'
DESIGN='b5a0759a8a31d068024431ecd48f739b2358409e8d65c8c961f88eb25fea0c73'
SEEDS={'train':20261208120,'fresh':20261208400}
COLUMNS=('fid_x','fid_y','delta','f','b','reverse','reversible','reversible_minus_delta','curvature','q','root_curvature')
PERCENTILES=[2.5,25,50,75,97.5]
require,read,digest=original.require,original.read,original.digest


def close(a,b,tol=1e-7):
    require(np.allclose(a,b,rtol=0,atol=tol),'Mismatch in paired-endpoint geometry')


def measured(x,y,real):
    x,y,r=(np.asarray(v,dtype=np.float64) for v in (x,y,real))
    require(x.shape==y.shape and x.ndim==2 and len(x)>=2,'Invalid paired banks')
    d=y-x
    f0,g0=fid_cotangent(x,r)
    f1,g1=fid_cotangent(y,r)
    # Independent unsquared cross-factor SVD implementation evaluates both hard banks.
    close([f0,f1],[gaussian_fid(x,r),gaussian_fid(y,r)])
    f,b=float(np.einsum('ij,ij->',g0,d)),float(np.einsum('ij,ij->',g1,d))
    md=d.mean(0)
    q=float(md@md+np.sum((d-md)**2)/(len(d)-1))
    close(q,(np.sum(d*d)-md@md)/(len(d)-1))
    rev=(f+b)/2
    curv=(b-f)/2
    require(curv<=q+1e-7,'Root covariance contribution violates nuclear-norm convexity')
    return dict(zip(COLUMNS,(f0,f1,f1-f0,f,b,-b,rev,rev-(f1-f0),curv,q,curv-q),strict=True))


def numerical(x,y,real):
    x,y=np.asarray(x,dtype=np.float64),np.asarray(y,dtype=np.float64)
    d=y-x
    step=1e-4
    return [(gaussian_fid(v+step*d,real)-gaussian_fid(v-step*d,real))/(2*step) for v in (x,y)]


def swap(x,y,mask):
    require(x.shape==y.shape and mask.dtype==np.bool_ and mask.shape==(len(x),),'Invalid paired orientation')
    return np.where(mask[:,None],y,x),np.where(mask[:,None],x,y)


def complement(v):
    return dict(fid_x=v['fid_y'],fid_y=v['fid_x'],delta=-v['delta'],f=-v['b'],b=-v['f'],
                reverse=v['f'],reversible=-v['reversible'],reversible_minus_delta=-v['reversible_minus_delta'],
                curvature=v['curvature'],q=v['q'],root_curvature=v['root_curvature'])


def masks(stage,n):
    return np.random.Generator(np.random.PCG64(SEEDS[stage])).integers(0,2,(128,n),dtype=np.uint8).astype(bool)


def summarize(records,actual):
    out={}
    for key,value in actual.items():
        v=np.array([r[key] for r in records])
        out[key]=dict(quantiles=np.percentile(v,PERCENTILES).tolist(),mean=float(v.mean()),
                      observed_percentile=float(100*((v<value).sum()+.5*(v==value).sum())/len(v)))
    for key in ('f','reverse'):
        out[key]['share_negative']=float(np.mean([r[key]<0 for r in records]))
    return out


def sources(stage):
    rows,bank,root,recorded=original.source(stage)
    result=read(original.OUT/(stage+'.json'))
    require(digest(original.OUT/(stage+'_rows.npz'))==result['row_archive'] and
            all(digest(ROOT/p)==h for p,h in result['inputs'].items()),'Changed original feature-geometry inputs')
    jpeg=[digest(Path(r['reference_image'])) for r in rows]
    if stage=='train':
        verify_matched('selection')
        folder=anchor.OUT
        sel=read(root)
        require((folder/'selection.verified.sha256').read_text().split()==[digest(root),panel.rel(root)]
                and sel['protocol']==digest(folder/'protocol.json') and sel['proposal']==digest(folder/'proposal.json')
                and jpeg==read(panel.cap.OUT/'capture_protocol.json')['references_sha256'],'Changed training selection or JPEGs')
        captures=[digest(panel.phys.marker(r)) for r in rows]
        with np.load(panel.phys.OUT/'selection_features.npz',allow_pickle=False) as f:
            require(all(np.array_equal(bank[k],f[v]) for k,v in [('stock','stock'),('reference','reference'),('matched','candidate')]),
                    'Mismatched training feature sub-banks')
        for i,r in enumerate(rows):
            png=anchor.CACHE/'images'/(r['filename']+'.png')
            require(read(folder/'renders'/(r['filename']+'.json'))==dict(proposal=sel['proposal'],id=r['id'],
                    seed=r['seed'],stock=captures[i],image=sel['pngs'][i]) and digest(png)==sel['pngs'][i],
                    'Changed physical anchored PNG or generation path')
    else:
        folder=panel.OUT
        panel.evaluate(rows)
        require(panel.cfg.objhash(jpeg)==read(root.parent/'protocol.json')['references'],'Changed fresh reference JPEGs')
        captures=[digest(panel.receipt(r,'captures')) for r in rows]
    require(captures==result['capture_receipts'],'Changed ordered physical prefix records')
    return rows,bank,result,recorded,dict(archive=digest(folder/'features.npz'),source=digest(root),
        original_geometry=digest(original.OUT/(stage+'.json')),jpeg=panel.cfg.objhash(jpeg),
        capture=panel.cfg.objhash(captures),ids=panel.cfg.objhash([r['id'] for r in rows]))


def run(stage):
    require(digest(OUT/'design.md')==DESIGN,'Changed prospective swap design')
    rows,bank,earlier,recorded,source=sources(stage)
    flips=masks(stage,len(rows))
    archive=dict(ids=np.array([r['id'] for r in rows]),masks=flips,columns=np.array(COLUMNS))
    arms={}
    for arm in original.ARMS:
        x,y,r=(bank[k] for k in ('stock',arm,'reference'))
        observed=measured(x,y,r)
        close([observed['fid_x'],observed['fid_y'],observed['f']],
              [recorded['stock'],recorded[arm],earlier['arms'][arm]['first_order']])
        numeric=numerical(x,y,r)
        close(numeric,[observed['f'],observed['b']],2e-5)
        independent=[]
        for j,mask in enumerate(flips):
            a,b=swap(x,y,mask)
            v=measured(a,b,r)
            if j==0:
                c,e=swap(x,y,~mask)
                require(np.array_equal(c,b) and np.array_equal(e,a),'Wrong mask complement')
                other=measured(c,e,r)
                close(list(other.values()),[complement(v)[k] for k in COLUMNS])
            independent.append(v)
        anti=[complement(v) for v in independent]
        archive[arm]=np.array([[v[k] for k in COLUMNS] for v in independent])
        archive[arm+'_complement']=np.array([[v[k] for k in COLUMNS] for v in anti])
        arms[arm]=dict(observed=observed,numerical_slopes=numeric,independent=summarize(independent,observed),
                       antithetic=summarize(independent+anti,observed))
        print(stage,arm,'paired-bank orientations complete',flush=True)
    archive_path=OUT/(stage+'_draws.npz')
    original.save_bank(archive_path,**archive)
    files=[Path(__file__),Path(original.__file__),Path(fid_cotangent.__code__.co_filename),
           Path(gaussian_fid.__code__.co_filename),Path(verify_matched.__code__.co_filename),Path(panel.__file__)]
    store_result(OUT/(stage+'.json'),dict(design=DESIGN,stage=stage,n=len(rows),independent_draws=len(flips),
            seed=SEEDS[stage],sources=source,code={panel.rel(p):digest(p) for p in files},
            percentiles=PERCENTILES,archive_sha256=digest(archive_path),arms=arms))


def report():
    files={s:OUT/(s+'.json') for s in SEEDS}
    panels={s:read(p) for s,p in files.items()}
    for s,p in panels.items():
        require(p['design']==DESIGN and p['archive_sha256']==digest(OUT/(s+'_draws.npz'))
                and all(digest(ROOT/k)==v for k,v in p['code'].items()),'Changed signed swap statistics')
    lines=['# SANA 两端图像特征的 FID 方向导数','',
           '120 条拟合提示和 400 条共前缀提示各自使用已发布的真实 JPEG 及三个物理输出头的 PNG 特征。原始端点 FID 沿用此前实测值。新增计算在每个提示内交换两张真实生成的 PNG 所属的组别，再对两个完整图像集合分别计算 FID。两种头在同一面板共用 128 组独立公平掩码。','',
           '| 面板与物理头 | 发行版 FID | 拟合头 FID | ΔFID | 正向导数 f | 反向导数 −b | 可逆估计 (f+b)/2 | 曲率 (b−f)/2 | Q | 曲率−Q |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    labels={'train':'拟合120','fresh':'共前缀400','matched':'配对 FID120 头','anchored':'FD520 头'}
    for s,p in panels.items():
        for a,data in p['arms'].items():
            v=data['observed']
            lines.append('| '+labels[s]+' · '+labels[a]+' | '+' | '.join(f'{v[k]:.5f}' for k in
                ('fid_x','fid_y','delta','f','reverse','reversible','curvature','q','root_curvature'))+' |')
    lines+=['','| 面板与物理头 | 随机 X 的 FID 2.5–97.5% | 随机 ΔFID 2.5–97.5% | 随机 f 中位 [2.5%,97.5%] | 随机 −b 中位 | f<0 / −b<0 比例 | 实际 f / −b 百分位 |',
            '| --- | --- | --- | --- | ---: | --- | --- |']
    for s,p in panels.items():
        for a,d in p['arms'].items():
            v=d['independent']
            def band(k):
                q=v[k]['quantiles']
                return f'[{q[0]:.4f}, {q[-1]:.4f}]'
            lines.append(f"| {labels[s]} · {labels[a]} | {band('fid_x')} | {band('delta')} | {v['f']['quantiles'][2]:.4f} {band('f')} | {v['reverse']['quantiles'][2]:.4f} | "
                         f"{v['f']['share_negative']:.1%} / {v['reverse']['share_negative']:.1%} | {v['f']['observed_percentile']:.1f} / {v['reverse']['observed_percentile']:.1f} |")
    fresh=panels['fresh']['arms']
    fm,fa=(fresh[a] for a in ('matched','anchored'))
    lines+=['',f"在 400 条共前缀提示上，随机分派时正向导数为负的比例为 {fm['independent']['f']['share_negative']:.1%} 和 {fa['independent']['f']['share_negative']:.1%}。"
        f"两组实际正向导数分别为 {fm['observed']['f']:.4f} 和 {fa['observed']['f']:.4f}，交换起点后反向导数分别为 {fm['observed']['reverse']:.4f} 和 {fa['observed']['reverse']:.4f}。"
        f"两端导数的可逆估计分别为 {fm['observed']['reversible']:+.5f} 和 {fa['observed']['reversible']:+.5f}，对应实测 ΔFID 为 {fm['observed']['delta']:+.5f} 和 {fa['observed']['delta']:+.5f}。"
        '因此单看发行版的负导数不足以区分可转移的下降方向与随机定向也能产生的曲率效应。','',
        '令 D=Y−X，生成均值与协方差迹提供的二次项系数为 Q=‖mean(D)‖²+tr Cov(D)，协方差采用 n−1 分母。FID 的另一项为生成与参考中心化行因子交叉矩阵的核范数乘以 −2。核范数是凸函数，故这部分对两端导数差的贡献非正，给出 (b−f)/2 ≤ Q。总曲率仍可正可负。可逆估计是端点导数的梯形平均，与有限端点差的误差保存在 JSON。','',
        '表中范围来自 128 个独立随机方向。每个反向掩码将 f 与 −b 互换并使 ΔFID 变号，归档中还保存了这 128 个完全确定的对偶结果。范围描述给定这些物理 PNG 时的条件交换分布。原拟合端点来自同一批训练图上的选择；这里的混合图像集合与特征有限差分均未部署成新的输出头。','',
        '[预登记](design.md) · [拟合120统计](train.json) · [共前缀400统计](fresh.json) · [逐个拟合掩码和分数](train_draws.npz) · [逐个共前缀掩码和分数](fresh_draws.npz)']
    path=OUT/'README.md'
    body='\n'.join(lines)+'\n'
    if path.exists():
        require(path.read_text()==body,'Changed report')
    else:
        atomic_write_text(path,body)
    store_result(OUT/'completion.json',dict(design=DESIGN,panels={s:digest(v) for s,v in files.items()},report=digest(path)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('train','fresh','report'))
    args=cli.parse_args()
    report() if args.stage=='report' else run(args.stage)
