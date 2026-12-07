"""Replay the anchored SANA FID400 feature extraction in the verified physical control order."""
import argparse
import fcntl
from itertools import combinations
from pathlib import Path

import numpy as np

import sana_anchored_head_confirm as original
from atomic_metadata import atomic_write_text

ROOT, ORIGINAL = original.ROOT, original.FOLDER
OUT = original.OUT/'reference_reconciliation'
CHANNEL = ROOT/'results/sana/mjhq_channel_gradient_v1/confirm/features/reference.npz'
ORDER = ('stock','matched','reference','anchored')
DESIGN = 'f88d9e5d4dfc61eedcd57f1bf055e3f2db3ca36d65a2a346133b607a2e520765'
CHANNEL_SHA = 'b3be6182f2fc5f1699ada8892123f4e985612e131617267402bfa3f83177ba1d'
PARENT_SHA = '25ff7824a4629f515d03823f0a09e12a78db0f3079e9bd3ff199e72cc5b97f87'
read, digest, require = original.read, original.digest, original.require


def register():
    parent = original.PARENT/'confirm400/features.npz'
    require(digest(OUT/'design.md') == DESIGN and digest(CHANNEL) == CHANNEL_SHA
            and digest(parent) == PARENT_SHA, 'Changed reference reconciliation sources')
    sources = (Path(__file__), Path(original.__file__), ROOT/'scripts/fid_research/sana_physical_head_confirm.py',
               Path(original.phys.__file__), Path(original.cfg.__file__), Path(original.phys.old.save_bank.__code__.co_filename),
               Path(original.study.policy.__code__.co_filename), Path(original.phys.gaussian_fid.__code__.co_filename),
               Path(original.phys.ImageEvaluator.fid_features.__code__.co_filename),
               Path(original.phys.score_precision.__wrapped__.__code__.co_filename))
    pin = dict(design=DESIGN, parent_bank=PARENT_SHA, channel_bank=CHANNEL_SHA, order=list(ORDER),
               original_protocol=original.PLAN, original_implementation=digest(original.OUT/'confirm_implementation.json'),
               sources={original.rel(p):digest(p) for p in sources})
    original.freeze(OUT/'implementation.json',pin)
    return digest(OUT/'implementation.json')


def check_discrepancy(source, channel, parent):
    require(source.dtype == parent.dtype == channel.dtype == np.float32 and source.shape == parent.shape == channel.shape
            and np.isfinite(source).all() and np.isfinite(parent).all(), 'Different reference shape, precision or range')
    require(np.array_equal(source,channel) and np.flatnonzero(np.any(source!=parent,axis=1)).tolist() == list(range(8)),
            'Original reference does not show the registered first-batch discrepancy')


def inputs():
    seal = register()
    rows,spec = original.prepare()
    plan,run = original.bind(rows,spec)
    require(plan['new_images']==400 and (ORIGINAL/'quality.json').is_file(), 'Missing original completed anchored deployment')
    quality = original.quality(rows,spec,plan,run,replay=True)
    parent = original.parent_features(rows,plan)
    ids = [r['id'] for r in rows]
    with np.load(CHANNEL,allow_pickle=False) as archived:
        require(archived['ids'].tolist()==ids,'Different channel reference row order')
        check_discrepancy(quality['reference'], archived['features'],parent['reference'])
    target = dict(parent,anchored=quality['anchored'])
    paths = {a:[original.phys.LOCAL/'confirm400'/k/(r['filename']+'.png') for r in rows]
             for a,k in [('stock','stock'),('matched','candidate')]}
    paths['reference'] = [Path(r['reference_image']) for r in rows]
    paths['anchored'] = [ORIGINAL/'ordinary/images/anchored'/(r['filename']+'.png') for r in rows]
    ancestry = dict(implementation=seal,execution=run,quality=digest(ORIGINAL/'quality.json'),donor=plan['donor'],
                    ids=original.study.objhash(ids),groups=spec['confirm']['groups_sha256'],
                    jpeg=spec['confirm']['references_sha256'],scorer=spec['scorer'])
    return rows,plan,ancestry,target,paths


def verify_replay(banks, target):
    require(set(banks)==set(target)==set(ORDER), 'Missing replay arm')
    for arm in ORDER:
        matrix = banks[arm]
        require(matrix.dtype==target[arm].dtype==np.float32 and np.isfinite(matrix).all()
                and np.array_equal(matrix,target[arm]), 'Different parent-order extraction for '+arm)


def replay(generate, rows, ancestry, target, paths):
    path = OUT/'features.npz'
    ids = [r['id'] for r in rows]
    if generate and not path.exists():
        original.phys.cap.midpoint.prepare_device()
        require(original.study.policy()==ancestry['scorer'], 'Different deployed Inception scorer')
        with original.phys.score_precision():
            ev=original.phys.ImageEvaluator(device='cuda',batch_size=8)
            banks={arm:ev.fid_features(paths[arm]) for arm in ORDER}
        verify_replay(banks,target)
        original.phys.old.save_bank(path,ids=np.asarray(ids),**banks)
    require(path.is_file(),'Missing completed extraction replay')
    with np.load(path,allow_pickle=False) as f:
        require(set(f.files)=={'ids',*ORDER} and f['ids'].tolist()==ids,'Different replay cohort')
        banks={a:f[a] for a in ORDER}
    verify_replay(banks,target)
    receipt = dict(**ancestry,features=digest(path),order=list(ORDER),
                   original_reference=digest(ORIGINAL/'ordinary/features/reference.npz'),
                   original_anchored=digest(ORIGINAL/'ordinary/features/anchored.npz'),
                   reference_different_rows=list(range(8)))
    if not generate:
        require((OUT/'extraction.json').is_file(),'Missing extraction receipt')
    original.freeze(OUT/'extraction.json',receipt)
    return banks


def summarize(rows,plan,ancestry,banks):
    times=original.clock(rows,plan,ancestry['execution'],replay=True)
    table=original.cfg.sample_scores(banks,original.study.groups(rows),original.ARMS)
    independent={a:original.phys.gaussian_fid(banks[a],banks['reference']) for a in original.ARMS}
    original.head.verify_numbers(independent,table[0])
    pairs={a+'_minus_'+b:original.cfg.contrast(table,{a:1,b:-1}) for b,a in combinations(original.ARMS,2)}
    old=read(original.PARENT/'confirmation.json')
    original.head.verify_numbers([table[0]['stock'],table[0]['matched']],[old['scores']['stock'],old['scores']['candidate']])
    contrast=pairs['matched_minus_stock']
    original.head.verify_numbers([contrast['value'],contrast['t95'],contrast['deleted']],[old['delta'],old['t95'],old['deleted']])
    return dict(n=len(rows),original_quality=ancestry['quality'],extraction=digest(OUT/'extraction.json'),
                original_clock=digest(ORIGINAL/'clock.json'),donor=plan['donor'],independent_fid=independent,
                fids=table[0],deleted=table[1:],contrasts=pairs,median_seconds=times,new_images=0,
                original_new_images=plan['new_images'],qualifies_new_anchored5000=original.eligible(plan,table[0],times))


def report(result):
    lines=['# SANA 物理输出头的普通图像 FID400','',
           '使用父实验相同顺序重新提取特征，复现了对照组、400 张真实 JPEG 和 FD520 头普通生成图的特征。'
           '原提取的真实矩阵只在首批八张上有差异。三组共用父实验真实参考，延迟来自原三组交错计时。'
           '确认面板同时用于此前的 SANA 开发实验，两个对照组沿用父实验的普通生成图。','',
           '| 物理输出头 | FID400 | 中位秒数 |','| --- | ---: | ---: |']
    for a,label in [('stock','发行版'),('matched','配对 FID120 拟合头'),('anchored','FD520 拟合头')]:
        lines.append(f"| {label} | {result['fids'][a]:.6f} | {result['median_seconds'][a]:.6f} |")
    lines+=['','| 配对比较 | ΔFID400 | 95% 删组区间 |','| --- | ---: | --- |']
    for key,c in result['contrasts'].items():
        lo,hi=c['t95']
        lines.append(f"| {key} | {c['value']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |")
    lines+=['','FD520 头取得 FID5000 资格。' if result['qualifies_new_anchored5000'] else 'FD520 头未取得 FID5000 资格。']
    return '\n'.join(lines)+'\n'


def run(stage):
    if stage=='register':
        register()
        return
    original.verify_parent('confirmation')
    rows,plan,ancestry,target,paths=inputs()
    banks=replay(stage=='extract',rows,ancestry,target,paths)
    if stage=='extract':
        return
    result_path=OUT/'result.json'
    report_path=OUT/'report.md'
    done=OUT/'completion.json'
    if stage=='verify':
        require(all(p.is_file() for p in [result_path,report_path,done]),'Missing published reconciliation')
    original.head.store_result(result_path,summarize(rows,plan,ancestry,banks))
    result=read(result_path)
    body=report(result)
    if report_path.exists():
        require(report_path.read_text()==body,'Changed published report')
    else:
        atomic_write_text(report_path,body)
    original.freeze(done,dict(result=digest(result_path),report=digest(report_path),extraction=digest(OUT/'extraction.json'),
                              implementation=ancestry['implementation'],qualifies_new_anchored5000=result['qualifies_new_anchored5000']))
    if stage=='verify':
        atomic_write_text(OUT/'verified.sha256',digest(done)+'  '+original.rel(done)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('register','extract','evaluate','verify'))
    with (OUT/'.lock').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        run(cli.parse_args().stage)
