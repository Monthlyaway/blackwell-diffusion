"""Confirm the prespecified larger-reference SANA head selection on ordinary native MJHQ400."""
import argparse
from copy import deepcopy
import fcntl
from itertools import combinations
from pathlib import Path
from statistics import median
import time

import numpy as np
from safetensors.torch import load_file
import torch

from atomic_metadata import atomic_write_text
from pixart_scope_baselines400 import validate_timing
import sana_blend_image_holdout as observed
import sana_cfg_image_fid as cfg
from sana_mjhq_channel_holdout_protocol import register as holdout_panel
import sana_physical_head_capture as phys
from search_gains import record
from verify_sana_physical_head_fid import verify as verify_parent

ROOT, PARENT = phys.ROOT, phys.OUT
OUT = PARENT.parent/'anchored_physical_head_v1'
FOLDER = OUT/'confirm400'
ARMS = ('stock','matched','anchored')
PLAN = 'a4343ac933e6adb3ef60482ff75aea618fc1f3a3dc053a1ecb48bb58c75ea1eb'
head, study = phys.cap.head, cfg.study
read, require, digest, freeze = head.read, head.require, head.digest, head.freeze


def rel(p):
    return str(p.resolve().relative_to(ROOT))


def clock_order(rows):
    return {r['id']:list(ARMS[i%3:]+ARMS[:i%3]) for i,r in enumerate(rows[:13])}


def prepare():
    p = OUT/'confirm_protocol.json'
    design = read(p)
    require(digest(p) == PLAN and all(digest(ROOT/f) == h for f,h in design['files'].items()),
            'Changed pre-registered holdout or fitted control')
    rows, spec = holdout_panel()
    files = (Path(__file__),Path(observed.__file__),Path(phys.geom.__file__),Path(verify_parent.__code__.co_filename),
             Path(cfg.__file__),Path(study.measure.__code__.co_filename),Path(phys.generate_one.__code__.co_filename),
             Path(validate_timing.__code__.co_filename))
    seal = dict(protocol=PLAN, sources={rel(f):digest(f) for f in files},
                parent_protocol=digest(phys.cap.OUT/'holdout_protocol.json'),manifest=spec['confirm']['manifest_sha256'],
                group_sha256=spec['confirm']['groups_sha256'],clock_order=study.objhash(clock_order(rows)),
                scorer=spec['scorer'],settings=spec['settings'],wheel=spec['wheel'],release=spec['stock_transformer'])
    freeze(OUT/'confirm_implementation.json',seal)
    return rows,spec


def weight_words():
    words = {}
    for name,path in [('stock',phys.STOCK),('matched',PARENT/'candidate_head.safetensors'),('anchored',OUT/'candidate_head.safetensors')]:
        values = load_file(str(path),device='cpu')
        require(set(values) == {'weight','bias'} and values['weight'].shape == (32,2240) and values['bias'].shape == (32,)
                and all(v.dtype == torch.bfloat16 and torch.isfinite(v).all() for v in values.values()), 'Different physical head layout')
        words[name] = head.word_ids(values)
    require(words['stock'] == read(PARENT/'protocol.json')['stock_head_words'] and words['matched'] == read(PARENT/'proposal.json')['words']
            and words['matched'] != words['stock'] and len({v['bias'] for v in words.values()}) == 1,'Different fitted control or bias')
    return words


def selection(winner, scores, words):
    require(set(scores) == set(words) == set(ARMS) and all(np.isfinite([v['fd520'],v['fid120']]).all() for v in scores.values())
            and min(ARMS,key=lambda a:scores[a]['fd520']) == winner, 'Different FD520 winner or tie order')
    alias = next((a for a in ('stock','matched') if words[a] == words['anchored']),None)
    fresh = winner == 'anchored' and alias is None
    return dict(winner=winner,anchored_alias=alias,new_images=400 if fresh else 0,
                timed_arms=list(ARMS if fresh else ARMS[:2]),weights=words)


def bind(rows,spec):
    chosen,checked = OUT/'selection.json',OUT/'selection.verified.sha256'
    sel = read(chosen)
    require(checked.read_text().split() == [digest(chosen),rel(chosen)] and sel['protocol'] == digest(OUT/'protocol.json')
            and sel['candidate_sha256'] == digest(OUT/'candidate_head.safetensors') and sel['proposal'] == digest(OUT/'proposal.json')
            and read(OUT/'proposal.json')['candidate_sha256'] == sel['candidate_sha256']
            and read(OUT/'protocol.json')['comparison_order'] == list(ARMS), 'Unverified training selection or different head')
    plan = selection(sel['winner'],sel['scores'],weight_words())
    donor = read(PARENT/'confirmation.json')
    ex = read(PARENT/'confirm400/execution.json')
    require(donor['protocol'] == ex['protocol'] == digest(PARENT/'protocol.json') and donor['new_ordinary_pngs'] == 800
            and donor['selection'] == ex['selection'] == digest(PARENT/'selection.json') and ex['manifest'] == spec['confirm']['manifest_sha256']
            and ex['category_groups'] == head.panels.group_receipt(rows) and ex['native'] == spec['stock_transformer']
            and ex['wheel'] == spec['wheel'] and donor['features'] == digest(PARENT/'confirm400/features.npz')
            and donor['clock'] == digest(PARENT/'confirm400/latency.json'), 'Changed ordinary physical controls')
    plan.update(training=digest(chosen),size=len(rows),embeddings=ex['embeddings'],donor=digest(PARENT/'confirmation.json'),
                donor_generation=digest(PARENT/'confirm400/execution.json'),implementation=digest(OUT/'confirm_implementation.json'))
    freeze(FOLDER/'execution.json',plan)
    return plan,digest(FOLDER/'execution.json')


class Deployment:
    def __init__(self,plan):
        phys.cap.midpoint.prepare_device()
        env = read(phys.cap.PARENT)
        require(head.stock.release_identity() == env['stock_transformer'] and head.fit.cap.repeat.wheel() == env['wheel'],
                'Native weights or wheel changed')
        self.pipe = phys.cap.baseline.native_pipe(env)
        self.stock = self.pipe.transformer.proj_out
        self.heads = {}
        require(head.word_ids(self.stock.state_dict()) == plan['weights']['stock'],'Wrong resident stock head')
        for arm,path in [('matched',PARENT/'candidate_head.safetensors'),('anchored',OUT/'candidate_head.safetensors')]:
            h = deepcopy(self.stock)
            h.load_state_dict(load_file(str(path)),strict=True)
            require(head.word_ids(h.state_dict()) == plan['weights'][arm],'Changed resident head')
            self.heads[arm] = phys.geom.TerminalHead(self.stock,h).eval()
        self.expected = {'anchored':dict(calls=20,last_call=plan['weights']['anchored'],prefix=plan['weights']['stock'])}

    def activate(self, arm):
        self.active = arm

    def image(self, arm, row):
        require(arm == self.active,'Active arm differs')
        module = self.stock if arm == 'stock' else self.heads[arm]
        self.pipe.transformer.proj_out = module
        if arm != 'stock':
            module.calls = 0
        img = phys.generate_one(self.pipe,'sana',row,1024,20)
        require(arm == 'stock' or module.calls == 20,'Missing deployed head call')
        if arm == 'anchored':
            self.trace = dict(self.expected['anchored'],calls=module.calls)
        return img

    def restore(self):
        self.pipe.transformer.proj_out = self.stock


def quality(rows,spec,plan,run,*,replay):
    path = FOLDER/'quality.json'
    if plan['new_images'] == 0:
        require(not (FOLDER/'ordinary').exists(),'Unexpected new quality deployment')
        freeze(path,dict(run=run,new_images=0,alias=plan['anchored_alias']))
        return None
    folder = FOLDER/'ordinary'
    require(head.panels.embeddings(rows,encode=False) == plan['embeddings'],'Changed parent embeddings')
    live = None if replay else Deployment(plan)
    try:
        gen = None if replay else observed.ObservedImages(live,folder,run)
        banks, report = study.measure(folder,rows,['anchored'],run,spec['scorer'],gen)
    finally:
        if live is not None:
            live.restore()
    expected = {'anchored':dict(calls=20,last_call=plan['weights']['anchored'],prefix=plan['weights']['stock'])}
    observed_rows = observed.observations(folder,rows,expected,run,[])
    require(observed_rows['n'] == report['n'] == plan['new_images'] == 400,'Missing new ordinary trajectory')
    head.store_result(path,dict(run=run,new_images=400,ordinary=report,observations=observed_rows))
    return banks


def clock(rows,plan,run,*,replay):
    path = FOLDER/'clock.json'
    q = read(FOLDER/'quality.json')
    require(q['run'] == run and q['new_images'] == plan['new_images'], 'Different quality run')
    if plan['new_images'] == 0:
        prior = read(PARENT/'confirm400/latency.json')
        require(prior['execution'] == plan['donor_generation'] and prior['warmups'] == 3
                and set(prior['seconds']) == {'stock','candidate'}, 'Different measured parent clock')
        samples = {a:prior['seconds'][k] for a,k in zip(ARMS[:2],('stock','candidate'),strict=True)}
        require(all(len(v) == 10 and np.isfinite(v).all() and min(v) > 0 for v in samples.values()),'Invalid source timing samples')
        freeze(path,dict(run=run,reused_clock=digest(PARENT/'confirm400/latency.json'),new_calls=0,
                         median_seconds={a:median(v) for a,v in samples.items()}))
        return read(path)['median_seconds']
    order = clock_order(rows)
    if not path.exists():
        require(not replay, 'Missing measured three-arm clock')
        process = head.process_id()
        require(process not in q['observations']['processes'], 'Fresh clock session required')
        deployment = Deployment(plan)
        samples = {a:[] for a in ARMS}
        try:
            for i,row in enumerate(rows[:13]):
                for a in order[row['id']]:
                    deployment.activate(a)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    img = deployment.image(a,row)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter()-start
                    del img
                    if i >= 3:
                        samples[a].append(dict(id=row['id'],seed=row['seed'],seconds=elapsed))
        finally:
            deployment.restore()
        freeze(path,dict(run=run,new_calls=30,quality=digest(FOLDER/'quality.json'),process=process,warmup=3,timed=10,
                         order=order,samples=samples,median_seconds={a:median(e['seconds'] for e in v) for a,v in samples.items()}))
    t = read(path)
    require(t['quality'] == digest(FOLDER/'quality.json') and t['new_calls'] == 30 and len(t['process']) == 3
            and t['process'] not in q['observations']['processes'], 'Changed clock sessions or source quality')
    validate_timing(t,list(ARMS),rows,run,order)
    return t['median_seconds']


def parent_features(rows,plan):
    done = read(PARENT/'confirmation.json')
    require(digest(PARENT/'confirmation.json') == plan['donor'],'Donor confirmation changed')
    with np.load(PARENT/'confirm400/features.npz',allow_pickle=False) as f:
        require(f['ids'].tolist() == [r['id'] for r in rows] and np.array_equal(f['groups'],study.groups(rows)),
                'Parent FID rows differ')
        data = {'reference':f['reference'],'stock':f['stock'],'matched':f['candidate']}
    for arm,key in [('stock','stock'),('matched','candidate')]:
        for i,row in enumerate(rows):
            path = PARENT/'confirm400'/key/(row['filename']+'.json')
            png = phys.LOCAL/'confirm400'/key/(row['filename']+'.png')
            order = ['stock','candidate'] if not i%2 else ['candidate','stock']
            require(read(path) == dict(execution=plan['donor_generation'],id=row['id'],seed=row['seed'],order=order,
                                     arm=key,png=done['images'][key][i]) and digest(png) == done['images'][key][i],
                    'Reused ordinary deployment identity or PNG differs')
    require(all(v.shape == (len(rows),2048) and np.isfinite(v).all() for v in data.values()), 'Invalid held-out bank')
    return data


def eligible(plan,fids,seconds):
    if not plan['new_images']:
        return False
    return fids['anchored'] < min(fids['stock'],fids['matched']) and seconds['anchored']/seconds['stock'] <= 1.05


def evaluate(rows,spec,plan,run):
    banks = parent_features(rows,plan)
    new = quality(rows,spec,plan,run,replay=True)
    times = clock(rows,plan,run,replay=True)
    if new is not None:
        require(np.array_equal(new['reference'],banks['reference']), 'Different generated and parent reference index or extraction')
        banks['anchored'] = new['anchored']
    elif plan['anchored_alias'] is not None:
        banks['anchored'] = banks[plan['anchored_alias']]
        times['anchored'] = times[plan['anchored_alias']]
    arms = [a for a in ARMS if a in banks]
    table = cfg.sample_scores(banks,study.groups(rows),arms)
    independent = {a:phys.gaussian_fid(banks[a],banks['reference']) for a in arms}
    head.verify_numbers(independent,table[0])
    pairs = {a+'_minus_'+b:cfg.contrast(table,{a:1,b:-1}) for b,a in combinations(arms,2)}
    old = read(PARENT/'confirmation.json')
    head.verify_numbers([table[0]['stock'],table[0]['matched']],[old['scores']['stock'],old['scores']['candidate']])
    both = pairs['matched_minus_stock']
    head.verify_numbers([both['value'],both['t95'],both['deleted']],[old['delta'],old['t95'],old['deleted']])
    result = dict(n=400,plan=run,winner=plan['winner'],alias=plan['anchored_alias'],new_images=plan['new_images'],
            independent_fid=independent,fids=table[0],deleted=table[1:],contrasts=pairs,median_seconds=times,
            new_warmups=9 if new is not None else 0,new_timed_calls=30 if new is not None else 0,
            qualifies_new_anchored5000=eligible(plan,table[0],times),quality=digest(FOLDER/'quality.json'),
            clock=digest(FOLDER/'clock.json'),donor=plan['donor'])
    head.store_result(OUT/'confirm_result.json',result)
    return read(OUT/'confirm_result.json')


def publish(result):
    names = dict(stock='发行版',matched='配对 FID120 拟合头',anchored='FD520 拟合头')
    text = ['# SANA 物理输出头训练目标的独立 FID400 确认','',
            f"训练阶段按 520 张生成图对 2,500 张真实参考图的 FD 选中{names[result['winner']]}。"
            f"本次复用发行版与配对 FID120 拟合头的各 400 张普通生成图，共追加 {result['new_images']} 张。"
            '这 400 条提示与训练、锚点和训练真实参考图分开，其他 SANA 开发实验用过同一评测面板。','',
            '| 原生 NVFP4 配置 | 匹配 FID400 | 同场中位秒数 |','| --- | ---: | ---: |']
    for a in ARMS:
        if a in result['fids']:
            text.append(f"| {names[a]} | {result['fids'][a]:.6f} | {result['median_seconds'][a]:.6f} |")
    if result['alias']:
        text += ['',f"FD520 拟合头的 BF16 权重和偏置与{names[result['alias']]}逐值一致，复用该物理端点的数据。"]
    if 'anchored' not in result['fids']:
        text += ['', '独有的 FD520 物理头在训练选型中落选，留出阶段只测量已入选或已有的端点。']
    text += ['','| 配对比较 | ΔFID400 | 95% 删组区间 |','| --- | ---: | --- |']
    for a,c in result['contrasts'].items():
        left,right = a.split('_minus_')
        lo,hi = c['t95']
        text.append(f"| {names[left]}减{names[right]} | {c['value']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |")
    text += ['', '十次配对删组，每组同步删除各类别四条提示和对应参考图。每配置预热三次，计时十次，从缓存文本嵌入至生成 PIL 图像。'
             + ('本次在同一进程交错重测三组。' if result['new_images'] else '表中延迟复用父实验的同场实测。'),
             '', '独有的 FD520 物理头取得新一轮公共 FID5000 评测资格。' if result['qualifies_new_anchored5000']
                   else '本次选型未产生新的 FID5000 评测资格。',
             '', '[实测特征统计与判定](confirm_result.json) · [实测时钟](confirm400/clock.json) · [预登记协议](confirm_protocol.json)']
    path = OUT/'confirm_report.md'
    body = '\n'.join(text)+'\n'
    if path.exists():
        require(path.read_text() == body,'Published report differs from scores')
    else:
        atomic_write_text(path,body)
    freeze(OUT/'confirm_completion.json',dict(result=digest(OUT/'confirm_result.json'),report=digest(path),
            protocol=PLAN,new_images=result['new_images'],qualifies_new_anchored5000=result['qualifies_new_anchored5000']))


def run(stage):
    rows,spec = prepare()
    if stage == 'prepare':
        return
    if stage in ('generate','verify'):
        verify_parent('confirmation')
    plan,identity = bind(rows,spec)
    if stage == 'generate':
        quality(rows,spec,plan,identity,replay=(FOLDER/'quality.json').exists())
    elif stage == 'time':
        clock(rows,plan,identity,replay=False)
    else:
        if stage == 'verify':
            require((OUT/'confirm_completion.json').is_file(), 'Missing completed holdout')
        publish(evaluate(rows,spec,plan,identity))
        if stage == 'verify':
            p = OUT/'confirm_completion.json'
            atomic_write_text(OUT/'confirm.verified.sha256',digest(p)+'  '+rel(p)+'\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','generate','time','evaluate','verify'))
    with (OUT/'.confirm.lock').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        run(cli.parse_args().stage)
