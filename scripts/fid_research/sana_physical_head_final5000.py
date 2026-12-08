"""Evaluate a frozen, FID-trained SANA terminal output matrix on the common MJHQ5000 panel."""
import argparse
from copy import deepcopy
import csv
import fcntl
from io import StringIO
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import load_file

from atomic_metadata import atomic_write_text
from pixart_scope_baselines400 import timing_order, validate_timing
from plot_sana_head_final import common_cohort
from publish_sana_exact_bias import release_source
import sana_blend_image_holdout as observed
import sana_physical_head_capture as trained
from sana_masked_kv_final5000 import estimates
import sana_public_velocity_final5000 as donor_study
from search_gains import record
from verify_deployment_table import verify as verify_point
from verify_sana_physical_head_fid import verify as verify_parent

cap = trained.cap
head, study = cap.head, donor_study.study
ROOT, PARENT = trained.ROOT, trained.OUT
OUT = PARENT.parent / 'physical_head_final5000_v1'
DONOR = donor_study.archived.public.OUT
ARMS = ('stock', 'candidate')
PANEL = 'sana_physical_head5000'
GATE = '92203219d9a6d60978fcec9f9cabfed2128b07e62c9f1ce6c24f7edb3ca9a862'
read, require, digest, freeze = head.read, head.require, head.digest, head.freeze


def rel(path):
    return str(path.resolve().relative_to(ROOT))


def prepare():
    gatefile = OUT/'gate.json'
    gate = read(gatefile)
    require(digest(gatefile) == GATE and all(digest(ROOT/p) == h for p,h in gate['sources'].items()),
            'Changed final allocation, frozen head or upstream protocol')
    parent = read(PARENT/'protocol.json')
    env = read(cap.PARENT)
    base = read(donor_study.OUT/'protocol.json')
    plan = {k:base[k] for k in ('panel','physical','reference_sha256','group_assignments_sha256','common_protocol_sha256',
                               'stock_protocol_sha256','stock_decision_sha256','settings','gen_tf32','wheel','scorer','gpu')}
    require(parent['settings'] == env['settings'] == plan['settings'] and env['tf32'] == plan['gen_tf32']
            and env['stock_transformer'] == plan['physical']['released'] and env['wheel'] == plan['wheel']
            and env['scorer'] == plan['scorer'] == study.policy() and parent['native_projections'] == 160
            and parent['stock_head_words'] == env['stock_head_words'], 'Physical-head training and released donor settings differ')
    rows, labels = common_cohort(sys.modules[__name__], plan, donor_study.archived.public.COMMON)
    identity = head.panels.identities(rows, [])
    for path in (cap.OUT/'train120.json', cap.midpoint.CONFIRM):
        head.panels.no_overlap(identity, head.panels.identities(read(path), []), rel(path))
    choice = read(PARENT/'selection.json')
    proposal = read(PARENT/'proposal.json')
    require(choice['protocol'] == digest(PARENT/'protocol.json') and choice['proposal'] == digest(PARENT/'proposal.json')
            and proposal['candidate'] == digest(PARENT/'candidate_head.safetensors')
            and proposal['words']['bias'] == parent['stock_head_words']['bias'], 'Changed frozen endpoint')
    files = [Path(__file__), Path(trained.__file__), Path(trained.geom.__file__), Path(observed.__file__),
             Path(donor_study.archived.__file__), *(Path(f.__code__.co_filename) for f in
             (common_cohort, estimates, study.measure, study.benchmark, verify_point, verify_parent, release_source,
              cap.baseline.native_pipe, cap.midpoint.prepare_device, trained.generate_one))]
    plan.update(gate=GATE, source_files={rel(p):digest(p) for p in files}, head=proposal['words'], stock=parent['stock_head_words'],
                candidate_weights=proposal['candidate'], parent_selection=digest(PARENT/'selection.json'),
                parent_protocol=digest(PARENT/'protocol.json'), timing_order=study.objhash(timing_order(rows,ARMS)),
                source_wheel=env['wheel'], groups=study.objhash(labels.tolist()))
    freeze(OUT/'protocol.json',plan)
    return rows,plan


def disposition(sel, hold):
    require(sel['winner'] in ARMS and set(sel['scores']) == set(ARMS) and np.isfinite(list(sel['scores'].values())).all(),
            'Invalid training scores')
    if sel['winner'] == 'stock':
        require(hold['new_ordinary_pngs'] == 0 and hold['winner'] == 'stock', 'Unexpected evaluated arms')
        return dict(promote=False,reason='stock_selected',delta400=None,ratio400=None)
    require(sel['scores']['candidate'] < sel['scores']['stock'] and hold['new_ordinary_pngs'] == 800
            and set(hold['scores']) == set(hold['median_seconds']) == set(ARMS), 'Invalid measured gate')
    scores, seconds = hold['scores'],hold['median_seconds']
    require(np.isfinite(list(scores.values()) + list(seconds.values())).all() and min(seconds.values()) > 0,
            'Invalid holdout scores or latency')
    delta = scores['candidate'] - scores['stock']
    ratio = seconds['candidate'] / seconds['stock']
    promote = delta < 0 and ratio <= 1.05
    require(abs(hold['delta']-delta) <= 1e-7 and hold['latency_ratio'] == ratio and hold['promoted'] == promote,
            'Holdout decision differs from its ordinary measurements')
    return dict(promote=promote,reason='advanced' if promote else 'fid400' if delta >= 0 else 'latency400',
                delta400=delta,ratio400=ratio)


def gate(full=False):
    if full:
        verify_parent('confirmation')
    sel, hold = read(PARENT/'selection.json'), read(PARENT/'confirmation.json')
    require(hold['protocol'] == sel['protocol'] == digest(PARENT/'protocol.json')
            and hold['selection'] == digest(PARENT/'selection.json'), 'Unbound ordinary holdout')
    choice = dict(**disposition(sel,hold), protocol=digest(OUT/'protocol.json'), selection=hold['selection'],
                  confirmation=digest(PARENT/'confirmation.json'), candidate=digest(PARENT/'candidate_head.safetensors'))
    if full:
        freeze(OUT/'decision.json',choice)
    else:
        require(read(OUT/'decision.json') == choice,'Changed prospective decision')
    return choice


def trace(plan):
    return dict(calls=20, stock_calls=19, candidate_call=20, selected=plan['head'], stock=plan['stock'])


class Deployment:
    def __init__(self, plan):
        cap.midpoint.prepare_device()
        env = read(cap.PARENT)
        require(head.stock.release_identity() == plan['physical']['released'] and head.fit.cap.repeat.wheel() == plan['wheel'],
                'Different native transformer or wheel')
        self.pipe = cap.baseline.native_pipe(env)
        self.stock = self.pipe.transformer.proj_out
        candidate = deepcopy(self.stock)
        candidate.load_state_dict(load_file(str(PARENT/'candidate_head.safetensors')),strict=True)
        require(head.word_ids(self.stock.state_dict()) == plan['stock'] and head.word_ids(candidate.state_dict()) == plan['head'],
                'Different resident BF16 matrices')
        self.wrapper = trained.geom.TerminalHead(self.stock,candidate).eval()
        self.expected = {'candidate':trace(plan)}
        self.active = None

    def activate(self, arm):
        require(arm in ARMS, 'Unknown SANA deployment')
        self.active = arm
        self.pipe.transformer.proj_out = self.stock if arm == 'stock' else self.wrapper

    def image(self, arm, row):
        require(arm == self.active, 'Wrong active SANA deployment')
        self.wrapper.calls = 0
        output = trained.generate_one(self.pipe,'sana',row,1024,20)
        require(self.wrapper.calls == (20 if arm == 'candidate' else 0),'Wrong number of routed physical head calls')
        if arm == 'candidate':
            self.trace = dict(self.expected[arm], calls=self.wrapper.calls)
        return output

    def restore(self):
        self.pipe.transformer.proj_out = self.stock


def quality(rows, plan, *, replay):
    stock, real, donor = donor_study.archived.released(rows,plan)
    embeddings = head.panels.embeddings(rows,encode=False)
    require(embeddings == donor['embeddings_sha256'],'Changed cached text embeddings')
    folder = OUT/'ordinary'
    freeze(OUT/'execution.json',dict(protocol=digest(OUT/'protocol.json'),decision=digest(OUT/'decision.json'),
            donor=donor['stock_completion_sha256'],stock_run=donor['run'],embeddings=embeddings,expected=trace(plan)))
    run = digest(OUT/'execution.json')
    live = None if replay else Deployment(plan)
    try:
        observer = None if replay else observed.ObservedImages(live,folder,run)
        banks,ordinary = study.measure(folder,rows,['candidate'],run,plan['scorer'],observer)
    finally:
        if live is not None:
            live.restore()
    calls = observed.observations(folder,rows,{'candidate':trace(plan)},run,[])
    require(calls['n'] == len(rows) == ordinary['n'] == 5000 and np.array_equal(banks['reference'],real),
            'Different physical cohort or reference features')
    stats = estimates({'stock':stock,'candidate':banks['candidate']},real,study.groups(rows),dict(selected='candidate',baseline='stock'))
    head.verify_numbers(stats['scores']['stock'],donor['score'])
    require(abs(stats['scores']['candidate']['fid'] - ordinary['scores']['candidate']['fid']) < 1e-5,
            'Independent candidate FID disagrees')
    head.store_result(OUT/'quality.json',dict(run=run,n=len(rows),decision=digest(OUT/'decision.json'),donor=donor,
                      observations=calls,ordinary=ordinary,statistics=stats))


def time_arms(rows, plan, *, replay):
    q = read(OUT/'quality.json')
    require(q['run'] == digest(OUT/'execution.json') and q['decision'] == digest(OUT/'decision.json') and q['n'] == 5000,
            'Changed final quality execution')
    bound = dict(quality=digest(OUT/'quality.json'),decision=digest(OUT/'decision.json'),arms=list(ARMS),order=plan['timing_order'])
    clock, session = OUT/'latency.json',OUT/'timing_session.json'
    if not clock.exists():
        require(not replay, 'Missing final measured clock')
        process = head.process_id()
        require(process not in q['observations']['processes'], 'Quality and timing must use separate sessions')
        record(session,dict(**bound,process=process))
        live = Deployment(plan)
        try:
            study.benchmark(OUT,live,rows,list(ARMS),digest(session))
        finally:
            live.restore()
    data = read(session)
    require(data == dict(**bound,process=data['process']) and len(data['process']) == 3
            and data['process'] not in q['observations']['processes'], 'Wrong timing session')
    raw = read(clock)
    validate_timing(raw,list(ARMS),rows,digest(session),timing_order(rows,ARMS))
    med = raw['median_seconds']
    freeze(OUT/'completion.json',dict(status='measured',new_images=5000,reused_images=5000,warmups=6,timed=20,
           decision=bound['decision'],quality=bound['quality'],clock=digest(clock),timing_session=digest(session),
           ratio=med['candidate']/med['stock']))
    return raw


def table(report, clock):
    released = release_source()
    rows = [released]
    require(released['generated_sha256'] == report['donor']['feature_sha256']['stock']
            and released['reference_sha256'] == report['donor']['feature_sha256']['reference'],'Wrong release source')
    for arm in ARMS:
        times = [s['seconds'] for s in clock['samples'][arm]]
        row = dict(released,protocol=PANEL,method=arm,fid=report['statistics']['scores'][arm]['fid'],
                   seconds=clock['median_seconds'][arm],min_seconds=min(times),max_seconds=max(times),calls=len(times),
                   score_source=rel(OUT/'quality.json'),score_sha256=digest(OUT/'quality.json'),fid_key=f'statistics/scores/{arm}/fid',
                   timing_source=rel(OUT/'latency.json'),timing_sha256=digest(OUT/'latency.json'),samples_key='samples/'+arm)
        if arm == 'candidate':
            folder, hashes = OUT/'ordinary/features',report['ordinary']['feature_sha256']
            row.update(generated=rel(folder/'candidate.npz'),generated_sha256=hashes['candidate'],
                       reference=rel(folder/'reference.npz'),reference_sha256=hashes['reference'])
        verify_point(row)
        rows.append(row)
    buffer = StringIO(newline='')
    writer = csv.DictWriter(buffer,fieldnames=list(released),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def publish(choice):
    end = read(OUT/'completion.json')
    lines = ['# SANA 末步输出头的统一 MJHQ5000 终评','',
             '在 120 条 MJHQ 训练提示上直接优化生成图像的 FID，选出末步物理 BF16 输出矩阵。']
    if choice['delta400'] is not None:
        lines += ['',f"同一冻结权重在独立 400 条提示上的 ΔFID400 为 {choice['delta400']:+.6f}，候选与发行版中位延迟比为 {choice['ratio400']:.6f}。"]
    if choice['promote']:
        q, raw = read(OUT/'quality.json'),read(OUT/'latency.json')
        atomic_write_text(OUT/'deployment_sources.csv',table(q,raw))
        delta = q['statistics']['contrasts']['selected_minus_baseline']
        lo, hi = delta['approximate_t95']
        lines += ['', '单图 1024×1024，20 步，CFG 4.5。生成了 5,000 张候选图像，复用同协议下的 5,000 张发行版图像。',
                  '', '| 原生 NVFP4 部署 | FID5000 | 同场端到端中位秒数 |','| --- | ---: | ---: |']
        for arm in ARMS:
            lines += [f"| {arm} | {q['statistics']['scores'][arm]['fid']:.6f} | {raw['median_seconds'][arm]:.6f} |"]
        lines += ['',f"候选减发行版 ΔFID 为 {delta['delta']:+.6f}，十个类别平衡删组的近似 95% 区间为 [{lo:+.6f}, {hi:+.6f}]。"
                   f"候选与发行版中位延迟比为 {end['ratio']:.6f}。计时含缓存文本嵌入至 PIL 图像，两组各预热三次、同步计时十次。",
                  '', '[FID、特征与耗时来源](deployment_sources.csv) · [配对统计](quality.json) · [同场计时](latency.json)']
    else:
        require(not any((OUT/p).exists() for p in ('execution.json','ordinary','quality.json','timing_session.json','latency.json','deployment_sources.csv')),
                'Unexpected allocations after closed gate')
        lines += ['', '该权重未达到事先登记的 FID 或延迟晋级条件。本轮新增终评图像、预热、计时均为零。[晋级判定](decision.json)']
    lines += ['', '[冻结的终评协议](gate.json) · [训练与独立确认](../physical_head_fid_v1/README.md)']
    atomic_write_text(OUT/'report.md','\n'.join(lines)+'\n')
    freeze(OUT/'publication.json',dict(completion=digest(OUT/'completion.json'),report=digest(OUT/'report.md'),
           sources=digest(OUT/'deployment_sources.csv') if choice['promote'] else None))
    atomic_write_text(OUT/'verified.sha256',digest(OUT/'completion.json')+'  '+rel(OUT/'completion.json')+'\n')


def run(stage):
    rows, plan = prepare()
    if stage == 'prepare':
        return
    choice = gate(full=stage in ('gate','verify'))
    if not choice['promote']:
        freeze(OUT/'completion.json',dict(status='closed',reason=choice['reason'],new_images=0,reused_images=0,
               warmups=0,timed=0,decision=digest(OUT/'decision.json')))
    elif stage == 'quality':
        quality(rows,plan,replay=(OUT/'quality.json').is_file())
    elif stage == 'time':
        time_arms(rows,plan,replay=False)
    if stage == 'verify':
        require((OUT/'completion.json').exists(), 'Missing measured completion')
        if choice['promote']:
            quality(rows,plan,replay=True)
            time_arms(rows,plan,replay=True)
        publish(choice)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','gate','quality','time','verify'))
    with (OUT/'.lock').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        run(cli.parse_args().stage)
