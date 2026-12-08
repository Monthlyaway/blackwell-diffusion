"""Conditional single-session native timing of the folded expected-FID and older T5 policies."""
import argparse
from datetime import datetime, timezone
import fcntl
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from atomic_metadata import atomic_write_text
import flux_policy_rb_explore_confirm as quality
import flux_schnell_context_native as native
from flux_lite_qkv_protocol import seal
from single_image_io import atomic_save_png

ROOT, STUDY = quality.ROOT, quality.OUT
OUT = STUDY/'native_clock'
RESULT = STUDY/quality.RESULT
DESIGN = 'ac68e3a4f314f439f6b26e67a3015eebb768eaee1180428a0cf864add6038cf7'
NATIVE = '6aef2c580c7c7e38dd396948ad4263e02ca84118b0a8d7ed7b614d6440948d8f'
ARMS = ['unit','challenger','t5','rb']
POLICIES = ('t5','rb')
read, digest, require, ctx = quality.read, quality.digest, quality.require, quality.ctx


def chosen_probes(rb,t5):
    require(len(rb)==len(t5)>0 and all(type(v) is bool for v in [*rb,*t5]), 'Malformed development masks')
    first={}
    for i,pair in enumerate(zip(rb,t5,strict=True)):
        first.setdefault(pair,i)
    return sorted(first.values())


def online_cost_model(model,arm):
    # The reused native dispatcher installs high strictly for a negative cost.
    # The expected-FID model uses a positive logit, including its intercept.
    require(arm in POLICIES,'Unknown adaptive arm')
    w,b=quality.prior.weights(model)
    sign=-1. if arm=='rb' else 1.
    return dict(weights=sign*w,intercept=sign*b)


def conditions(rows,indices,rb,t5,old,dev):
    records={}
    for i in indices:
        row=rows[i]
        text=ctx.read_text('schnell',row,rb['checkpoint']['source'])
        raw=text['prompt_embeds'][0]
        mean=raw.mean(dim=0,dtype=torch.float64).numpy()[None,:]
        mask,logit=quality.prior.hard(mean,rb['folded'])
        cost=float(ctx.policy.response(mean,t5['folded'])[0])
        wordsha=ctx.array_hash(raw.view(torch.uint16).numpy())
        previous=old['conditions']['rows'][i]
        require(previous['id']==row['id'] and previous['t5_bf16_sha256']==wordsha
                and previous['cache_key']==ctx.encoder_cache_key(row) and bool(mask[0])==dev['rb_high'][i]
                and (cost<0)==old['adaptive'][i] and abs(cost-old['predicted_cost'][i])<1e-8, 'Offline route or T5 bytes changed')
        cache=ROOT/'artifacts/embeddings/flux'/(previous['cache_key']+'.pt')
        records[row['id']]=dict(seed=row['seed'],file_sha256=digest(cache),t5_bf16_sha256=wordsha,
                                rb=dict(high=bool(mask[0]),cost=-float(logit[0])),t5=dict(high=cost<0,cost=cost))
    return records


def register():
    proto=OUT/'protocol.json'
    if not proto.exists():
        require(not RESULT.exists() and not (quality.donor.OUT/'confirmation.json').exists(),
                'Register this clock before the prospective result')
    original=STUDY/quality.REG
    deployed=native.OUT/'native_protocol.json'
    require(digest(original)==DESIGN and digest(deployed)==NATIVE,'Changed fixed confirmation or original native clock')
    spec=read(original)
    oldspec=read(deployed)
    for entries in (spec['source_sha256'],spec['development'],oldspec['sources']):
        require(all(digest(ROOT/k)==v for k,v in entries.items()),'Changed original registered input')
    design=read(native.DESIGN)
    rb=read(STUDY/'selection.json')
    dev=read(STUDY/'development256.json')
    t5=read(quality.prior.T5)['models']['schnell']
    old=read(ctx.OUT/'routes_schnell.json')
    rows=read(native.EXPLORE)
    require(rb['checkpoint']==spec['checkpoint']==t5['checkpoint'] and rb['folded']==spec['folded']
            and dev['selection']==digest(STUDY/'selection.json') and dev['eligible_2000'] is True
            and old['selection']==digest(quality.prior.T5) and old['manifest']==digest(native.EXPLORE)
            and len(rows)==256 and [r['id'] for r in rows]==dev['ids']==old['ids'],
            'Changed historical prompts, fitted policies or confirmation gate')
    probes=chosen_probes(dev['rb_high'],old['adaptive'])
    refs=conditions(rows,sorted(set(range(13))|set(probes)),rb,t5,old,dev)
    for arm in POLICIES:
        require({refs[r['id']][arm]['high'] for r in rows[3:13]}=={False,True},'Missing endpoint among timed rows')
    dist=distribution('nunchaku')
    require(all(digest(Path(dist.locate_file(p)))==h for p,h in oldspec['wheel'].items()),
            'Different deployed Nunchaku wheel')
    sources=[Path(__file__),original,deployed,STUDY/'selection.json',STUDY/'development256.json',
             quality.prior.T5,ctx.OUT/'routes_schnell.json',native.DESIGN,native.EXPLORE,
             Path(quality.__file__),Path(quality.prior.__file__),Path(atomic_write_text.__code__.co_filename)]
    plan=dict(registered_utc=read(proto)['registered_utc'] if proto.exists() else datetime.now(timezone.utc).isoformat(),
        files={quality.prior.rel(p):digest(p) for p in sources},checkpoint=oldspec['checkpoint'],custom=oldspec['custom'],
        wheel=oldspec['wheel'],scorer='The upstream FID2000 uses existing ordinary PNGs; this session measures fresh inference latency only.',
        gate='Only RB FID2000 strictly below custom unit, high, and old T5. Otherwise zero new native calls.',
        arms=ARMS,steps=4,resolution=1024,guidance=0.,tokens=256,native_groups=304,ff_groups=152,
        conditions=refs,clock_ids=[r['id'] for r in rows[:13]],clock_order=native.clock.timing_order(rows,ARMS),
        probe_indices=probes,probe_rule='First historical row per observed (RB,T5) pair, ordered by manifest index. Both policies start from the opposite endpoint and all 152 resident FF targets are checked after the actual call.',
        timed='One resident custom rank32 model. Three warmups and ten synchronized cached-embedding-to-PIL calls per arm. Both adaptive heads reduce all BF16 T5 tokens in FP64, compute their frozen cost and copy the endpoint every call inside the timer. Static installation, readback, PNG saving and text encoding are outside. No pixel-equality criterion.')
    seal(proto,plan)
    return plan,design,rows,rb,t5


def gate_value(result):
    stats=result['statistics']['scores']
    require(result['eligible'] is True and result['scored_rows']==2000 and result['new_generated_images']==0
            and result['measured_latency'] is None and set(stats)=={'unit','challenger','t5','rb','clip','official'}
            and np.isfinite(list(stats.values())).all(), 'Incomplete ordinary endpoint-reuse evaluation')
    promote=quality.prior.clock_gate(stats)
    require(result['timing_eligible'] is promote,'Different preregistered FID2000 timing gate')
    return promote


def gate(deep):
    require(RESULT.is_file(),'Awaiting completed prospective FID2000')
    if deep:
        # Recompute the producer outcome and authenticate source receipts, checked
        # feature matrices, rowwise chosen PNGs and frozen text-only routes.
        quality.run('confirm2000')
    result=read(RESULT)
    require(result['protocol']==DESIGN and result['routes']==digest(STUDY/quality.ROUTES)
            and result['source_receipts']=={quality.prior.rel(f/'confirmation.json'):digest(f/'confirmation.json')
                                            for f in (quality.donor.SHARED,quality.donor.OUT)},'Changed quality provenance')
    high=gate_value(result)
    decision=dict(protocol=digest(OUT/'protocol.json'),quality=digest(RESULT),routes=result['routes'],
                  timing_eligible=high,source_receipts=result['source_receipts'])
    if not deep:
        require((OUT/'gate.json').exists(),'Authenticate the FID2000 outcome before clocking')
    seal(OUT/'gate.json',decision)
    return high


class Deployment(native.Deployment):
    def __init__(self,design,rb,t5):
        super().__init__(design,t5)
        self.cost_models={a:online_cost_model(v['folded'],a) for a,v in [('rb',rb),('t5',t5)]}
        self.routes=[]

    def activate(self,arm):
        require(arm in ARMS,'Unknown timed method')
        self.policy_arm=arm
        if arm in POLICIES:
            self.model=self.cost_models[arm]
        super().activate('adaptive' if arm in POLICIES else arm)

    def image(self,arm,row):
        require(self.policy_arm==arm,'Different installed policy')
        routed=arm in POLICIES
        image=super().image('adaptive' if routed else arm,row)
        if routed:
            self.routes.append(dict(self.last_route,arm=arm,seed=row['seed']))
        return image


def route_check(observed,row,arm,refs,*,smoke=False):
    expect=refs[row['id']]
    ref=expect[arm]
    require(observed['arm']==arm and observed['seed']==expect['seed']==row['seed'],'Changed policy arm/seed')
    native.check_route(observed,row,ref['high'],ref['cost'])
    if smoke:
        require(observed['t5_bf16_sha256']==expect['t5_bf16_sha256'],'Different physical cached T5 input')


def probes(trial,live,rows,plan):
    output=[]
    live.capture_condition=True
    for i in plan['probe_indices']:
        row=rows[i]
        for arm in POLICIES:
            high=plan['conditions'][row['id']][arm]['high']
            opposite='unit' if high else 'challenger'
            live.activate(opposite)
            live.activate(arm)
            im=live.image(arm,row)
            dispatch=live.routes[-1]
            route_check(dispatch,row,arm,plan['conditions'],smoke=True)
            target=live.gains.high if high else live.gains.unit
            require(len(live.gains.targets)==len(target)==152 and all(torch.equal(x,y) for x,y in zip(live.gains.targets,target,strict=True)),
                    'Actual resident FF factors differ from requested endpoint')
            png=trial/'probes'/arm/(row['filename']+'.png')
            png.parent.mkdir(parents=True,exist_ok=True)
            atomic_save_png(im,png)
            output.append(dict(**dispatch,prior_endpoint=opposite,readback_groups=152,png=quality.prior.rel(png),sha256=digest(png)))
    live.capture_condition=False
    live.routes.clear()
    return output


def measured(plan,design,rows,rb,t5):
    ident=native.session()
    trial=OUT/'sessions'/ident
    seal(trial/'execution.json',dict(session=ident,protocol=digest(OUT/'protocol.json'),gate=digest(OUT/'gate.json')))
    run=digest(trial/'execution.json')
    live=Deployment(design,rb,t5)
    seal(trial/'probes.json',probes(trial,live,rows,plan))
    native.clock.benchmark(trial,live,rows,ARMS,run)
    seal(trial/'routes.json',live.routes)
    seal(trial/'runtime.json',live.runtime())
    files={name:digest(trial/(name+'.json')) for name in ('execution','probes','latency','routes','runtime')}
    return dict(status='measured',session=ident,files=files,protocol=digest(OUT/'protocol.json'),
                gate=digest(OUT/'gate.json'),reused_fid2000=digest(RESULT),new_fid=None,
                fresh_probe_calls=2*len(plan['probe_indices']),warmup_calls=12,timed_calls=40)


def check_session(result,plan,rows):
    session=result['session']
    require(session==Path(session).name and session not in ('','.','..'),'Invalid timing session')
    trial=OUT/'sessions'/session
    files={name:digest(trial/(name+'.json')) for name in ('execution','probes','latency','routes','runtime')}
    require(result==dict(status='measured',session=session,files=files,protocol=digest(OUT/'protocol.json'),
                         gate=digest(OUT/'gate.json'),reused_fid2000=digest(RESULT),new_fid=None,
                         fresh_probe_calls=2*len(plan['probe_indices']),warmup_calls=12,timed_calls=40)
            and read(trial/'execution.json')==dict(session=session,protocol=result['protocol'],gate=result['gate']),
            'Changed measured timing sources')
    runtime=read(trial/'runtime.json')
    require(runtime['capability']==[12,0] and '5090' in runtime['gpu'] and runtime['ff_endpoint_bytes']>0
            and str(runtime['process'])==session.split('-')[-2], 'Different native session or backend')
    smokes=read(trial/'probes.json')
    expected=[(rows[i],a) for i in plan['probe_indices'] for a in POLICIES]
    for s,(row,a) in zip(smokes,expected,strict=True):
        route_check(s,row,a,plan['conditions'],smoke=True)
        png=trial/'probes'/a/(row['filename']+'.png')
        require(s['prior_endpoint']==('unit' if s['challenger'] else 'challenger') and s['readback_groups']==152
                and s['png']==quality.prior.rel(png) and s['sha256']==digest(png),'Different probe dispatch or pixels')
        with Image.open(png) as im:
            require(im.format=='PNG' and im.mode=='RGB' and im.size==(1024,1024),'Invalid fresh probe image')
            im.verify()
    raw=read(trial/'latency.json')
    order=native.clock.timing_order(rows,ARMS)
    require(order==plan['clock_order'] and plan['clock_ids']==[r['id'] for r in rows[:13]],'Changed clock order')
    native.clock.validate_timing(raw,ARMS,rows,files['execution'],order)
    expected=[(r,a) for r in rows[:13] for a in order[r['id']] if a in POLICIES]
    for event,(row,arm) in zip(read(trial/'routes.json'),expected,strict=True):
        route_check(event,row,arm,plan['conditions'])
    return raw['median_seconds']


def closed():
    require(not (OUT/'sessions').exists(),'Closed timing gate has fresh native session data')
    return dict(status='not_advanced',gate=digest(OUT/'gate.json'),protocol=digest(OUT/'protocol.json'),
                reused_fid2000=digest(RESULT),new_fid=None,fresh_probe_calls=0,warmup_calls=0,timed_calls=0)


def run(stage):
    plan,design,rows,rb,t5=register()
    if stage=='register':
        return
    path=OUT/'completion.json'
    eligible=gate(stage in ('gate','verify'))
    if not eligible:
        if stage=='verify':
            require(path.exists(),'Missing closed timing receipt')
        seal(path,closed())
    elif stage=='gate':
        return
    else:
        if stage=='verify':
            require(path.exists(),'Missing complete native clock')
        result=read(path) if path.exists() else measured(plan,design,rows,rb,t5)
        check_session(result,plan,rows)
        seal(path,result)
    if stage=='verify':
        atomic_write_text(OUT/'verified.sha256',digest(path)+'  '+quality.prior.rel(path)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','gate','time','verify'))
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        run(args.stage)
