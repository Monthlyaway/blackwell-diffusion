"""Ordinary deployment and matched clocks for the SANA image-FID gradient objective ablation."""
from contextlib import ExitStack
from itertools import permutations
from pathlib import Path
import time

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from sana_ff_image_eval import (LOCAL, ORDINARY, OUT, ROOT, bank, cap, contrast, digest, freeze, groups, prior,
                                read, require, scores_and_deletions, weight_record)

BLOCKS = {'gradient_vs_teacher':('teacher','gradient'), 'gradient_vs_stock':('stock','gradient')}
ORDERS = list(permutations(ORDINARY))


def route(arm):
    require(arm in ORDINARY, 'Unknown native arm')
    return ['stock']*20 if arm=='stock' else ['stock']*19+[arm]


class Deployment:
    """One immutable release handle and one alternate handle. Install the selected tensor before each request."""
    def __init__(self, weights):
        cap.midpoint.prepare_device()
        self.weights = weights
        self.pipe = prior.public_pipeline()
        self.stock = self.pipe.transformer.transformer_blocks[0]
        self.ups = {}
        for arm,info in weights.items():
            path = ROOT/info['file']
            require(weight_record(path)==info, 'Different ordinary BF16 UP')
            self.ups[arm] = load_file(str(path),device='cpu')[prior.KEY]
        self.switch = prior.alternate(self.pipe,self.ups['teacher'])
        require(self.switch.stock is self.stock and self.switch.alternate.m is not self.stock.m,
                'Alternate aliases stock native storage')
        self.loaded = 'teacher'

    def activate(self,arm):
        require(arm in self.weights, 'Unregistered ordinary arm')
        if arm!='stock' and self.loaded!=arm:
            self.switch.alternate.m.loadDict({prior.KEY:self.ups[arm].contiguous()},True)
            self.loaded = arm
        self.pipe.transformer.transformer_blocks[0] = self.stock if arm=='stock' else self.switch
        self.switch.calls = 0

    def observed_image(self,arm,row):
        calls = []
        with ExitStack() as stack:
            for tag,part in (('stock',self.stock),(arm,self.switch.alternate)):
                # Use a distinct sentinel for the unused alternate during a stock request.
                label = 'unused_alternate' if part is self.switch.alternate and arm=='stock' else tag
                hook = part.register_forward_pre_hook(lambda _module,_args,name=label:calls.append(name))
                stack.callback(hook.remove)
            image = self.plain_image(row)
        require(calls==route(arm), 'Incorrect observed 20-call native deployment')
        return image

    def plain_image(self,row):
        return cap.generate_one(self.pipe,'sana',row,1024,20)

    def check(self,arm):
        require(self.switch.calls==(0 if arm=='stock' else 20) and len(self.pipe.scheduler.timesteps)==20
                and self.pipe.scheduler.step_index==20 and self.pipe.guidance_scale==4.5,
                'Different native denoising schedule')
        require(self.pipe.transformer.transformer_blocks[0] is (self.stock if arm=='stock' else self.switch)
                and (arm=='stock' or self.loaded==arm),'Wrong active native handle')


def probe(live,arm,row,spec,run):
    """Check actual output of the installed alternate against the candidate's raw GEMM on its own realization."""
    live.activate(arm)
    native = live.switch.alternate
    kernel = prior.probe.native_weights()
    mode = read(prior.OUT/'smoke.json')['mode']
    image,state,evidence = prior.probe.observe(live.pipe,native,row,spec,kernel,live.ups[arm].to('cuda'),mode)
    live.check(arm)
    ff_stock = prior.probe.point_output(state,kernel,live.ups['stock'].to('cuda'))
    ff_alt = prior.probe.point_output(state,kernel,live.ups[arm].to('cuda'))
    changed = int(torch.count_nonzero(ff_alt!=ff_stock))
    require(changed>0 and evidence['ff']==cap.tensor_hash(ff_alt) and evidence['stock_rgb']==cap.rgb_hash(image),
            'Probe cannot distinguish physically loaded candidate from released UP')
    return dict(run=run,arm=arm,id=row['id'],seed=row['seed'],physical=live.weights[arm],source_mode=mode,
                changed_ff_words=changed,trace=evidence)


def check_probe(path,arm,weights,train_row,run,mode):
    p = read(path)
    require(p['run']==run and p['arm']==arm and p['id']==train_row['id'] and p['seed']==train_row['seed']
            and p['physical']==weights[arm] and p['source_mode']==mode and p['changed_ff_words']>0
            and p['trace']['native_calls']==20 and p['trace']['mode']==mode
            and set(p['trace']['exact'])=={'gemm','gate','cfg','solver','rgb'}
            and all(v is True for v in p['trace']['exact'].values()), 'Unbound physical ordinary probe')


def prepare(selection,*,replay):
    require(selection['advance'] and selection['winner'] in ('half','full'), 'Unauthorized ordinary allocation')
    rows = read(cap.midpoint.CONFIRM)
    train = read(cap.OUT/'train120.json')
    parent = read(cap.OUT/'holdout_protocol.json')
    plan = read(OUT/'eval_protocol.json')
    require(len(rows)==len(set(r['id'] for r in rows))==len(set(r['filename'] for r in rows))==400
            and set(r['id'] for r in train).isdisjoint(r['id'] for r in rows)
            and parent['confirm']['ordered_rows_sha256']==cap.objhash(rows)
            and plan['ordinary_references']==cap.objhash([digest(Path(r['reference_image'])) for r in rows]),
            'Changed ordinary cohort or references')
    grp = cap.head.panels.group_receipt(rows)
    require(grp['groups_sha256']==parent['confirm']['groups_sha256'],'Changed ordinary deletion assignments')
    weights = dict(stock=selection['weights']['stock'],teacher=selection['weights']['teacher'],
                   gradient=selection['weights'][selection['winner']])
    require(len({v['words'] for v in weights.values()})==3, 'Ordinary arms physically alias')
    info = dict(protocol=digest(OUT/'eval_protocol.json'),selection=digest(OUT/'selection.json'),winner=selection['winner'],
                weights=weights,manifest=digest(cap.midpoint.CONFIRM),references=plan['ordinary_references'],groups=grp,
                embeddings=cap.head.panels.embeddings(rows,encode=False),order=cap.objhash([list(ORDERS[i%6]) for i in range(400)]))
    freeze(OUT/'ordinary/run.json',info,replay=replay)
    return rows,weights,digest(OUT/'ordinary/run.json')


def row_paths(row,arm):
    return (LOCAL/'ordinary'/arm/(row['filename']+'.png'),
            OUT/'ordinary/rows'/arm/(row['filename']+'.json'))


def quality(rows,weights,run,spec,*,replay):
    live = None
    train_row = read(cap.OUT/'train120.json')[0]
    mode = read(prior.OUT/'smoke.json')['mode']
    probes = {}
    for arm in ('teacher','gradient'):
        marker = OUT/'ordinary/probes'/(arm+'.json')
        if not marker.is_file():
            require(not replay,'Missing native deployment probe')
            if live is None:
                live = Deployment(weights)
            # Both the original FF and the stock reference trajectory contain atomic reductions.
            # Test alternate replay against this same realization; independent reruns can differ in RGB.
            freeze(marker,probe(live,arm,train_row,spec,run))
        check_probe(marker,arm,weights,train_row,run,mode)
        probes[arm] = digest(marker)
    records = {arm:[] for arm in ORDINARY}
    files = {arm:[] for arm in ORDINARY}
    for i,row in enumerate(rows):
        order = ORDERS[i%6]
        embedding = prior.embedding(row)
        for arm in order:
            png,marker = row_paths(row,arm)
            source = dict(run=run,arm=arm,order=list(order),id=row['id'],seed=row['seed'],embedding=embedding,
                          physical=weights[arm]['words'],calls=route(arm))
            if not marker.exists():
                require(not replay, 'Missing ordinary image realization')
                if live is None:
                    live = Deployment(weights)
                live.activate(arm)
                image = live.observed_image(arm,row)
                live.check(arm)
                require(image.mode=='RGB' and image.size==(1024,1024), 'Invalid ordinary image')
                png.parent.mkdir(parents=True,exist_ok=True)
                cap.atomic_save_png(image,png)
                freeze(marker,dict(**source,png=digest(png)))
            require(read(marker)==dict(**source,png=digest(png)), 'Unbound ordinary PNG or per-image receipt')
            files[arm].append(png)
            records[arm].append(digest(marker))
        if not replay and (i+1)%20==0:
            print(f'Ordinary SANA triplets {i+1}/{len(rows)}',flush=True)
    freeze(OUT/'ordinary/generated.json',dict(run=run,n=len(rows),arms=list(ORDINARY),new_ordinary_pngs=3*len(rows),
           ordered_receipts={a:cap.objhash(v) for a,v in records.items()},same_run_probe=probes),replay=replay)
    return files


def validate_clock(block,raw,rows,run):
    arms = BLOCKS[block]
    orders = [list(arms if i%2==0 else arms[::-1]) for i in range(13)]
    require(raw['run']==run and raw['block']==block and raw['ids']==[r['id'] for r in rows[:13]]
            and raw['order']==orders and raw['resident_modules']==2, 'Wrong matched clock design')
    for arm in arms:
        warm,elapsed = raw['warmup'][arm],raw['measured'][arm]
        require(len(warm)==3 and len(elapsed)==10 and np.isfinite(warm+elapsed).all() and min(warm+elapsed)>0
                and len(raw['rgb'][arm])==13 and all(len(x)==64 for x in raw['rgb'][arm])
                and raw['median_seconds'][arm]==float(np.median(elapsed)),'Invalid matched clocks')
    require(raw['ratio']==raw['median_seconds'][arms[1]]/raw['median_seconds'][arms[0]], 'Wrong paired latency ratio')


def clocks(rows,weights,run,*,replay):
    live = None
    result = {}
    for block,arms in BLOCKS.items():
        path = OUT/'ordinary/clocks'/(block+'.json')
        if not path.exists():
            require(not replay,'Missing measured clock block')
            if live is None:
                live = Deployment(weights)
            times,rgb = ({a:[] for a in arms} for _ in range(2))
            order = [list(arms if i%2==0 else arms[::-1]) for i in range(13)]
            for row,names in zip(rows[:13],order,strict=True):
                for arm in names:
                    live.activate(arm)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    image = live.plain_image(row)
                    torch.cuda.synchronize()
                    times[arm].append(time.perf_counter()-start)
                    live.check(arm)
                    rgb[arm].append(cap.rgb_hash(image))
            med = {a:float(np.median(v[3:])) for a,v in times.items()}
            freeze(path,dict(run=run,block=block,ids=[r['id'] for r in rows[:13]],order=order,resident_modules=2,
                   warmup={a:v[:3] for a,v in times.items()},measured={a:v[3:] for a,v in times.items()},
                   rgb=rgb,median_seconds=med,ratio=med[arms[1]]/med[arms[0]]))
        raw = read(path)
        validate_clock(block,raw,rows,run)
        result[block] = dict(file=digest(path),median_seconds=raw['median_seconds'],ratio=raw['ratio'])
    return freeze(OUT/'ordinary/clock.json',dict(run=run,blocks=result,residency='two native handles throughout',
                  peak_memory_bytes=None,scope='complete fixed-deployment single-image request after arm installation'),
                  replay=replay)


def disposition(scores,ratio):
    require(set(scores)==set(ORDINARY) and np.isfinite([ratio,*scores.values()]).all() and ratio>0,
            'Invalid ordinary scores or matched latency')
    return scores['gradient']<min(scores['teacher'],scores['stock']) and ratio<=1.05


def score(rows,weights,run,spec,*,replay):
    files = quality(rows,weights,run,spec,replay=True)
    clock = clocks(rows,weights,run,replay=True)
    paths = dict(reference=[Path(r['reference_image']) for r in rows],**files)
    receipt = digest(OUT/'ordinary/generated.json')
    scorer = read(OUT/'eval_protocol.json')['scorer']
    arrays,archives = {},{}
    for arm,images in paths.items():
        arrays[arm],archives[arm] = bank(rows,images,arm,receipt,OUT/'ordinary/features',scorer,extract=not replay)
    scores,deleted = scores_and_deletions({a:arrays[a] for a in ORDINARY},arrays['reference'],groups(rows))
    estimates = {f'gradient_minus_{a}':contrast(scores,deleted,'gradient',a) for a in ('teacher','stock')}
    ratio = clock['blocks']['gradient_vs_stock']['ratio']
    return freeze(OUT/'confirmation.json',dict(run=run,selection=digest(OUT/'selection.json'),physical=weights,
        status='measured',n=400,new_ordinary_pngs=1200,receipt=receipt,clock=digest(OUT/'ordinary/clock.json'),
        features=archives,scores=scores,deleted_scores=deleted,comparisons=estimates,latency_blocks=clock['blocks'],
        gradient_stock_latency_ratio=ratio,eligible=bool(disposition(scores,ratio))),replay=replay,numbers=True)


def run(stage,selection,spec):
    marker = {'quality400':'ordinary/generated.json','clock400':'ordinary/clock.json',
              'score400':'confirmation.json','verify400':'eval_verified.json'}[stage]
    if not selection['advance']:
        closed = dict(status='closed_on_fit',selection=digest(OUT/'selection.json'),winner=selection['winner'],
                      new_ordinary_pngs=0,warmups=0,timed=0)
        if stage=='verify400':
            for p in ('ordinary/generated.json','ordinary/clock.json','confirmation.json'):
                require(read(OUT/p)==closed,'Unsealed or inconsistent closed stage')
        freeze(OUT/marker,closed)
        return
    rows,weights,run_id = prepare(selection,replay=stage!='quality400')
    if stage=='quality400':
        quality(rows,weights,run_id,spec,replay=False)
    elif stage=='clock400':
        require(read(OUT/'ordinary/generated.json')['run']==run_id, 'Missing completed quality stage')
        clocks(rows,weights,run_id,replay=False)
    else:
        score(rows,weights,run_id,spec,replay=stage=='verify400')
        if stage=='verify400':
            freeze(OUT/marker,dict(status='measured_verified',run=run_id,selection=digest(OUT/'selection.json'),
                        confirmation=digest(OUT/'confirmation.json'),n=400,new_ordinary_pngs=1200))
