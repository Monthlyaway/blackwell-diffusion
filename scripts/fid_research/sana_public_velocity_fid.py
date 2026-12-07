"""Choose one of three released SANA head schedules by the mean of two ordinary CleanFID400 sessions."""
import argparse
from collections import defaultdict
from copy import deepcopy
import fcntl
from hashlib import sha256
from itertools import combinations
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from benchmark_frozen_runs import exclusive
from pixart_fid_kid_panel400 import orders
from pixart_poll_winner import store_result
from sana_depth_confirm import verify_numbers
from sana_null_value_repeat import confidence
import sana_public_velocity_fit as fit
import sana_public_velocity_panels as panels

stock, study = fit.cap.stock,fit.cap.study
ROOT, OUT = fit.ROOT,stock.OUT.parent/'public_velocity_fid_v1'
read, digest, freeze, require, objhash = stock.read, stock.digest, stock.freeze, stock.require, study.objhash
ARMS = ('stock','static','late')
PASSES = ('search-a','search-b')
SCHEDULE = {'stock':['stock']*20,'static':['diagonal']*20,'late':['stock']*8+['diagonal']*12}
FIT_RESULT = 'e1998357ce309d3db487401bb92ce5103498f33dd6792437ba853204431b257f'


def word_ids(head):
    return {name:sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest() for name,t in head.items()}


def head_sources():
    w=read(fit.OUT/'weights.json')
    require(digest(fit.OUT/'result.json')==FIT_RESULT and read(fit.OUT/'result.json')['weights_sha256']==digest(fit.OUT/'weights.json')
            and w['capture']==digest(fit.cap.OUT/'capture.json'),'Changed measured velocity fitting source')
    stock_path=fit.cap.OUT/'stock_head.safetensors'
    diag_path=fit.OUT/'diagonal_head.safetensors'
    require(w['stock_head']==digest(stock_path) and w['families']['diagonal']['head']==digest(diag_path)
            and w['families']['diagonal']['affine']==digest(fit.OUT/'diagonal_affine.safetensors'),'Changed weight artifact')
    heads={'stock':load_file(stock_path), 'diagonal':load_file(diag_path)}
    aff=load_file(fit.OUT/'diagonal_affine.safetensors')
    require(word_ids(fit.fold_head(heads['stock'],aff['A'],aff['b']))==word_ids(heads['diagonal'])
            and word_ids(heads['stock'])!=word_ids(heads['diagonal']),'Different gain-one physical endpoint')
    return heads


def register():
    search,confirm,audit=panels.load_panels()
    heads=head_sources()
    public=read(stock.OUT/'protocol.json')
    execution=read(stock.OUT/'execution.json')
    require(execution['protocol_sha256']==digest(stock.OUT/'protocol.json') and execution['physical']==public['physical']
            and public['physical'][stock.PUBLIC]==stock.release_identity() and public['scorer']==study.policy()
            and execution['wheel_files']==stock.wheel_sources() and all(digest(ROOT/k)==v for k,v in execution['source_sha256'].items())
            and public['settings']==dict(resolution=1024,steps=20,guidance=4.5,batch_size=1) and public['gen_tf32']==dict(matmul=False,cudnn=True),
            'Different native release, runtime, wheel, evaluation, or settings')
    ids={k:word_ids(v) for k,v in heads.items()}
    physical={a:objhash(dict(release=public['physical'][stock.PUBLIC],heads=[ids[k] for k in SCHEDULE[a]])) for a in ARMS}
    order={p:orders(search,list(ARMS),'masked-kv/'+p) for p in PASSES}
    changed=sum(order[PASSES[0]][k]!=v for k,v in order[PASSES[1]].items())
    require(len(set(physical.values()))==3 and changed>0,'Aliased checkpoint schedules or search orders')
    code=[Path(__file__),Path(panels.__file__),Path(fit.__file__),Path(study.__file__),Path(stock.__file__),
          Path(fit.save_exact.__code__.co_filename),Path(study.measure.__code__.co_filename),Path(study.policy.__code__.co_filename),
          Path(orders.__code__.co_filename),Path(study.groups.__code__.co_filename),Path(confidence.__code__.co_filename),
          Path(store_result.__code__.co_filename),ROOT/'scripts/benchmark_frozen_runs.py',ROOT/'scripts/search_fid_features.py']
    spec=dict(release=public['physical'][stock.PUBLIC],public_protocol_sha256=digest(stock.OUT/'protocol.json'),
              native_logical_projections_per_denoiser=160, source_fit=FIT_RESULT,source_weights=digest(fit.OUT/'weights.json'),
              schedule=SCHEDULE, weights=ids, physical=physical, arms=list(ARMS), scorer=public['scorer'],
              settings=public['settings'],tf32=public['gen_tf32'],wheel=fit.cap.repeat.wheel(),panel_audit=audit,
              source_sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in code},
              search_orders={p:objhash(order[p]) for p in PASSES}, changed_arm_order_prompts=changed,
              objective='Minimum arithmetic mean of two complete ordinary CleanFID400 scores, separately calculated against the same 400 reference JPEGs. Identical prompt seeds with a fresh native pipeline and distinct process in each search. Exact ties use stock, static, late order.',
              motivation='Boundary at denoiser call 9 follows the sign change of the diagonal head on the eight velocity holdouts. All 16 velocity trajectories are development for this study. No full-matrix arm.',
              inference='Keep stock and fitted BF16 nn.Linear resident. Late dispatches the existing head call 1-8 to stock, 9-20 to diagonal. All arms instrumented by the same passive head-call observer, including timing. No weight copies or extra denoiser calls within an image.',
              sensitivity='Ten paired, category-balanced delete groups shared by arms and both sessions. Recompute each FID with the same omitted prompts then average session scores. Report all candidate differences and approximate t(9) intervals.',
              confirmation='One new ordinary session on the 400 depth development prompts. Evaluate only the fixed winner and stock, collapsing aliases. Three interleaved warmups and ten synchronized timed calls per arm, cached embedding to PIL.',
              final_allocation=dict(eligible='winner != stock and heldout winner-minus-stock FID < 0 and median winner/stock latency <= 1.05',
                 panel='results/fid_protocol/final5000.json',policy='At most one fixed schedule vs stock, same seeds/settings, before any final outcome access. No final score for tuning.'))
    freeze(OUT/'protocol.json',spec)
    return search,confirm,heads,spec


class LateHead(torch.nn.Module):
    def __init__(self, original, diagonal):
        super().__init__()
        self.original,self.diagonal=original,diagonal
        self.calls=0

    def forward(self,x):
        require(self.calls<20,'More than 20 original SANA head calls')
        op=self.original if self.calls<8 else self.diagonal
        self.calls+=1
        return op(x)


class Deployment:
    def __init__(self, heads, *, pipe=None):
        self.pipe=stock.load_public() if pipe is None else pipe
        self.transformer=self.pipe.transformer
        base=self.transformer.proj_out
        require(type(base) is torch.nn.Linear and word_ids(base.state_dict())==word_ids(heads['stock']),
                'Unexpected real stock output head')
        require(base.weight.dtype==torch.bfloat16 and base.bias.dtype==torch.bfloat16 and
                (pipe is not None or (base.weight.shape==(32,2240) and base.weight.is_cuda and base.bias.is_cuda)),
                'Unexpected physical head precision, shape or CUDA placement')
        fitted=deepcopy(base)
        fitted.load_state_dict(heads['diagonal'],strict=True)
        self.layers={'stock':base,'diagonal':fitted}
        self.words={a:word_ids(v) for a,v in heads.items()}
        self.late=LateHead(base,fitted).eval()
        self.order=[]
        self.arm=None
        self.hooks=[layer.register_forward_hook(self.observer(role)) for role,layer in self.layers.items()]
        self.verify_resident()

    def observer(self,role):
        def observe(_layer,_args,_out):
            self.order.append(role)
        return observe

    def verify_resident(self):
        require(all(word_ids(layer.state_dict())==self.words[k] for k,layer in self.layers.items()),
                'Resident BF16 head tensors changed')

    def activate(self,arm):
        require(arm in ARMS,'Unknown schedule')
        if self.arm!=arm:
            self.transformer.proj_out=self.late if arm=='late' else self.layers[SCHEDULE[arm][0]]
            self.arm=arm

    def image(self,arm,row):
        require(self.arm==arm,'Wrong active physical head')
        self.order.clear()
        self.late.calls=0
        im=study.generate_one(self.pipe,'sana',row,1024,20)
        require(self.order==SCHEDULE[arm] and self.late.calls==(20 if arm=='late' else 0),
                'Unexpected 20-step ordinary head sequence')
        return im

    def restore(self):
        self.activate('stock')
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        self.verify_resident()
        require(self.transformer.proj_out is self.layers['stock'],'Original physical head not restored')


def process_id():
    # PID reuse across separate executions is valid. Match the Linux boot plus process start time.
    stat=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
    return [Path('/proc/sys/kernel/random/boot_id').read_text().strip(),os.getpid(),int(stat[19])]


class Traced:
    """One atomic receipt per ordinary call; the benchmark uses the underlying instrumented deployment."""
    def __init__(self,deploy,folder,run):
        self.deploy=deploy
        self.path=folder/'sessions'/uuid4().hex
        self.run=run
        freeze(self.path/'session.json',dict(run=run,process=process_id(),resident=deploy.words))

    def activate(self,arm):
        self.deploy.activate(arm)

    def image(self,arm,row):
        image=self.deploy.image(arm,row)
        item=dict(run=self.run,arm=arm,id=row['id'],seed=row['seed'],heads=list(self.deploy.order),
                  rgb_sha256=sha256(image.tobytes()).hexdigest())
        freeze(self.path/arm/(row['filename']+'.json'),item)
        return image


def call_audit(folder,rows,arms,run,spec):
    sessions=sorted((folder/'sessions').glob('*/session.json'))
    require(sessions,'No native generator session recorded')
    by_file=defaultdict(set)
    processes=set()
    names={r['filename']:r for r in rows}
    for path in sessions:
        meta=read(path)
        require(meta['run']==run and meta['resident']==spec['weights'],'Unmatched native session')
        processes.add(tuple(meta['process']))
        for call in path.parent.glob('*/*.json'):
            item=read(call)
            arm=call.parent.name
            row=names[call.stem]
            require(arm in arms and item['run']==run and item['arm']==arm and item['id']==row['id'] and
                    item['seed']==row['seed'] and item['heads']==SCHEDULE[arm],'Different prompt, seed, or head schedule')
            by_file[(arm,call.stem)].add(item['rgb_sha256'])
    require(len(by_file)==len(rows)*len(arms),'Incomplete fresh native calls')
    for (arm,name),hashes in by_file.items():
        with Image.open(folder/'images'/arm/(name+'.png')) as im:
            require(im.mode=='RGB' and im.size==(1024,1024) and sha256(im.tobytes()).hexdigest() in hashes,
                    'Published PNG not emitted by a matching original-wheel call')
    return dict(processes=sorted(map(list,processes)),sessions=len(sessions),unique_images=len(by_file),
                observed_schedule={a:SCHEDULE[a] for a in arms},root_sha256=objhash({str(p.relative_to(folder)):digest(p)
                    for s in sessions for p in sorted(s.parent.rglob('*.json'))}))


def measure_stage(stage, rows, arms, heads, spec, *, replay, selection=None):
    folder=OUT/stage
    if not replay:
        exclusive()
        require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name(),'Expected SM120 RTX 5090')
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=True
    emb=panels.embeddings(rows,encode=not replay)
    cohort='search' if stage in PASSES else 'confirm'
    info=spec['panel_audit']['panels'][cohort]
    emb_file=OUT/(cohort+'_embeddings.json')
    require(not replay or emb_file.is_file(),'Missing immutable embedding binding')
    freeze(emb_file,dict(cohort=cohort,rows=info['ordered_rows_sha256'],embeddings_sha256=emb))
    ex=folder/'execution.json'
    require(not replay or ex.is_file(),'Missing execution binding')
    order=orders(rows,arms,'masked-kv/'+stage)
    freeze(ex,dict(stage=stage,protocol_sha256=digest(OUT/'protocol.json'),arms=arms,physical={a:spec['physical'][a] for a in arms},
                   scorer=spec['scorer'],selection=selection,cohort=info,embeddings_sha256=emb,order_sha256=objhash(order)))
    run=digest(ex)
    deploy=None if replay else Deployment(heads)
    try:
        actual=None if replay else Traced(deploy,folder,run)
        banks,measured=study.measure(folder,rows,arms,run,spec['scorer'],actual)
        require(measured['order_sha256']==objhash(order),'Different ordinary generation order')
        if stage in PASSES:
            require(measured['order_sha256']==spec['search_orders'][stage],'Wrong registered search order')
        audit=call_audit(folder,rows,arms,run,spec)
        timing=None
        if stage=='confirm':
            path=folder/'latency.json'
            require(not replay or path.is_file(),'Missing real interleaved timings')
            seconds=study.benchmark(folder,deploy,rows,arms,run)
            timing=dict(median_seconds=seconds,latency_sha256=digest(path))
    finally:
        if deploy is not None:
            deploy.restore()
    result=dict(run=run,ordinary=measured,calls=audit,timing=timing,resident_after_restore=spec['weights'])
    receipt=folder/'completion.json'
    require(not replay or receipt.is_file(),'Missing immutable session completion')
    store_result(receipt,result)
    return banks,read(receipt)


def select(fids):
    require(set(fids)==set(PASSES) and all(set(scores)==set(ARMS) for scores in fids.values()),
            'Both complete sessions are required for selection')
    means={a:float(np.mean([fids[p][a] for p in PASSES])) for a in ARMS}
    require(all(np.isfinite(v) for v in means.values()),'Nonfinite search FID')
    return min(ARMS,key=means.__getitem__),means


def search_statistics(banks,labels):
    real=banks[PASSES[0]]['reference']
    require(np.array_equal(real,banks[PASSES[1]]['reference']) and set(labels.tolist())==set(range(10)),
            'Different reference or paired deletion groups')
    tables=[]
    for cut in [None,*range(10)]:
        keep=slice(None) if cut is None else labels!=cut
        fids={p:{a:study.fid_terms(banks[p][a][keep],real[keep])['fid'] for a in ARMS} for p in PASSES}
        _,means=select(fids)
        tables.append(fids|{'mean':means})
    contrasts={}
    for a,b in combinations(ARMS[::-1],2):
        for phase in [*PASSES,'mean']:
            values=[table[phase][a]-table[phase][b] for table in tables]
            contrasts[f'{phase}/{a}-minus-{b}']=confidence(values[0],values[1:])
    winner,_=select({p:tables[0][p] for p in PASSES})
    return dict(selected=winner,fids=tables[0],contrast=contrasts,
                per_session_winners={p:min(ARMS,key=tables[0][p].__getitem__) for p in PASSES})


def choose(rows,heads,spec, *, verify):
    banks,reports={},{}
    for phase in PASSES:
        require((OUT/phase/'completion.json').is_file(),'Missing completed '+phase)
        banks[phase],reports[phase]=measure_stage(phase,rows,list(ARMS),heads,spec,replay=True)
    require(not (set(map(tuple,reports[PASSES[0]]['calls']['processes']))&
                 set(map(tuple,reports[PASSES[1]]['calls']['processes']))),'Both search passes used the same generator process')
    selection=search_statistics(banks,study.groups(rows))
    for phase in PASSES:
        verify_numbers(selection['fids'][phase],{a:reports[phase]['ordinary']['scores'][a]['fid'] for a in ARMS})
    arm=selection['selected']
    which='stock' if arm=='stock' else 'diagonal'
    path=OUT/'selected_head.safetensors'
    decision=OUT/'selection.json'
    require(not verify or (path.is_file() and decision.is_file()),'Missing selected physical checkpoint or decision')
    sha=fit.save_exact(path,heads[which])
    require(word_ids(load_file(path))==spec['weights'][which],'Changed selected physical head')
    result=selection|dict(protocol=digest(OUT/'protocol.json'),physical=spec['physical'][arm],schedule=SCHEDULE[arm],
                          distinct_prompts=len(rows),sessions=[digest(OUT/p/'completion.json') for p in PASSES],
                          selected_head_sha256=sha,stock_head_sha256=digest(fit.cap.OUT/'stock_head.safetensors'))
    store_result(decision,result)
    return read(decision)


def execute(stage):
    search,confirm,heads,spec=register()
    if stage=='prepare':
        return
    if stage in PASSES:
        if stage=='search-b':
            require((OUT/'search-a/completion.json').is_file(),'Complete search-a first')
        measure_stage(stage,search,list(ARMS),heads,spec,replay=(OUT/stage/'completion.json').is_file())
        return
    selection=choose(search,heads,spec,verify=stage!='select')
    if stage=='select':
        return
    complete=OUT/'completion.json'
    replay=stage=='verify' or complete.exists()
    if stage=='verify':
        require(complete.is_file(),'Missing complete independent confirmation')
    arm=selection['selected']
    arms=list(dict.fromkeys(('stock',arm)))
    selected_head=load_file(OUT/'selected_head.safetensors')
    key='stock' if arm=='stock' else 'diagonal'
    require(word_ids(selected_head)==spec['weights'][key] and selection['schedule']==SCHEDULE[arm],
            'Published head or selected schedule differs')
    heads=heads|{key:selected_head}
    bank,rept=measure_stage('confirm',confirm,arms,heads,spec,replay=replay,selection=digest(OUT/'selection.json'))
    pair=study.paired_estimates(bank[arm],bank['stock'],bank['reference'],study.groups(confirm))
    secs=rept['timing']['median_seconds']
    ratio=secs[arm]/secs['stock']
    result=dict(n=len(confirm),selected=arm,ordinary=rept['ordinary'],timing=rept['timing'],selected_minus_stock=pair,
              selection=digest(OUT/'selection.json'),speed_ratio=ratio,promote=arm!='stock' and pair['full']['delta']['fid']<0 and ratio<=1.05)
    path=OUT/'confirmation.json'
    require(not replay or path.is_file(),'Missing confirmation results')
    store_result(path,result)
    freeze(complete,dict(status='measured',protocol=digest(OUT/'protocol.json'),selection=digest(OUT/'selection.json'),
              confirmation=digest(path),selected=arm,physical=selection['physical'],promote=result['promote'],
              search_images=2400,new_confirmation_images=400*len(arms)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['prepare',*PASSES,'select','confirm','verify'])
    args=cli.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with (OUT/'.fid.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args.stage)
