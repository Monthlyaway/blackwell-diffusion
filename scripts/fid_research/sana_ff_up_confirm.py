"""Measure native ordinary held-out images and interleaved latency at the selected physical UP weights."""
from pathlib import Path
import time

import numpy as np
from safetensors.torch import load_file
import torch

from pixart_last_step_paired2000 import groups
from sana_offset_confirm import paired
from sana_ff_up_fid import (KEY,OUT,LOCAL,alternate,cap,digest,embedding,opt,physical,public_pipeline,read,require,
                            store_result,weights)
from verify_deployment_table import gaussian_fid


def selected_weight():
    sel=read(OUT/'selection.json')
    archive=OUT/'selection_features.npz'
    out=OUT/'selected_up.safetensors'
    require(sel['protocol']==digest(OUT/'protocol.json') and sel['stencil']==digest(OUT/'stencil.json')
            and sel['features']==digest(archive) and sel['selected']==digest(out),'Incomplete fitting provenance')
    with np.load(archive,allow_pickle=False) as f:
        require(f['ids'].tolist()==[r['id'] for r in read(cap.OUT/'train120.json')]
                and set(f.files)==set(sel['scores'])|{'ids','reference'},'Wrong training FID bank')
        for k,v in sel['scores'].items():
            require(abs(gaussian_fid(f[k],f['reference'])-v)<1e-7,'Incorrect FID120')
    winner=min(sel['scores'],key=sel['scores'].get)
    base,positive=weights()
    up=load_file(str(out))[KEY]
    require(sel['winner']==winner and torch.equal(up,physical(base,positive,sel['gains'][winner])),'Invalid selected UP')
    return winner,up


@torch.inference_mode()
def confirm(rows):
    winner,up=selected_weight()
    root=dict(selection=digest(OUT/'selection.json'),protocol=digest(OUT/'protocol.json'))
    if winner=='stock':
        store_result(OUT/'confirmation.json',dict(**root,winner='stock',new_ordinary_pngs=0))
        return
    cap.midpoint.prepare_device()
    embeddings=cap.head.panels.embeddings(rows,encode=False)
    pipe=public_pipeline()
    stock=pipe.transformer.transformer_blocks[0]
    switch=alternate(pipe,up)
    def image(arm,row):
        switch.calls=0
        pipe.transformer.transformer_blocks[0]=switch if arm=='selected' else stock
        im=cap.generate_one(pipe,'sana',row,1024,20)
        require(switch.calls==(20 if arm=='selected' else 0),'Wrong native invocation count')
        return im
    folder=OUT/'confirm400'
    folder.mkdir(parents=True,exist_ok=True)
    store_result(folder/'run.json',dict(**root,manifest=digest(cap.midpoint.CONFIRM),embeddings=embeddings,
                                        groups=cap.head.panels.group_receipt(rows),physical=digest(OUT/'selected_up.safetensors')))
    origin=digest(folder/'run.json')
    arms=('stock','selected')
    images={a:[] for a in arms}
    def path_for(arm,r):
        return LOCAL/'confirm400'/arm/(r['filename']+'.png')
    def store(im,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        cap.atomic_save_png(im,path)
    try:
        # The uninstrumented clock outputs provide their corresponding quality images.
        clock=folder/'latency.json'
        if not clock.exists():
            warm={a:[] for a in arms}; samples={a:[] for a in arms}; pngs={a:[] for a in arms}
            for i,r in enumerate(rows[:13]):
                for a in (arms if i%2==0 else arms[::-1]):
                    torch.cuda.synchronize()
                    t0=time.perf_counter()
                    im=image(a,r)
                    torch.cuda.synchronize()
                    (warm if i<3 else samples)[a].append(time.perf_counter()-t0)
                    p=path_for(a,r)
                    store(im,p)
                    pngs[a].append(digest(p))
            store_result(clock,dict(run=origin,ids=[r['id'] for r in rows[:13]],warmup_seconds=warm,
                                    measured_seconds=samples,pngs=pngs))
        timing=read(clock)
        require(timing['run']==origin and timing['ids']==[r['id'] for r in rows[:13]] and
                all(len(timing['measured_seconds'][a])==10 and min(timing['measured_seconds'][a])>0 for a in arms),
                'Wrong measured clocks')
        for i,r in enumerate(rows):
            order=arms if i%2==0 else arms[::-1]
            for a in order:
                p=path_for(a,r)
                m=folder/a/(r['filename']+'.json')
                src=dict(run=origin,id=r['id'],seed=r['seed'],arm=a,order=list(order))
                if not m.exists():
                    if i>=13:
                        store(image(a,r),p)
                    else:
                        require(digest(p)==timing['pngs'][a][i], 'Changed timed ordinary image')
                    m.parent.mkdir(parents=True,exist_ok=True)
                    store_result(m,dict(**src,png=digest(p)))
                saved=read(m)
                require(all(saved[k]==v for k,v in src.items()) and saved['png']==digest(p),'Unbound holdout PNG')
                images[a].append(p)
    finally:
        pipe.transformer.transformer_blocks[0]=stock
    del switch,pipe,stock
    torch.cuda.empty_cache()
    with cap.score_precision():
        ev=cap.ImageEvaluator(device='cuda',batch_size=8)
        fx={a:ev.fid_features(ps) for a,ps in images.items()}
        ref=ev.fid_features([Path(r['reference_image']) for r in rows])
    labels=groups(rows)
    result=paired(dict(stock=fx['stock'],offset=fx['selected']),ref,labels)
    med={a:float(np.median(timing['measured_seconds'][a])) for a in arms}
    ratio=med['selected']/med['stock']
    dest=folder/'features.npz'
    opt.save_bank(dest,ids=np.array([r['id'] for r in rows]),groups=labels,reference=ref,**fx)
    scores=dict(stock=result['scores']['stock'],selected=result['scores']['offset'])
    store_result(OUT/'confirmation.json',dict(**root,run=origin,winner=winner,new_ordinary_pngs=800,scores=scores,
        delta=result['delta'],t95=result['t95'],deleted=result['deleted'],clock=digest(clock),median_seconds=med,
        latency_ratio=ratio,features=digest(dest),promoted=result['delta']<0 and ratio<=1.05,
        pngs={a:[digest(p) for p in ps] for a,ps in images.items()}))
    print('Physical FF FID400',scores,'latency ratio',ratio,flush=True)
