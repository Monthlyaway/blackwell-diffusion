"""Compare ordinary stock and selected physical terminal BF16 heads on the disjoint 400-prompt SANA panel."""
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
from safetensors.torch import load_file
import torch

from pixart_last_step_paired2000 import groups
from sana_mjhq_channel_holdout_protocol import register as confirm_panel
from sana_offset_confirm import paired
from sana_physical_head_capture import (LOCAL,OUT,ImageEvaluator,atomic_save_png,cap,digest,gaussian_fid,generate_one,
              geom,lock,old,read,register,require,saved_head,score_precision,store_result)


def run():
    train,spec,_=register()
    sel=read(OUT/'selection.json')
    proposal=read(OUT/'proposal.json')
    require(sel['protocol']==digest(OUT/'protocol.json') and sel['proposal']==digest(OUT/'proposal.json') and
            proposal['candidate']==digest(OUT/'candidate_head.safetensors') and sel['features']==digest(OUT/'selection_features.npz'),
            'Changed frozen trained head or endpoint bank')
    with np.load(OUT/'selection_features.npz',allow_pickle=False) as f:
        require(f['ids'].tolist()==[r['id'] for r in train] and all(abs(sel['scores'][k]-gaussian_fid(f[k],f['reference']))<1e-7
                for k in ('stock','candidate')),'Different physical selection FID120')
    nonzero=proposal['changed_weight_words']>0 and sel['scores']['candidate']<sel['scores']['stock']
    require(sel['winner']==('candidate' if nonzero else 'stock'),'Incorrect selection')
    origin=dict(protocol=sel['protocol'],selection=digest(OUT/'selection.json'))
    if not nonzero:
        store_result(OUT/'confirmation.json',dict(**origin,winner='stock',new_ordinary_pngs=0))
        return
    rows,hold=confirm_panel()
    require(len(rows)==400 and {r['id'] for r in rows}.isdisjoint(r['id'] for r in train),'Different confirm cohort')
    cap.midpoint.prepare_device()
    embeddings=cap.head.panels.embeddings(rows,encode=True)
    env=read(cap.PARENT)
    require(env['stock_transformer']==cap.head.stock.release_identity() and env['wheel']==cap.head.fit.cap.repeat.wheel(),
            'Different native public checkpoint or wheel')
    pipe=cap.baseline.native_pipe(env)
    stock=pipe.transformer.proj_out
    fitted=deepcopy(stock)
    fitted.load_state_dict(load_file(str(OUT/'candidate_head.safetensors')),strict=True)
    require(cap.head.word_ids(fitted.state_dict())==proposal['words'] and torch.equal(fitted.bias,stock.bias),'Changed deployment words')
    wrapper=geom.TerminalHead(stock,fitted).eval()
    folder=OUT/'confirm400'
    folder.mkdir(exist_ok=True)
    execution=folder/'execution.json'
    store_result(execution,dict(**origin,manifest=digest(cap.midpoint.CONFIRM),embeddings=embeddings,
                 category_groups=cap.head.panels.group_receipt(rows),native=env['stock_transformer'],wheel=env['wheel']))
    source=digest(execution)
    def image(arm,row):
        wrapper.calls=0
        pipe.transformer.proj_out=wrapper if arm=='candidate' else stock
        im=generate_one(pipe,'sana',row,1024,20)
        require(wrapper.calls==(20 if arm=='candidate' else 0),'Wrong terminal deployment calls')
        return im
    files={k:[] for k in ('stock','candidate')}
    try:
        for i,r in enumerate(rows):
            order=('stock','candidate') if i%2==0 else ('candidate','stock')
            for k in order:
                p=LOCAL/'confirm400'/k/(r['filename']+'.png')
                m=folder/k/(r['filename']+'.json')
                ident=dict(execution=source,id=r['id'],seed=r['seed'],order=list(order),arm=k)
                if not m.exists():
                    p.parent.mkdir(parents=True,exist_ok=True);m.parent.mkdir(parents=True,exist_ok=True)
                    atomic_save_png(image(k,r),p)
                    store_result(m,dict(**ident,png=digest(p)))
                rec=read(m)
                require(all(rec[key]==v for key,v in ident.items()) and rec['png']==digest(p),'Changed physical confirmation image')
                files[k].append(p)
        clock=folder/'latency.json'
        if not clock.exists():
            times={k:[] for k in files}
            for i in range(13):
                for k in (('stock','candidate') if i%2==0 else ('candidate','stock')):
                    torch.cuda.synchronize();t0=time.perf_counter()
                    image(k,rows[i])
                    torch.cuda.synchronize()
                    if i>=3:
                        times[k].append(time.perf_counter()-t0)
            store_result(clock,dict(execution=source,warmups=3,seconds=times))
    finally:
        pipe.transformer.proj_out=stock
    timing=read(clock)
    require(timing['execution']==source and all(len(v)==10 and min(v)>0 for v in timing['seconds'].values()),'Different raw clocks')
    with score_precision():
        evaluator=ImageEvaluator(device='cuda',batch_size=8)
        features={k:evaluator.fid_features(paths) for k,paths in files.items()}
        ref=evaluator.fid_features([Path(r['reference_image']) for r in rows])
    labels=groups(rows)
    # Reuse the two-arm paired FID and category-balanced deletion implementation.
    comp=paired(dict(stock=features['stock'],offset=features['candidate']),ref,labels)
    scores={'stock':comp['scores']['stock'],'candidate':comp['scores']['offset']}
    med={k:float(np.median(v)) for k,v in timing['seconds'].items()}
    ratio=med['candidate']/med['stock']
    archive=folder/'features.npz'
    old.save_bank(archive,ids=np.asarray([r['id'] for r in rows]),groups=labels,reference=ref,**features)
    store_result(OUT/'confirmation.json',dict(**origin,scores=scores,delta=comp['delta'],t95=comp['t95'],deleted=comp['deleted'],
        new_ordinary_pngs=800,clock=digest(clock),median_seconds=med,latency_ratio=ratio,features=digest(archive),
        promoted=comp['delta']<0 and ratio<=1.05,images={k:[digest(p) for p in v] for k,v in files.items()}))


if __name__=='__main__':
    with lock():
        run()
