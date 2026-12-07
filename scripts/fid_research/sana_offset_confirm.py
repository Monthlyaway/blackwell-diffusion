"""Measure a selected terminal flow offset in ordinary SANA NVFP4 generation and time both arms."""
import argparse
from contextlib import nullcontext
import fcntl
from pathlib import Path
import time

import numpy as np
from scipy.stats import t
import torch

from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import generate_one
from pixart_bias_search import score_precision
from pixart_last_step_paired2000 import groups
from pixart_poll_winner import store_result
from sana_mjhq_channel_holdout_protocol import register as original_panel
from sana_offset_mjhq import OUT, ROOT, cap, digest, ordinary_offset, parent, read, register, require
from single_image_io import atomic_save_png
from verify_deployment_table import gaussian_fid


def paired(array,ref,labels):
    names=('stock','offset')
    full={k:gaussian_fid(array[k],ref) for k in names}
    delta=full['offset']-full['stock']
    bins=np.unique(labels)
    require(np.array_equal(bins,np.arange(10)) and np.all(np.bincount(labels)==40),'Different balanced groups')
    draws=[]
    for key in bins:
        mask=labels!=key
        draws.append(gaussian_fid(array['offset'][mask],ref[mask])-gaussian_fid(array['stock'][mask],ref[mask]))
    se=np.std(draws,ddof=1)*9/np.sqrt(10)
    width=t.ppf(.975,9)*se
    return dict(scores=full,delta=delta,deleted=draws,t95=[float(delta-width),float(delta+width)])


def stage():
    protocol=register()
    selection=read(OUT/'mjhq_selection.json')
    require(selection['protocol']==protocol and selection['proposal']==digest(OUT/'mjhq_proposal.json') and
            selection['features']==digest(OUT/'mjhq_features.npz'),'Changed measured selection')
    with np.load(OUT/'mjhq_features.npz',allow_pickle=False) as f:
        require(f['ids'].tolist()==selection['ids'],'Different fitted rows')
        for k in ('stock','candidate'):
            require(abs(gaussian_fid(f[k],f['reference'])-selection['scores'][k])<1e-7,'Invalid measured training FID')
    proposed=selection['scores']['candidate']<selection['scores']['stock']
    require(selection['winner']==('offset' if proposed else 'stock'),'Different selection or tie break')
    roots=dict(selection=digest(OUT/'mjhq_selection.json'),protocol=protocol,
               implementation=digest(Path(__file__)))
    if not proposed:
        store_result(OUT/'confirmation.json',dict(**roots,winner='stock',new_confirm_images=0))
        return
    rows,spec=original_panel()
    require(len(rows)==400 and set(selection['ids']).isdisjoint(r['id'] for r in rows),'Wrong holdout split')
    parentcap=read(cap.PARENT)
    cap.midpoint.prepare_device()
    emb=cap.head.panels.embeddings(rows,encode=True)
    pipe=cap.baseline.native_pipe(parentcap)
    vector=read(OUT/'mjhq_proposal.json')['offset']
    folder=OUT/'confirm400'
    folder.mkdir(exist_ok=True)
    store_result(folder/'execution.json',dict(**roots,panel=spec['manifest_sha256'] if 'manifest_sha256' in spec
                 else digest(cap.midpoint.CONFIRM),ids=[r['id'] for r in rows],embeddings=emb))
    origin=digest(folder/'execution.json')
    def render(k,row):
        mode=ordinary_offset(pipe.scheduler,vector,'cuda') if k=='offset' else nullcontext()
        with mode:
            return generate_one(pipe,'sana',row,1024,20)
    files={k:[] for k in ('stock','offset')}
    for i,row in enumerate(rows):
        order=('stock','offset') if i%2==0 else ('offset','stock')
        for k in order:
            bed=folder/k
            bed.mkdir(exist_ok=True)
            p=bed/(row['filename']+'.png')
            m=bed/(row['filename']+'.json')
            row_source=dict(run=origin,id=row['id'],seed=row['seed'],arm=k,order=list(order))
            if not m.exists():
                atomic_save_png(render(k,row),p)
                store_result(m,dict(**row_source,png=digest(p)))
            receipt=read(m)
            require(all(receipt[key]==v for key,v in row_source.items()) and receipt['png']==digest(p),'Stale confirmation row')
            files[k].append(p)
    clock=folder/'latency.json'
    if not clock.exists():
        times={k:[] for k in files}
        for i in range(13):
            for k in (('stock','offset') if i%2==0 else ('offset','stock')):
                torch.cuda.synchronize()
                start=time.perf_counter()
                render(k,rows[i])
                torch.cuda.synchronize()
                if i>=3:
                    times[k].append(time.perf_counter()-start)
        store_result(clock,dict(run=origin,warmups=3,seconds=times))
    timing=read(clock)
    require(timing['run']==origin and all(len(v)==10 and min(v)>0 for v in timing['seconds'].values()),'Wrong timing')
    with score_precision():
        ev=ImageEvaluator(device='cuda',batch_size=8)
        vs={k:ev.fid_features(v) for k,v in files.items()}
        real=ev.fid_features([Path(row['reference_image']) for row in rows])
    labels=groups(rows)
    result=paired(vs,real,labels)
    archive=folder/'features.npz'
    parent.save_bank(archive,ids=np.asarray([r['id'] for r in rows]),reference=real,groups=labels,**vs)
    med={k:float(np.median(v)) for k,v in timing['seconds'].items()}
    ratio=med['offset']/med['stock']
    store_result(OUT/'confirmation.json',dict(**roots,**result,new_confirm_images=800,
                 elapsed_median=med,latency_ratio=ratio,promoted=result['delta']<0 and ratio<=1.05,
                 features=digest(archive),clock=digest(clock),
                 pngs={k:[digest(p) for p in v] for k,v in files.items()}))


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.parse_args()
    with (OUT/'.confirm.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        stage()
