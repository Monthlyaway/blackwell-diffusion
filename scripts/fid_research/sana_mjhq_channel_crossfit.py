"""Fit terminal image-FID gradients independently on two 60-prompt banks and score opposite-fold images."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from blackwell_quant.evaluation import ImageEvaluator
from pixart_clean_vjp import decoded_rgb_uint8
from pixart_fid_cotangent import fid_cotangent
from pixart_poll_winner import store_result
from pixart_terminal_cpu_scorer import cpu_features_and_vjp
import sana_mjhq_channel_capture as cap
import sana_mjhq_channel_optimizer as opt
import sana_mjhq_vjp_replay as adjoint
from single_image_io import atomic_save_png
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import digest, read, require

OUT=cap.OUT.parent/'mjhq_channel_crossfit_v1'
FAMILIES=('stock','uniform_0.25','uniform_0.5','shrunk_0.25','shrunk_0.5','raw_0.25','raw_0.5')


def inputs():
    plan=read(OUT/'protocol.json')
    pinned=read(OUT/'implementation.json')
    require(all(digest(cap.ROOT/p)==h for p,h in pinned['sources'].items()),'Changed cross-fit implementation')
    require(all(digest(cap.ROOT/p)==h for p,h in plan['source_sha256'].items()),'Parent evidence changed')
    rows=read(cap.OUT/'train120.json')
    labels=np.asarray(plan['fold'])
    require(labels.shape==(120,) and set(labels)=={0,1},'Wrong folds')
    for category in {r['category'] for r in rows}:
        group=[i for i,r in enumerate(rows) if r['category']==category]
        require(np.array_equal(np.bincount(labels[group]),[6,6]),'Unbalanced category')
    raw=read(cap.OUT/'selection.json')
    x,y=opt.stock_bank(rows)
    return rows,labels,raw,x,y


def fit():
    rows,labels,_,x,y=inputs()
    cap._verify_capture(rows)
    receipt=read(adjoint.RECEIPT)
    require(receipt['archive']==digest(adjoint.BANK) and receipt['stock']==digest(cap.OUT/'stock_fid.json'),
            'Stale image adjoint evidence')
    with np.load(adjoint.BANK,allow_pickle=False) as data:
        require(data['ids'].tolist()==[r['id'] for r in rows], 'Misaligned CPU images')
        cpu=data['generated']
    decoder=opt.decoder()
    evaluator=ImageEvaluator(device='cpu',batch_size=1)
    result=[]
    for fold in (0,1):
        ix=np.flatnonzero(labels==fold)
        base,cot=fid_cotangent(x[ix],y[ix])
        require(abs(base-gaussian_fid(x[ix],y[ix]))<1e-7,'Different training FID60')
        folder=OUT/f'fit{fold}'
        folder.mkdir(exist_ok=True)
        vectors=[]
        proofs=[]
        for j,i in enumerate(ix):
            row=rows[i]
            path=folder/(row['filename']+'.json')
            origin=dict(protocol=digest(OUT/'protocol.json'),id=row['id'],fold=fold,
                        cpu_png=opt.word_hash(cpu[i]),official_feature=opt.word_hash(x[i]),
                        cotangent=opt.word_hash(cot[j]),capture=digest(cap.receipt_path(row)))
            if not path.exists():
                state=cap.load_state(row,device='cuda')
                gains=torch.zeros(32,device='cuda',requires_grad=True)
                latent=cap.replay_latent(state,gains)
                require(torch.equal(latent,state['stock_latent']), 'Wrong physical base')
                pixels=opt.decoded(decoder,latent)
                with Image.open(cap.stock_png(row)) as im:
                    require(np.array_equal(decoded_rgb_uint8(pixels)[0],np.asarray(im)), 'Changed stock PNG')
                ig,agree=cpu_features_and_vjp(pixels.detach().cpu(),evaluator,torch.from_numpy(cot[j:j+1]).float(),
                                              torch.from_numpy(cpu[i:i+1]))
                require(agree['cpu_gpu_feature_max_abs']<1e-5 and agree['cpu_gpu_feature_relative_l2']<2e-6,
                        'CPU forward differs from independent PNG extraction')
                grad,=torch.autograd.grad(pixels,gains,grad_outputs=ig.to(pixels))
                vector=grad.detach().double().cpu().numpy()
                require(np.isfinite(vector).all() and np.linalg.norm(vector)>0,'Invalid physical gradient')
                store_result(path,dict(**origin,gradient=vector.tolist()))
                del latent,pixels,ig,grad,state
            saved=read(path)
            require(all(saved[k]==v for k,v in origin.items()),'Stale fold gradient')
            vectors.append(saved['gradient'])
            proofs.append(digest(path))
        result.append(dict(fold=fold,rows=ix.tolist(),base=base,sources=proofs,
                           sum_gradient=np.sum(vectors,axis=0).tolist(),**opt.proposals(vectors)))
    a,b=(np.asarray(v['sum_gradient']) for v in result)
    store_result(OUT/'directions.json',dict(protocol=digest(OUT/'protocol.json'),implementation=digest(Path(__file__)),
                 fits=result,cosine=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))))


def directions(rows,labels):
    doc=read(OUT/'directions.json')
    require(doc['protocol']==digest(OUT/'protocol.json') and doc['implementation']==digest(Path(__file__)),
            'Changed fold fit or implementation')
    for i,v in enumerate(doc['fits']):
        ix=np.flatnonzero(labels==i)
        paths=[OUT/f'fit{i}'/(rows[j]['filename']+'.json') for j in ix]
        regenerated=opt.proposals([read(p)['gradient'] for p in paths])
        require(v['fold']==i and v['rows']==ix.tolist() and v['sources']==[digest(p) for p in paths]
                and all(v[k]==val for k,val in regenerated.items()),'Wrong training fold or direction')
    return doc


@torch.no_grad()
def select():
    rows,labels,parent,x,y=inputs()
    doc=directions(rows,labels)
    fits=doc['fits']
    complete=read(cap.OUT/'proposals.json')
    known={tuple(v):k for k,v in complete['arms'].items()}
    physical={tuple(v) for fit in fits for v in fit['arms'].values()}
    decoder=None
    processor=opt.source.PixArtImageProcessor(vae_scale_factor=32)
    stock_ids=[r['id'] for r in rows]
    parent_hashes={}
    for k in known.values():
        if k!='stock':
            src=cap.OUT/'search'/k/'features.npz'
            require(digest(src)==parent['feature_sha256'][k],'Changed original arm')
            with np.load(src,allow_pickle=False) as f:
                require(f['ids'].tolist()==stock_ids,'Misaligned original arm')
                parent_hashes[k]=f['hashes'].tolist()
    pngs={}
    for v in sorted(physical):
        g=torch.tensor(v,device='cuda',dtype=torch.float32)
        for i,row in enumerate(rows):
            train_fold=1-int(labels[i])
            if list(v) not in fits[train_fold]['arms'].values():
                continue
            name=known.get(v)
            if name=='stock':
                p=cap.stock_png(row)
                require(digest(p)==read(cap.receipt_path(row))['png_sha256'],'Changed stock capture')
            elif name:
                p=cap.OUT/'search'/name/(row['filename']+'.png')
                require(digest(p)==parent_hashes[name][i],'Changed physical training PNG')
            else:
                d=OUT/'suffix'/opt.word_hash(np.asarray(v,np.float32))
                d.mkdir(exist_ok=True,parents=True)
                p=d/(row['filename']+'.png')
                marker=p.with_suffix('.json')
                origin=dict(directions=digest(OUT/'directions.json'),capture=digest(cap.receipt_path(row)),
                            id=row['id'],train_fold=train_fold,gains=list(v))
                if not marker.exists():
                    if decoder is None:
                        decoder=opt.decoder()
                    z=cap.replay_latent(cap.load_state(row,device='cuda'),g)
                    rgb=opt.decoded(decoder,z)
                    atomic_save_png(processor.postprocess(rgb,output_type='pil')[0],p)
                    store_result(marker,dict(**origin,png=digest(p)))
                require(read(marker)==dict(**origin,png=digest(p)),'Changed cross-fit PNG')
            pngs[i,v]=p
    measures={}
    unique={}
    features={}
    row_hashes={}
    for family in FAMILIES:
        vectors=tuple(tuple(f['arms'][f['roles'][family]]) for f in fits)
        canonical=unique.setdefault(vectors,family)
        if family==canonical:
            paths=[pngs[i,vectors[1-int(group)]] for i,group in enumerate(labels)]
            if family=='stock':
                bank=x
            else:
                bank,ref,score=cap.score_paths(rows,paths)
                require(np.array_equal(ref,y) and abs(gaussian_fid(bank,y)-score)<1e-7,'Changed scoring bank')
            features[canonical]=bank
            row_hashes[canonical]=[digest(p) for p in paths]
        bank=features[canonical]
        measures[family]=dict(physical=canonical,fid120=gaussian_fid(bank,y),
                              fid60=[gaussian_fid(bank[labels==i],y[labels==i]) for i in (0,1)])
    winner=min(FAMILIES,key=lambda f:measures[f]['fid120'])
    full=complete['roles'][winner]
    dst=OUT/'features.npz'
    opt.save_bank(dst,ids=np.array(stock_ids),reference=y,fold=labels,**features)
    store_result(OUT/'selection.json',dict(protocol=digest(OUT/'protocol.json'),directions=digest(OUT/'directions.json'),
                 bank=digest(dst),pngs=row_hashes,scores=measures,winner=winner,full_arm=full,
                 deployed_gains=complete['arms'][full],original_winner=parent['selected'],
                 original_gains=parent['gains'],training_min_fid120=parent['scores'][parent['selected']]))


def verify():
    rows,labels,parent,x,y=inputs()
    directions(rows,labels)
    outcome=read(OUT/'selection.json')
    path=OUT/'features.npz'
    require(digest(path)==outcome['bank'] and outcome['directions']==digest(OUT/'directions.json'),'Changed cross-fit bank')
    with np.load(path,allow_pickle=False) as f:
        require(f['ids'].tolist()==[r['id'] for r in rows] and np.array_equal(f['fold'],labels)
                and np.array_equal(f['stock'],x) and np.array_equal(f['reference'],y),'Misaligned cross-fit panel')
        scores={}
        for family in FAMILIES:
            rec=outcome['scores'][family]
            bank=f[rec['physical']]
            require(len(outcome['pngs'][rec['physical']])==len(rows),'Missing scored PNG rows')
            scores[family]=gaussian_fid(bank,y)
            require(abs(rec['fid120']-scores[family])<1e-7 and
                    all(abs(rec['fid60'][i]-gaussian_fid(bank[labels==i],y[labels==i]))<1e-7 for i in (0,1)),
                    'Cross-fit FID did not reproduce')
    winner=min(FAMILIES,key=scores.get)
    full=read(cap.OUT/'proposals.json')
    require(outcome['winner']==winner and outcome['original_gains']==parent['gains'] and
            outcome['deployed_gains']==full['arms'][full['roles'][winner]],'Different deployed vector')
    store_result(OUT/'verification.json',dict(selection=digest(OUT/'selection.json'),winner=winner,fids=scores))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('fit','select','verify'))
    command=parser.parse_args().stage
    with (OUT/'.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if command!='verify':
            cap.midpoint.prepare_device()
        {'fit':fit,'select':select,'verify':verify}[command]()
