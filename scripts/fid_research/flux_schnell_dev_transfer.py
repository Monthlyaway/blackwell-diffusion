"""Transfer frozen schnell FID-supervised text decisions to ordinary official-dev endpoint images."""
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import t
import torch

import flux_context_gain as ctx
import flux_dev_prompt_gain_confirm256 as dev
import flux_policy_rb_explore as schnell
from flux_prompt_response import response
from pixart_poll_winner import store_result
from pixart_trajectory_metric import training_reference
from sana_budget_fid_math import FixedReference
from verify_deployment_table import gaussian_fid

ROOT,read,digest,require=ctx.ROOT,ctx.read,ctx.digest,ctx.require
OUT=ROOT/'results/flux_dev/schnell_policy_transfer_v1'
SEED=20261208
CONTROLS=('unit','high')
ROUTERS=('schnell_expected','schnell_t5','dev_expected','dev_t5')


def wordhash(tensor):
    return ctx.array_hash(tensor.contiguous().view(torch.uint16).numpy())


def conditioning(rows,rb,old,prior_routes):
    fast,slow=[],[]
    info=[]
    for i,row in enumerate(rows):
        src=ctx.read_text('schnell',row,rb['checkpoint']['source'])
        dest=ctx.read_text('dev',row,old['models']['dev']['checkpoint']['source'])
        xs,xd=[record['prompt_embeds'][0] for record in (src,dest)]
        hs,hd=wordhash(xs),wordhash(xd)
        oldsrc,olddst=[prior_routes[k]['rows'][i] for k in ('conditions','paired_dev_conditions')]
        require(oldsrc['id']==olddst['id']==row['id'] and hs==oldsrc['t5_bf16_sha256'] and hd==olddst['t5_bf16_sha256'],
                'Different source or target BF16 text bytes')
        cs,cd=[record['pooled_prompt_embeds'] for record in (src,dest)]
        fast.append(xs.mean(0,dtype=torch.float64).numpy())
        slow.append(xd.mean(0,dtype=torch.float64).numpy())
        delta=(xs.float()-xd[:len(xs)].float()).abs()
        cachekey=ctx.encoder_cache_key(row)
        require(oldsrc['cache_key']==olddst['cache_key']==cachekey,'Different prompt identity')
        paths=[ROOT/'artifacts/embeddings/flux'/(cachekey+'.pt'),ctx.flux_dev.embedding_path(row)]
        info.append(dict(id=row['id'],seed=row['seed'],file_sha256=[digest(p) for p in paths],
                         t5_sha256=[hs,hd],clip_sha256=[wordhash(cs),wordhash(cd)],
                         dev_prefix_t5_sha256=wordhash(xd[:len(xs)]),
                         dev_prefix_mean_abs=float(delta.mean()),dev_prefix_max_abs=float(delta.max())))
    fast,slow=np.stack(fast),np.stack(slow)
    for value,key,n in [(fast,'conditions',256),(slow,'paired_dev_conditions',512)]:
        require(ctx.array_hash(value)==prior_routes[key]['mean_sha256'] and prior_routes[key]['tokens']==n,
                'Changed exported deployed all-token text mean')
    return fast,slow,dict(rows=info,pooled_clip_equal=sum(v['clip_sha256'][0]==v['clip_sha256'][1] for v in info),
                          dev_prefix_t5_equal=sum(v['t5_sha256'][0]==v['dev_prefix_t5_sha256'] for v in info),
                          prefix_mean_abs=float(np.mean([v['dev_prefix_mean_abs'] for v in info])),
                          prefix_max_abs=float(max(v['dev_prefix_max_abs'] for v in info)))


def apply_policies(x,rb,t5):
    logit=response(x,rb)
    cost=response(x,t5)
    require(np.isfinite(logit).all() and np.isfinite(cost).all(),'Invalid frozen T5 decision')
    return logit>0,cost<0,dict(expected_logit=logit.tolist(),t5_cost=cost.tolist())


def measured_panel(masks,unit,high,real,omitted,matched):
    n=len(unit)
    require(unit.shape==high.shape and (n==len(real) if matched else n!=len(real))
            and set(masks)=={*ROUTERS,*CONTROLS} and all(v.dtype==bool and v.shape==(n,) for v in masks.values()),
            'Incorrect mask or physical feature alignment')
    def score(keep,reference):
        a,b=unit[keep],high[keep]
        lo=np.arange(len(a))
        model=FixedReference(reference).bind(np.vstack([a,b]))
        return {k:model.fid(np.where(m[keep],lo+len(a),lo)) for k,m in masks.items()}
    idx=np.arange(n)
    table=score(idx,real)
    exact={k:gaussian_fid(np.where(m[:,None],high,unit),real) for k,m in masks.items()}
    require(max(abs(table[k]-v) for k,v in exact.items())<1e-7, 'Gram and unsquared factor SVD disagree')
    draws=[]
    for group in omitted:
        keep=np.setdiff1d(idx,group)
        draws.append(score(keep,real[keep] if matched else real))
    pairs=[(rule,control) for rule in ROUTERS for control in CONTROLS]
    pairs.extend([('schnell_expected','schnell_t5'),('dev_expected','dev_t5'),
                  ('dev_expected','schnell_expected'),('dev_t5','schnell_t5'),('high','unit')])
    effects={}
    for name,control in pairs:
        delta=table[name]-table[control]
        deleted=np.array([s[name]-s[control] for s in draws])
        se=float(np.sqrt((len(draws)-1)/len(draws)*np.square(deleted-deleted.mean()).sum()))
        radius=float(t.ppf(.975,len(draws)-1))*se
        effects[name+'_minus_'+control]=dict(delta=delta,se=se,delete=deleted.tolist(),t95=[delta-radius,delta+radius])
    return dict(n=n,real_n=len(real),scores=table,independent_svd=exact,comparisons=effects,deleted_scores=draws)


def main():
    torch.set_num_threads(1)
    design_sha=digest(OUT/'design.md')
    study=read(dev.policy.SOURCE/'design.json')
    panel=ctx.PANELS['schnell']
    rows=read(panel)
    train=read(ctx.TRAIN)
    require(rows==read(Path(study['confirm']['path']))==read(dev.MANIFEST) and len(rows)==256 and
            all({r[key] for r in rows}.isdisjoint(r[key] for r in train) for key in ('id','seed','prompt','reference_image')),
            'Different historical panel or overlap with source fit')
    rb=read(schnell.OUT/'selection.json')
    prev=read(schnell.OUT/'development256.json')
    old=read(ctx.OUT/'selection.json')
    old_routes=read(ctx.OUT/'routes_schnell.json')
    ids=[r['id'] for r in rows]
    require(rb['protocol']==digest(schnell.OUT/'protocol.json') and prev['selection']==digest(schnell.OUT/'selection.json')
            and old_routes['selection']==digest(ctx.OUT/'selection.json') and old_routes['manifest']==digest(panel)
            and prev['ids']==old_routes['ids']==ids and rb['ids']==[r['id'] for r in train]
            and old['models']['schnell']['checkpoint']==rb['checkpoint'] and old['models']['dev']['checkpoint']['source']
            ==study['source']['official']['encoder_provenance']['sha256'],'Changed native source routes or fitted heads')
    fast,slow,proof=conditioning(rows,rb,old,old_routes)
    masks={'unit':np.zeros(len(rows),bool),'high':np.ones(len(rows),bool)}
    margins={}
    for name,x in [('schnell',fast),('dev',slow)]:
        masks[name+'_expected'],masks[name+'_t5'],margins[name]=apply_policies(x,rb['folded'],old['models']['schnell']['folded'])
    require(masks['schnell_expected'].tolist()==prev['rb_high'] and masks['schnell_t5'].tolist()==old_routes['adaptive']
            and np.allclose(margins['schnell']['t5_cost'],old_routes['predicted_cost'],rtol=0,atol=1e-8),
            'Transferred original route mask differs from previously deployed prompt function')
    banks,physical,real=dev.controls(study,train,rows)
    require(set(banks)=={'unit','challenger'} and study['train_base']=='official' and study['steps']==50 and
            study['guidance']==3.5 and study['text_length']==512 and study['batch_size']==1 and study['resolution']==1024 and
            read(ctx.design_path('schnell'))['train_base']=='custom','Wrong physical endpoints')
    # Validate the new high arm against its PNG receipts AND score, plus originals via dev.controls.
    pooled=dev.policy.DONOR
    done=read(pooled/'completion.json')
    require(done['points'][dev.pooled.UNIT]==[1.,1.] and done['points'][dev.pooled.POOLED]==[1.,1.0625]
            and done['new_images']==len(rows),'High-gain donor was not the registered fresh physical bank')
    real2500=training_reference(rows+train)
    reference_folder=ctx.REAL.parent
    plan=read(reference_folder/'protocol.json')
    ref_rows=read(reference_folder/'manifest.json')
    image_hashes=[digest(Path(r['reference_image'])) for r in ref_rows]
    require(sha256('\n'.join(image_hashes).encode()).hexdigest()==plan['ordered_image_hashes_sha256']
            and set(image_hashes).isdisjoint(digest(Path(r['reference_image'])) for r in rows)
            and plan['scoring']['weights_sha256']==study['feature_policy']['extractor_sha256'],
            'Different fixed-reference JPEGs or Inception weights')
    omitted=np.random.default_rng(SEED).permutation(len(rows)).reshape(8,-1)
    results={name:measured_panel(masks,banks['unit'],banks['challenger'],ref,omitted,matched) for name,ref,matched in
             [('matched256',real,True),('fixed2500',real2500,False)]}
    cross=read(ROOT/'results/flux_dev/pooled_reference_transfer_v1/result.json')['grid']['confirm']
    for name,r in [('matched256','confirm256'),('fixed2500','fixed2500')]:
        for key,src in [('unit','unit'),('high','challenger')]:
            require(abs(cross[r]['terms'][src]['fid']-results[name]['scores'][key])<1e-7,'Known static dev score changed')
    proofs=[OUT/'design.md',Path(__file__),Path(dev.__file__),Path(dev.pooled.__file__),
            Path(ctx.__file__),Path(schnell.__file__),Path(response.__code__.co_filename),
            Path(gaussian_fid.__code__.co_filename),Path(FixedReference.fid.__code__.co_filename) if hasattr(FixedReference,'fid') else
            Path(__file__).with_name('sana_budget_fid_math.py'),panel,ctx.TRAIN,schnell.OUT/'protocol.json',schnell.OUT/'selection.json',
            schnell.OUT/'development256.json',ctx.OUT/'selection.json',ctx.OUT/'routes_schnell.json',ctx.design_path('schnell'),
            ctx.design_path('dev'),pooled/'completion.json',pooled/'confirm/execution.json',pooled/'selection.json',
            dev.OUT/'completion.json',ROOT/'results/flux_dev/pooled_reference_transfer_v1/result.json',
            reference_folder/'protocol.json',reference_folder/'manifest.json',ctx.REAL]
    require(not read(dev.OUT/'decision.json')['promote'],'Previous dev deployment gate changed')
    result=dict(design=design_sha,inputs={str(p.relative_to(ROOT)):digest(p) for p in proofs},n=len(rows),ids=ids,
        reference_sha256=done['reference'],native_feature_archives=physical,conditions=proof,
        source_checkpoint=old['models']['schnell']['checkpoint'],target_checkpoint=old['models']['dev']['checkpoint'],
        masks={k:v.tolist() for k,v in masks.items()},high_counts={k:int(m.sum()) for k,m in masks.items()},
        differences={a+'__'+b:int((masks[a]!=masks[b]).sum()) for i,a in enumerate(ROUTERS) for b in ROUTERS[i+1:]},
        raw_margins=margins,delete_seed=SEED,omitted=omitted.tolist(),results=results,generated_images=0,adaptive_latency=None)
    store_result(OUT/'result.json',result)
    print('Transferred dev FID256',results['matched256']['scores'],'fixed2500',results['fixed2500']['scores'],flush=True)


if __name__=='__main__':
    main()
