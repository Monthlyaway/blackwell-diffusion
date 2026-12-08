"""Fit one masked-pooling T5 gain policy using the original physical schnell expected image FID."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import t
import torch

import flux_content_mask as token
import flux_context_gain as ctx
import flux_dev_prompt_gain_confirm256 as dev
import flux_policy_rb_explore as original
import flux_schnell_dev_transfer as transfer
from flux_policy_rb_math import mc_expected, optimize
from flux_prompt_response import folds, response
from pixart_poll_winner import store_result
from sana_budget_fid_math import FixedReference
from verify_deployment_table import gaussian_fid

prior=original.prior
ROOT,read,require,digest=ctx.ROOT,ctx.read,ctx.require,ctx.digest
OUT=ROOT/'results/flux/content_expected_fid_v1'
SEED=2026120807
DELETE=20261208
NAMES=('content','full_expected','old_t5','unit','high')


def registration():
    require(prior.SEED==SEED and prior.OPTIONS==dict(steps=40,contexts=4,coordinates=12,dims=6,penalty=.04,rate=.06),
            'Different original expected-FID training settings')
    sources=[OUT/'design.md',Path(__file__),Path(token.__file__),Path(transfer.__file__),Path(original.__file__),
             Path(prior.__file__),Path(ctx.__file__),Path(optimize.__code__.co_filename),
             Path(folds.__code__.co_filename),Path(gaussian_fid.__code__.co_filename),
             Path(__file__).with_name('sana_budget_fid_math.py'),Path(dev.__file__),
             original.OUT/'protocol.json',original.OUT/'selection.json',original.OUT/'development256.json',
             ctx.OUT/'selection.json',ctx.OUT/'routes_schnell.json',ctx.OUT/'portable_schnell_train.json',
             ctx.DONOR['schnell']/'train_sources.json',ctx.DONOR['schnell']/'holdout_sources.json',
             ctx.TRAIN,ctx.PANELS['schnell'],ctx.REAL,ctx.REAL.parent/'protocol.json',
             transfer.OUT/'design.md',transfer.OUT/'result.json',dev.policy.DONOR/'completion.json',
             ctx.design_path('schnell'),ctx.design_path('dev')]
    p=OUT/'protocol.json'
    if not p.exists():
        unopened=[ROOT/'results/flux'/d for d in ('extended_supervisor_holdout','prospective_supervisors_v1')]
        require(all(not any(child.is_dir() for child in folder.iterdir()) and not (folder/'confirmation.json').exists()
                    for folder in unopened), 'Prospective donor generation started before content preregistration')
    ctx.timestamp(p,'registered_utc',dict(sources={str(f.relative_to(ROOT)):digest(f) for f in sources},
                  seed=SEED,options=prior.OPTIONS,delete_seed=DELETE,folds=folds([r['id'] for r in read(ctx.TRAIN)]).tolist(),
                  source_model='FLUX.1-schnell custom native rank32, four steps, 256 T5 tokens',
                  target_model='FLUX.1-dev official native rank32, 50 steps, 512 T5 tokens',
                  gain=dict(unit=[1,1],high=[1,1.0625]),fit_event='No content policy fitted or scored before design',
                  prospective_status_at_registration='Only metadata in both prospective donor folders; no endpoint bank opened.',
                  prospective_rule='Only one secondary schnell2000 if both content endpoints used and matched content FID256 '
                   'strictly lower than all-position expected-FID, unit and high, and source/target content disagreements <80. '
                   'No change to the original primary. No new dev/final panel.'))
    return digest(p)


def physical_fid(bank,real,masks,matched):
    unit,high=bank['unit'],bank['challenger']
    n=len(unit)
    require(set(masks)==set(NAMES) and unit.shape==high.shape and all(m.shape==(n,) and m.dtype==bool for m in masks.values())
            and (len(real)==n if matched else len(real)!=n),'Unpaired physical bank')
    lo=np.arange(n)
    masks={k:np.asarray(v) for k,v in masks.items()}
    def score(model,keep,offset):
        return {k:model.fid(np.where(mask[keep],keep+offset,keep)) for k,mask in masks.items()}
    all_bank=FixedReference(real).bind(np.vstack((unit,high)))
    full=score(all_bank,lo,n)
    direct={k:gaussian_fid(np.where(m[:,None],high,unit),real) for k,m in masks.items()}
    require(max(abs(direct[k]-full[k]) for k in NAMES)<1e-7, 'Independent physical image FID failed')
    groups=np.random.default_rng(DELETE).permutation(n).reshape(8,-1)
    group_scores=[]
    for omitted in groups:
        keep=np.setdiff1d(lo,omitted)
        if matched:
            local=FixedReference(real[keep]).bind(np.vstack((unit[keep],high[keep])))
            ii=np.arange(len(keep))
            scores={k:local.fid(np.where(mask[keep],ii+len(ii),ii)) for k,mask in masks.items()}
        else:
            scores=score(all_bank,keep,n)
        group_scores.append(scores)
    effects={}
    for k in NAMES[1:]:
        vals=np.array([s['content']-s[k] for s in group_scores])
        diff=full['content']-full[k]
        se=float(np.sqrt(7/8*np.square(vals-vals.mean()).sum()))
        radius=float(t.ppf(.975,7))*se
        effects[k]=dict(delta=diff,deleted=vals.tolist(),se=se,approximate_t95=[diff-radius,diff+radius])
    return dict(scores=full,independent_svd=direct,content_minus=effects,masks={k:v.tolist() for k,v in masks.items()},
                high_counts={k:int(m.sum()) for k,m in masks.items()},n=n,real_n=len(real),
                groups=groups.tolist(),seed=DELETE,real_deleted=matched)


def train_subsets(text,images,reference,labels,seed,options):
    """Build each fold's image Gram and text design exclusively from its own training rows."""
    n=len(labels)
    validation=np.full(n,np.nan)
    fits=[]
    for k in range(4):
        train=np.flatnonzero(labels!=k)
        test=np.flatnonzero(labels==k)
        require(len(train)*4==3*n and len(test)*4==n,'Expected four equal folds')
        bank=reference.bind(np.vstack((images['unit'][train],images['challenger'][train])))
        lo=np.arange(len(train))
        model,d=optimize(bank,lo,lo+len(lo),text[train],seed+1+k,**options)
        validation[test]=response(text[test],model)
        fits.append(dict(fold=k,training_rows=train.tolist(),validation_rows=test.tolist(),seed=seed+1+k,
                         final=d['final'],trace=d['trace'],input_mean_sha256=ctx.array_hash(text[train].mean(0))))
    require(np.isfinite(validation).all(),'Missing prediction on one or more held-out prompts')
    return validation,fits



def train():
    protocol=registration()
    rows=read(ctx.TRAIN)
    ids,images,full_text,real,bank,base_t5=prior.training()
    n=len(rows)
    one=read(original.OUT/'selection.json')
    require(n==128 and ids==one['ids']==[r['id'] for r in rows] and one['protocol']==digest(original.OUT/'protocol.json'),
            'Different original schnell fit bank')
    w,b,info=ctx.read_weights('schnell',full=False)
    require(one['checkpoint']==info==base_t5['checkpoint'],'Different original context projection')
    raw,proof=token.collect('schnell',rows,info['source'])
    old_inputs=base_t5['train_conditions']
    require(proof['ids']==ids and proof['full_mean_sha256']==old_inputs['mean_sha256'] and
            all(a['id']==b['id'] and a['t5_bf16_sha256']==b['t5_bf16_sha256'] for a,b in zip(
                proof['rows'],old_inputs['rows'],strict=True)),'Training T5 words differ from original source')
    x=raw @ w.double().numpy().T + b.double().numpy()
    require(x.shape==full_text.shape==(n,3072) and raw.shape==(n,4096),'Different text shape')
    labels=folds(ids)
    require(labels.tolist()==one['folds'],'Changed fold assignments')
    lo=np.arange(n)
    logit,folds_proof=train_subsets(x,images,FixedReference(real),labels,SEED,prior.OPTIONS)
    head,details=optimize(bank,lo,lo+n,x,SEED+5,**prior.OPTIONS)
    portable=ctx.fold_model(w.double().numpy(),b.double().numpy(),head)
    flat=response(raw,portable)
    require(np.allclose(flat,response(x,head),rtol=0,atol=1e-8)
            and np.array_equal(flat>0,response(x,head)>0),'Folding changed content policy')
    mc=mc_expected(bank,lo,lo+n,{n:np.asarray(details[k]) for n,k in
                    [('initial','initial_probability'),('learned','final_probability')]},SEED+6)
    stats={}
    for stage,choices in [('oof',logit>0),('full',flat>0)]:
        m={k:np.asarray(one['masks'][key],bool) for k,key in
           [('full_expected','rb_'+stage),('old_t5','t5_'+stage),('unit','unit'),('high','high')]}
        m['content']=choices
        stats[stage]=physical_fid(images,real,m,False)
        for role,field in [('full_expected','rb_'+stage),('old_t5','t5_'+stage),('unit','unit'),('high','high')]:
            require(abs(stats[stage]['scores'][role]-one['score_against_real2500'][field])<1e-7,'Different original OOF or fit comparator')
    store_result(OUT/'train_conditions.json',proof)
    store_result(OUT/'selection.json',dict(protocol=protocol,source=digest(original.OUT/'selection.json'),ids=ids,
                 checkpoint=info,projected=head,folded=portable,conditions=digest(OUT/'train_conditions.json'),
                 content_projection_sha256=ctx.array_hash(x),folds=labels.tolist(),fold_fits=folds_proof,seed=SEED,
                 threshold=0,score_sign='positive high; zero or negative unit',oof_logits=logit.tolist(),training_logits=flat.tolist(),
                 fullfit=details,stochastic_training=mc,original_stochastic_training=one['stochastic_training_fid'],fit=stats))
    print('Content-trained expected image FID',mc,'OOF and full physical FID',
          stats['oof']['scores'],stats['full']['scores'],flush=True)


def secondary(count,n,scores,changed):
    return 0<count<n and scores['content']<min(scores[k] for k in ('unit','high','full_expected')) and changed<80


def development():
    proto=registration()
    fitted=read(OUT/'selection.json')
    require(proto==fitted['protocol'] and fitted['conditions']==digest(OUT/'train_conditions.json'),
            'Frozen fit or input evidence changed')
    trained=read(original.OUT/'selection.json')
    earlier=read(ctx.OUT/'selection.json')['models']
    common=read(ctx.PANELS['schnell'])
    transfer_rec=read(transfer.OUT/'result.json')
    ids=[r['id'] for r in common]
    require(ids==transfer_rec['ids'] and not set(ids)&set(fitted['ids'])
            and transfer_rec['inputs'][str((original.OUT/'selection.json').relative_to(ROOT))]==fitted['source'],
            'Historical comparison changes source policy, prompt or seed')
    fast_ids,schnell_bank,_=prior.originals('holdout')
    require(fast_ids==ids,'Schnell historical unit/high donor rows changed')
    design=read(dev.policy.SOURCE/'design.json')
    dev_images,dev_proof,dev_real=dev.controls(design,read(ctx.TRAIN),common)
    dev_bank=dict(unit=dev_images['unit'],challenger=dev_images['challenger'],reference=dev_real)
    require(dev_proof==transfer_rec['native_feature_archives'],'Different physical dev unit/high PNGs')
    full_disagreements=transfer_rec['differences']['schnell_expected__dev_expected']
    require(full_disagreements==80,'Changed original full-position instability')
    out,choice,features,inputs={}, {}, {}, {}
    for model,bank in [('schnell',schnell_bank),('dev',dev_bank)]:
        raw,proof=token.collect(model,common,earlier[model]['checkpoint']['source'])
        word_index=0 if model=='schnell' else 1
        require(proof['ids']==ids and all(a['id']==b['id'] and a['cache_sha256']==b['file_sha256'][word_index]
                 and a['t5_bf16_sha256']==b['t5_sha256'][word_index] for a,b in zip(
                 proof['rows'],transfer_rec['conditions']['rows'],strict=True)),'Historical text bytes changed')
        store_result(OUT/(model+'_conditions.json'),proof)
        inputs[model]=digest(OUT/(model+'_conditions.json'))
        features[model]=raw
        selected=response(raw,fitted['folded'])>0
        choice[model]=selected
        masks=dict(content=selected,full_expected=np.array(transfer_rec['masks'][model+'_expected']),
                   old_t5=np.array(transfer_rec['masks'][model+'_t5']),unit=np.zeros(len(ids),bool),high=np.ones(len(ids),bool))
        stats=physical_fid(bank,bank['reference'],masks,True)
        parent=read(original.OUT/'development256.json')['scores'] if model=='schnell' else transfer_rec['results']['matched256']['scores']
        for role,target in [('unit','unit'),('high','high'),('old_t5','t5' if model=='schnell' else 'dev_t5'),
                            ('full_expected','rb' if model=='schnell' else 'dev_expected')]:
            require(abs(stats['scores'][role]-parent[target])<1e-7,'Historical comparator score differs')
        input_only=response(raw,trained['folded'])>0
        stats.update(change_vs_full=int(np.sum(selected!=masks['full_expected'])),
                     old_weights_on_content=dict(high=int(input_only.sum()),mask=input_only.tolist(),
                     changes_vs_full=int((input_only!=masks['full_expected']).sum()),changes_vs_trained=int((selected!=input_only).sum())))
        out[model]=stats
    switches=int((choice['schnell']!=choice['dev']).sum())
    # Full-position mean matrices are verified against the same 256 prompts by the original cross-model audit.
    paired=read(ctx.OUT/'routes_schnell.json')
    full_cmp=paired['cross_model']['mean_t5']
    discrepancy=ctx.comparison(features['dev'],features['schnell'])
    score=out['schnell']['scores']
    gate=secondary(out['schnell']['high_counts']['content'],len(common),score,switches)
    store_result(OUT/'development.json',dict(protocol=proto,selection=digest(OUT/'selection.json'),ids=ids,
                 input_receipts=inputs,physical_dev=dev_proof,physical_schnell=digest(ctx.DONOR['schnell']/'holdout_sources.json'),
                 content_crossmodel_switches=switches,full_crossmodel_switches=full_disagreements,
                 old_weights_on_content_crossmodel_switches=sum(a!=b for a,b in zip(
                 out['schnell']['old_weights_on_content']['mask'],out['dev']['old_weights_on_content']['mask'],strict=True)),
                 content_input_difference=discrepancy,full_input_difference=full_cmp,panels=out,
                 secondary_2000_eligible=gate,zero_new_native_calls=True,latency=None))
    print('Schnell and dev FID256',score,out['dev']['scores'],'switches content, full',switches,full_disagreements,'gate',gate,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('register','train','development'))
    torch.set_num_threads(1)
    {'register':registration,'train':train,'development':development}[p.parse_args().stage]()
