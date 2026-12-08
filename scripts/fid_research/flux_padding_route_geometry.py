"""Attribute a fixed FLUX router's 512-minus-256 score change on the same cached text."""
import ast
from hashlib import sha256
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import textwrap

import numpy as np
from scipy.stats import spearmanr
import torch
from diffusers import FluxPipeline
from diffusers.loaders import TextualInversionLoaderMixin
from transformers import T5TokenizerFast
from transformers.models.t5.modeling_t5 import T5Stack

import flux_schnell_dev_transfer as transfer
from atomic_metadata import atomic_write_text

ctx = transfer.ctx
ROOT, digest, read, require = ctx.ROOT, ctx.digest, ctx.read, ctx.require
OUT = ROOT/'results/flux_dev/padding_route_geometry_v1'
DESIGN = '69a9cc7e3272bf03cfa04289ab35a945da11887077ea224607f0afceebdddab0'
SUPPORT = '65d0120c9d2dd7eee95dbdbc3e5a8a4be3b2d0f0848008f642cb4c27700b8f89'
TERMS = ('active_fraction','active_mean','pad_mean')
HEADS = ('expected_logit','t5_cost')
LEVELS = (0, .1, .25, .5, .75, .9, 1.)


def decompose(a,b):
    """Average marginal contributions over all six orders of fraction, active and pad means."""
    f0,c0,p0 = a
    f1,c1,p1 = b
    favg = (f1+f0)/2
    return np.stack(((f1-f0)*(c1+c0-p1-p0)/2,favg*(c1-c0),(1-favg)*(p1-p0)),axis=-1)


def high(head, value):
    return value>0 if head=='expected_logit' else value<0


def check_tokens(ids,mask,raw,eos,pad):
    n = int(mask.sum())
    expected = raw if len(raw)<=len(ids) else raw[:len(ids)-1]+[eos]
    require(0<n<=len(ids) and np.array_equal(mask,np.arange(len(ids))<n),'Empty active set or nonsuffix padding')
    require(raw.count(eos)==1 and raw[-1]==eos and list(ids[:n])==expected and ids[n-1]==eos
            and np.all(ids[n:]==pad) and pad not in ids[:n], 'Truncation, foreign EOS or mismatched real token IDs')
    return n


def token_sources(rows,prior):
    fast_prov = ROOT/'artifacts/embeddings/flux/provenance.json'
    slow_prov = ctx.flux_dev.BASE_RECEIPT
    fast,slow = read(fast_prov),ctx.flux_dev.provenance('encoder')['encoder_provenance']
    require(fast['sha256']==prior['source_checkpoint']['source'] and slow['sha256']==prior['target_checkpoint']['source']
            and all(fast[k]==slow[k]==version(k) for k in ('diffusers','transformers')), 'Wrong cached encoder provenance')
    source = inspect.getsource(FluxPipeline._get_t5_prompt_embeds)
    node = ast.parse(textwrap.dedent(source))
    calls = [n for n in ast.walk(node) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='text_encoder_2']
    require(len(calls)==1 and len(calls[0].args)==1 and all(k.arg=='output_hidden_states' for k in calls[0].keywords)
            and ast.unparse(calls[0].args[0])=='text_input_ids.to(device)' and 'text_input_ids = text_inputs.input_ids' in source
            and 'padding="max_length"' in source and 'truncation=True' in source, 'Changed Flux T5 input or mask handling')
    forward = inspect.getsource(T5Stack.forward)
    require('if attention_mask is None and not is_torchdynamo_compiling():' in forward and
            'attention_mask = torch.ones(batch_size, mask_seq_length' in forward and
            'causal_mask = attention_mask[:, None, None, :]' in forward, 'Changed T5 encoder default attention mask')
    shards = {k:v['sha256'] for k,v in fast['components']['text_encoder_2']['files'].items()}
    require(shards=={k.split('/',1)[1]:v for k,v in slow['component_sha256'].items() if k.startswith('text_encoder_2/')},
            'Different T5 model on the two sides')
    tokens, proof = {}, {}
    for name,length in [('flux',256),('flux_dev',512)]:
        model = ROOT/'artifacts/models'/name
        path = model/'tokenizer_2'
        expected = ({k:v['sha256'] for k,v in fast['components']['tokenizer_2']['files'].items()} if name=='flux' else
                    {k.split('/',1)[1]:v for k,v in slow['component_sha256'].items() if k.startswith('tokenizer_2/')})
        actual = {p.name:digest(p) for p in path.iterdir() if p.is_file()}
        require(actual==expected and read(model/'model_index.json')['tokenizer_2']==['transformers','T5TokenizerFast'],
                'Different tokenizer bytes or class')
        tok = T5TokenizerFast.from_pretrained(path,local_files_only=True)
        prompts = TextualInversionLoaderMixin().maybe_convert_prompt([r['prompt'] for r in rows],tok)
        batch = tok(prompts,padding='max_length',max_length=length,truncation=True,return_length=False,
                    return_overflowing_tokens=False,return_tensors='np')
        unpadded = tok(prompts,padding=False,truncation=False)['input_ids']
        ids,mask = batch.input_ids,batch.attention_mask
        lengths = [check_tokens(i,m,raw,tok.eos_token_id,tok.pad_token_id) for i,m,raw in zip(ids,mask,unpadded,strict=True)]
        tokens[name]=(ids,mask,lengths,unpadded)
        proof[name]=dict(files=actual,model_index=digest(model/'model_index.json'),token_ids_sha256=ctx.array_hash(ids),
                         masks_sha256=ctx.array_hash(mask),eos_id=tok.eos_token_id,pad_id=tok.pad_token_id)
    ids,mask,ns,unbounded=tokens['flux']
    longer,longmask,nl,other=tokens['flux_dev']
    require(unbounded==other and np.array_equal(mask,longmask[:,:256]),'Different tokenization or mask prefix')
    same=(ids==longer[:,:256]).all(1)
    raw_lengths=np.array(list(map(len,unbounded)))
    require(np.array_equal(same,raw_lengths<=256) and np.array_equal(ids[:,:255],longer[:,:255]),
            'Unexpected token prefix beyond source-side EOS replacement')
    lengths=np.stack([ns,nl,raw_lengths],axis=1)
    return lengths,dict(tokenizers=proof,encoder_shards_from_cache_receipts=shards,
        cache_provenance={str(p.relative_to(ROOT)):digest(p) for p in (fast_prov,slow_prov)},
        diffusers=version('diffusers'),transformers=version('transformers'),torch=str(torch.__version__),
        source_sha256={name:sha256(inspect.getsource(f).encode()).hexdigest() for name,f in
                       [('flux_t5',FluxPipeline._get_t5_prompt_embeds),('t5_stack_forward',T5Stack.forward)]},
        equal_prefix_rows=int(same.sum()),truncated_rows=[int((raw_lengths>n).sum()) for n in (256,512)],
        encoder_mask='No tokenizer mask is passed. Eager T5 encoder constructs an all-ones mask.')


def summary(x):
    return dict(mean=float(x.mean()),mean_abs=float(np.abs(x).mean()),quantiles=np.quantile(x,LEVELS).tolist())


def rank(x,y):
    if np.unique(x).size<2 or np.unique(y).size<2:
        return None
    return float(spearmanr(x,y).statistic)


def summarize(head,margins,parts,lengths,masses=None):
    start,stop = margins.T
    before,after = high(head,start),high(head,stop)
    switched = before!=after
    drift = stop-start
    valid = np.isfinite(parts).all(1)
    groups = {}
    for name,mask in [('all',np.ones(len(before),bool)),('switched',switched),('stable',~switched),
                      ('unit_to_high',~before&after),('high_to_unit',before&~after)]:
        subset = mask&valid
        result = dict(n=int(mask.sum()),three_term_n=int(subset.sum()),truncated_256=int((mask&(lengths>256)).sum()))
        if mask.any():
            result.update(length=summary(lengths[mask]),total=summary(drift[mask]))
            if masses is not None:
                result['masses'] = {key:summary(masses[mask,j]) for j,key in enumerate(('active','pad'))}
        if subset.any():
            absolute = np.abs(parts[subset]).sum(axis=0)
            share = absolute/absolute.sum() if absolute.sum() else np.zeros(3)
            result.update(terms={
                k:dict(**summary(parts[subset,j]),absolute_component_mass_share=float(share[j]),
                       agrees_with_actual_drift=int((np.sign(parts[subset,j])==np.sign(drift[subset])).sum()),
                       crosses_original_threshold_alone=int((high(head,start[subset]+parts[subset,j])!=before[subset]).sum()))
                for j,k in enumerate(TERMS)})
        groups[name]=result
    effects = dict(total=drift,**{k:parts[:,j] for j,k in enumerate(TERMS)})
    return dict(groups=groups,high_counts=[int(before.sum()),int(after.sum())],
                exact_zero_counts=(margins==0).sum(0).tolist(),
                max_reconstruction_error=float(np.abs(parts[valid].sum(1)-drift[valid]).max()),
                length_spearman={k:dict(signed=rank(lengths[np.isfinite(v)],v[np.isfinite(v)]),
                                        absolute=rank(lengths[np.isfinite(v)],np.abs(v[np.isfinite(v)]))) for k,v in effects.items()})


def main():
    torch.set_num_threads(1)
    require(digest(OUT/'design.md')==DESIGN and digest(OUT/'token_support.md')==SUPPORT,'Frozen decomposition plan changed')
    original=transfer.OUT/'result.json'
    prior=read(original)
    panel=ctx.PANELS['schnell']
    heads=[transfer.schnell.OUT/'selection.json',ctx.OUT/'selection.json']
    for p in [panel,*heads,Path(transfer.__file__)]:
        require(prior['inputs'][str(p.relative_to(ROOT))]==digest(p),'Different source of historical decisions or prompts')
    models=[read(heads[0])['folded'],read(heads[1])['models']['schnell']['folded']]
    weights=np.array([m['weights'] for m in models],np.float64).T
    bias=np.array([m['intercept'] for m in models],np.float64)
    rows=read(panel)
    require(len(rows)==256 and [r['id'] for r in rows]==prior['ids'],'Different historical 256')
    lengths,source=token_sources(rows,prior)
    contributions,margins,records,masses=[],[],[],[]
    check=0.
    for i,(r,ns,proof) in enumerate(zip(rows,lengths,prior['conditions']['rows'],strict=True)):
        require((r['id'],r['seed'])==(proof['id'],proof['seed']),'Source conditioning order changed')
        factors,raw,mass=[],[],[]
        for j,(which,checkpoint) in enumerate([('schnell','source_checkpoint'),('dev','target_checkpoint')]):
            encoder=prior[checkpoint]['source']
            x=ctx.read_text(which,r,encoder)['prompt_embeds'][0]
            path=(ROOT/'artifacts/embeddings/flux'/(ctx.encoder_cache_key(r)+'.pt')) if j==0 else ctx.flux_dev.embedding_path(r)
            require(transfer.wordhash(x)==proof['t5_sha256'][j] and digest(path)==proof['file_sha256'][j],
                    'Different raw BF16 conditioning or cache file')
            n=int(ns[j])
            c=x[:n].mean(0,dtype=torch.float64).numpy() @ weights
            p=x[n:].mean(0,dtype=torch.float64).numpy() @ weights if n<len(x) else None
            f=n/len(x)
            factors.append((f,c,p))
            mass.append(np.stack([f*c,(1-f)*p if p is not None else np.zeros_like(c)],axis=-1))
            v=x.mean(0,dtype=torch.float64).numpy() @ weights+bias
            reported=np.array([prior['raw_margins'][which][h][i] for h in HEADS])
            check=max(check,float(np.abs(v-reported).max()),float(np.abs(mass[-1].sum(1)+bias-v).max()))
            for h,head in enumerate(HEADS):
                maskkey=which+('_expected' if h==0 else '_t5')
                require(bool(high(head,v[h]))==prior['masks'][maskkey][i],'Different original threshold decision')
            raw.append(v)
        identified=all(p is not None for _,c,p in factors)
        parts=decompose(*factors) if identified else np.full((2,3),np.nan)
        masses.append(mass[1]-mass[0])
        require(np.max(np.abs(masses[-1].sum(1)-(raw[1]-raw[0])))<1e-8 and
                (not identified or np.max(np.abs(parts.sum(1)-(raw[1]-raw[0])))<1e-8),'Readout decomposition failed')
        contributions.append(parts)
        margins.append(np.stack(raw,axis=-1))
        records.append(dict(id=r['id'],seed=r['seed'],active_including_eos=ns.tolist(),cache_key=ctx.encoder_cache_key(r),
                            file_sha256=proof['file_sha256'],t5_sha256=proof['t5_sha256'],margins=margins[-1].tolist(),
                            contributions=parts.tolist() if identified else None,mass_contributions=masses[-1].tolist(),
                            projected_active_pad_means=[[c.tolist(),p.tolist() if p is not None else None] for _,c,p in factors]))
    require(check<1e-8,'Different original score or intercept')
    margins,parts,masses=map(np.asarray,(margins,contributions,masses))
    stats={k:summarize(k,margins[:,j],parts[:,j],lengths[:,2],masses[:,j]) for j,k in enumerate(HEADS)}
    flips=(margins[:,:,0]>0)!=(margins[:,:,1]>0)
    flips[:,1]=(margins[:,1,0]<0)!=(margins[:,1,1]<0)
    require(flips.sum(0).tolist()==[80,72],'Previously reported switch count changed')
    result=dict(design=DESIGN,token_support=SUPPORT,code_sha256=digest(Path(__file__)),n=len(rows),inputs={
                str(p.relative_to(ROOT)):digest(p) for p in [original,panel,*heads]},
                conditioning=source,score_columns=list(HEADS),score_length_columns=[256,512],
                term_columns=list(TERMS),factor_axes=['sequence_length','active_or_pad','head'],intercepts=bias.tolist(),
                active_length_columns=['256','512','untruncated'],mass_columns=['active','pad'],
                quantile_probabilities=list(LEVELS),maximum_original_margin_error=check,heads=stats,
                switch_overlap=dict(both=int(flips.all(1).sum()),expected_only=int((flips[:,0]&~flips[:,1]).sum()),
                                    t5_only=int((~flips[:,0]&flips[:,1]).sum()),neither=int((~flips.any(1)).sum())),rows=records)
    path=OUT/'result.json'
    # Compact row tables retain original precision, including all signs used at the threshold.
    if path.exists():
        require(read(path)==result,'Existing route decomposition differs from reconstruction')
    else:
        atomic_write_text(path,json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
    print(json.dumps({h:x['groups']['switched'] for h,x in stats.items()}))
    print(result['switch_overlap'],check)


if __name__=='__main__':
    main()
