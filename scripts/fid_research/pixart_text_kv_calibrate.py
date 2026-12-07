"""Calibrate rank32 up matrices for 56 native PixArt text K/V projections on masked CFG tokens."""
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

from safetensors.torch import load_file, save_file
import torch

from audit_next_round_data import lexical
from benchmark_frozen_runs import exclusive
from blackwell_quant.research.deterministic_down import analytic_offsets, unpack_hidden
from blackwell_quant.research.scope_control import protected_text_kv
from blackwell_quant.runtime import ROOT, embedding_provenance, encoder_cache_key, generate_one, load_pipeline, replace_layers, target_layers
from pixart_last_step_fit import ANCHOR, CONFIG, STATE, draw, read, sha_tensor
from pixart_last_step_paired2000 import objhash
from pixart_terminal_gradient import digest, record
from pixart_terminal_up import pack_up
from run_experiments import state_fingerprint

OUT=ROOT/'results/pixart/text_kv_fid_v1/calibration'
CACHE=ROOT/'artifacts/embeddings/pixart'
LAYERS=tuple(f'transformer_blocks.{i}.attn2.to_{t}' for i in range(28) for t in ('k','v'))
RIDGE=.05


def cache_path(row):
    return CACHE/(encoder_cache_key(row)+'.pt')


def select_rows(anchor,exclude):
    ids={r['id'] for r in exclude}
    texts={lexical(r['prompt']) for r in exclude}
    valid=[r for r in anchor if r['id'] not in ids and lexical(r['prompt']) not in texts]
    if len(valid)!=1000 or len({r['id'] for r in valid})!=1000 or len({lexical(r['prompt']) for r in valid})!=1000:
        raise ValueError('Anchor overlaps an excluded manifest or contains duplicate texts')
    train=[valid[i] for i in draw(valid,'pixart-text-kv-calibration-v1/fit',25)]
    test=[valid[i] for i in draw(valid,'pixart-text-kv-calibration-v1/diagnostic',6,{r['id'] for r in train})]
    if (sorted(Counter(r['category'] for r in train).values())!=[25]*10 or sorted(Counter(r['category'] for r in test).values())!=[6]*10
            or len({lexical(r['prompt']) for r in train+test})!=310):
        raise ValueError('Expected disjoint category-balanced 250/60 prompts')
    return train,test


def embedding(row,encoder):
    saved=torch.load(cache_path(row),weights_only=True,map_location='cpu')
    if saved['model']!='pixart' or saved['prompt']!=row['prompt'] or saved['encoder_provenance_sha256']!=encoder:
        raise ValueError('Embedding cache does not match PixArt training prompt')
    kw=saved['kwargs']
    x=torch.cat([kw[k] for k in ('negative_prompt_embeds','prompt_embeds')])
    m=torch.cat([kw[k] for k in ('negative_prompt_attention_mask','prompt_attention_mask')])
    if x.shape!=(2,300,4096) or x.dtype!=torch.bfloat16 or not torch.isfinite(x).all() or m.shape!=(2,300) or not ((m==0)|(m==1)).all() or min(m.sum(1))<=0:
        raise ValueError('Invalid CFG embedding or token mask')
    return x,m


def register():
    native=read(CONFIG)
    parent=read(ROOT/'results/pixart/fullpanel_up_fid400_v1/design.json')['design']
    pool=read(ANCHOR.parent/'protocol.json')
    if (digest(ANCHOR)!=pool['panels']['anchor1000']['sha256'] or native['state_fingerprint']!=state_fingerprint(STATE)
            or native['state_fingerprint']!=parent['native_state_fingerprint'] or native['backend']!='native' or native['execution_kind']!='native'
            or (native['denoising_steps'],native['resolution'],native['batch_size'])!=(20,1024,1)
            or native['encoder_provenance']!=embedding_provenance('pixart') or any(digest(ROOT/'src/blackwell_quant'/k)!=v for k,v in native['runtime_sha256'].items())):
        raise ValueError('Changed native generator or reference population')
    sources={ROOT/'artifacts/data'/(k+'.json'):v for k,v in pool['excluded_manifest_sha256'].items()}
    sources.update({ANCHOR.parent/(k+'.json'):v['sha256'] for k,v in pool['panels'].items() if k!='anchor1000'})
    excluded=[]
    for p,h in sources.items():
        if digest(p)!=h:
            raise ValueError(f'Changed exclusion {p}')
        excluded.extend(read(p))
    train,test=select_rows(read(ANCHOR),excluded)
    for role,rows in [('fit',train),('diagnostic',test)]:
        record(OUT/(role+'_manifest.json'),rows,immutable=True)
    path=ROOT/'artifacts/models/pixart/transformer/diffusion_pytorch_model.safetensors'
    teacher=digest(path)
    if teacher!=parent['deployed_model_files']['transformer/'+path.name]:
        raise ValueError('Changed original BF16 teacher')
    layer_meta=read(CONFIG.parent/'layer_metadata.json')
    if (set(LAYERS)!={k for k in layer_meta if protected_text_kv(k)} or len(layer_meta)!=280
            or any((layer_meta[k]['execution_kind'],layer_meta[k]['rank'],layer_meta[k]['physical_rank'],layer_meta[k]['outer'])!=
                   ('native_nvfp4',32,32,'unit') for k in LAYERS)):
        raise ValueError('Expected all 56 text K/V layers in the native SVD32 checkpoint')
    deps=[Path(__file__),ROOT/'src/blackwell_quant/runtime.py',ROOT/'src/blackwell_quant/native.py',
          ROOT/'src/blackwell_quant/research/deterministic_down.py',Path(__file__).with_name('pixart_terminal_up.py')]
    from diffusers.models.transformers import pixart_transformer_2d
    from diffusers.pipelines.pixart_alpha import pipeline_pixart_sigma
    from nunchaku.models import linear as nunchaku_linear
    libraries=[Path(m.__file__) for m in (pixart_transformer_2d,pipeline_pixart_sigma,nunchaku_linear)]
    populations={}
    for tag,rows in [('fit',train),('diagnostic',test)]:
        counts=[embedding(r,native['encoder_provenance']['sha256'])[1].sum(1).tolist() for r in rows]
        populations[tag]=dict(negative_tokens=sum(n for n,_ in counts),positive_tokens=sum(p for _,p in counts),
                              max_valid_tokens=max(max(v) for v in counts),ordered_branch_counts_sha256=objhash(counts))
    spec=dict(mask_population=populations,model='PixArt-Sigma',layer_names=list(LAYERS),seeds='MJHQ manifest seeds for ordinary CFG generation. Text K/V depend on text only.',
              fit_count=250,diagnostic_count=60,fit_manifest_sha256=digest(OUT/'fit_manifest.json'),diagnostic_manifest_sha256=digest(OUT/'diagnostic_manifest.json'),
              anchor_sha256=digest(ANCHOR),exclude_by_id_and_normalized_text={str(p.relative_to(ROOT)):v for p,v in sources.items()},
              embedding_hashes={r['id']:digest(cache_path(r)) for r in train+test},encoder_sha256=native['encoder_provenance']['sha256'],
              teacher_sha256=teacher,source_config_sha256=digest(CONFIG),state=native['state_fingerprint'],state_layer_hashes={k:digest(STATE/(k+'.pt')) for k in LAYERS},
              ridge_fraction=RIDGE,fit='No intercept. For each layer fit D on the existing BF16 native down hidden so Ynative + H D.T approximates original BF16 K/V on exactly the same projected captions. '
              'Use captured fused activation/hidden, decode its native accumulator permutation, round H to BF16 before accumulating FP64 Gram and cross moment. '
              'Use branch weights 1/2 and uniform active-token weights within each branch, averaged equally over 250 prompts. D=C (G+.05 trace(G)/32 I)^-1. '
              'Freeze BF16(U_original+D) for every layer. Report weighted original and proposed MSE on all 60 reserved prompts with identical packed inputs per comparison.',
              verification='One normal 20-call 1024 PixArt trajectory at CFG 4.5 and registered seed verifies input embeddings/masks, projected captions and inputs at all 56 K/V layers and all 28 attention masks. '
              'Generate one image only for this contract. All calibration/diagnostic calls then use full 2x300-token projected text only. No image metric enters the fit.',
              artifact='weights.safetensors maps each block full module name plus .original_up and .proposed_up to [1152,32] BF16. Interpolate logical bytes then pack. '
              'All other native parameters and the underlying SM120 GEMM stay in their original representation.',
              source={str(p.relative_to(ROOT)):digest(p) for p in deps},runtime_sources={p.name:digest(p) for p in libraries})
    record(OUT/'protocol.json',spec,immutable=True)
    return train,test,spec


def token_weights(mask):
    if mask.ndim!=2 or mask.shape[0]!=2 or not ((mask==0)|(mask==1)).all() or not (mask.sum(1)>0).all():
        raise ValueError('Each negative and positive prompt needs active tokens')
    return mask.double()/(2*mask.sum(1,keepdim=True))


def solve_update(gram,cross,original):
    gram=(gram.double()+gram.double().T)*.5
    ridge=RIDGE*gram.diagonal().mean()
    if not torch.isfinite(gram).all() or not torch.isfinite(cross).all() or not ridge>0:
        raise ValueError('Invalid text-hidden moments')
    factor=torch.linalg.cholesky(gram+ridge*torch.eye(len(gram),device=gram.device,dtype=gram.dtype))
    d=torch.cholesky_solve(cross.double().T,factor).T
    proposed=(original.to(d.device).double()+d).bfloat16().cpu().contiguous()
    if not torch.isfinite(proposed).all():
        raise ValueError('Nonfinite physical up proposal')
    return proposed,float(ridge)


def save_weights(path,weights):
    if path.exists() and (path.parent/'fit.json').exists():
        saved=load_file(str(path),device='cpu')
        if set(saved)!=set(weights) or any(not torch.equal(saved[k],v) for k,v in weights.items()):
            raise ValueError('Concurrent or differing K/V weight freeze')
        return
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        scratch=Path(f.name)
    try:
        save_file(weights,str(scratch))
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)


def load_calibration():
    lock=read(OUT/'fit.json')
    path=OUT/'weights.safetensors'
    if lock['protocol_sha256']!=digest(OUT/'protocol.json') or lock['weights_sha256']!=digest(path):
        raise ValueError('Changed K/V calibration checkpoint')
    items=load_file(str(path),device='cpu')
    if set(items)!={k+'.'+tag for k in LAYERS for tag in ('original_up','proposed_up')} or set(lock['layers'])!=set(LAYERS):
        raise ValueError('Missing K/V layer or unexpected tensor key')
    out={}
    for k in LAYERS:
        pair=tuple(items[k+'.'+tag] for tag in ('original_up','proposed_up'))
        for w,role in zip(pair,('original','proposed'),strict=True):
            if w.shape!=(1152,32) or w.dtype!=torch.bfloat16 or not torch.isfinite(w).all() or sha_tensor(w)!=lock['layers'][k][role+'_sha256']:
                raise ValueError('Invalid frozen K/V up matrix '+k)
        out[k]=pair
    return out


def capture_contract(pipe,row,encoder,device='cuda'):
    embeds,mask=embedding(row,encoder)
    embeds,mask=embeds.to(device),mask.to(device)
    expected=pipe.transformer.caption_projection(embeds).view(2,300,1152)
    bias=((1-mask.to(expected.dtype))*-10000.).unsqueeze(1)
    counts=Counter()
    def same(a,b,label):
        if a is None or a.shape!=b.shape or not torch.equal(a,b):
            raise ValueError(f'Normal PixArt input differs from cached negative/positive CFG replay at {label}')
    def transformer(_m,_args,kw):
        same(kw['encoder_hidden_states'],embeds,'input embeddings')
        same(kw['encoder_attention_mask'],mask,'input mask')
        counts['transformer']+=1
    def attention(name):
        def check(_m,args,kw):
            same(kw['encoder_hidden_states'],expected,name+' captions')
            same(kw['attention_mask'],bias,name+' attention bias')
            counts[name]+=1
        return check
    def linear(name):
        def check(_m,args):
            same(args[0],expected,name)
            counts[name]+=1
        return check
    with ExitStack() as ctx:
        ctx.enter_context(pipe.transformer.register_forward_pre_hook(transformer,with_kwargs=True))
        for k in LAYERS:
            ctx.enter_context(pipe.transformer.get_submodule(k).register_forward_pre_hook(linear(k)))
            if k.endswith('.to_k'):
                a=k.rsplit('.',1)[0]
                ctx.enter_context(pipe.transformer.get_submodule(a).register_forward_pre_hook(attention(a),with_kwargs=True))
        image=generate_one(pipe,'pixart',row,1024,20)
    if len(counts)!=85 or any(v!=20 for v in counts.values()) or image.size!=(1024,1024):
        raise ValueError('Incomplete normal CFG path coverage')
    return dict(id=row['id'],seed=row['seed'],calls=dict(counts),input_sha256=sha_tensor(embeds),projected_sha256=sha_tensor(expected),
                mask_sha256=sha_tensor(mask),valid_tokens=mask.sum(1).tolist())


def projected_rows(pipe,rows,spec):
    output=[]
    for r in rows:
        path=cache_path(r)
        if digest(path)!=spec['embedding_hashes'][r['id']]:
            raise ValueError('Changed training embedding')
        em,mask=embedding(r,spec['encoder_sha256'])
        x=pipe.transformer.caption_projection(em.cuda()).view(2,300,1152).contiguous()
        if x.dtype!=torch.bfloat16 or not torch.isfinite(x).all():
            raise ValueError('Invalid projected text input')
        output.append((x,token_weights(mask).cuda()))
    return output


def replay_layer(layer,teacher,rows,original,proposed=None):
    target=layer.native
    orig_packed=pack_up(original).to(target.proj_up)
    if (not torch.equal(target.proj_up,orig_packed) or target.precision!='nvfp4' or layer.outer!='unit'
            or layer.physical_in!=1152 or layer.physical_out!=1152 or (layer.rank,layer.physical_rank)!=(32,32)):
        raise ValueError('Live native K/V projection differs from physical SVD32')
    candidate=None if proposed is None else pack_up(proposed).to(target.proj_up)
    lut=analytic_offsets().to(target.proj_up.device)
    gram=torch.zeros((32,32),dtype=torch.float64,device=lut.device)
    cross=torch.zeros((1152,32),dtype=torch.float64,device=lut.device)
    error=torch.zeros((2,2),dtype=torch.float64,device=lut.device)
    qmethod=target.quantize
    captured=[]
    def capture(*a,**kw):
        packed=qmethod(*a,**kw)
        captured.append(packed)
        return packed
    with patch.object(target,'quantize',capture):
        for x,w in rows:
            teacher_y=teacher(x)
            orig_y=layer(x)
            if len(captured)!=1 or layer.last_execution!='native_nvfp4_baseline' or orig_y.shape!=x.shape:
                raise ValueError('Expected one native K/V forward with captured fused hidden')
            q,s,hidden=captured.pop()
            if hidden.shape!=(768,32) or hidden.dtype!=torch.float32:
                raise ValueError('Changed packed native text hidden layout')
            residual=teacher_y.double()-orig_y.double()
            error[0]+=(residual.square().mean(-1)*w).sum(1)
            if candidate is None:
                h=unpack_hidden(hidden,lut)[:600].bfloat16().double()
                weighted=h*w.reshape(-1,1)
                gram.addmm_(h.T,weighted)
                cross.addmm_(residual.reshape(-1,1152).T,weighted)
            else:
                try:
                    target.proj_up.copy_(candidate)
                    y=torch.empty_like(orig_y).view(600,1152)
                    actual=target.forward_quant(q,s,hidden,output=y)
                    if actual.data_ptr()!=y.data_ptr():
                        raise ValueError('Native K/V replay failed to populate the output')
                finally:
                    target.proj_up.copy_(orig_packed)
                error[1]+=((teacher_y.double()-y.view_as(orig_y).double()).square().mean(-1)*w).sum(1)
    n=len(rows)
    return gram/n,cross/n,error/n


def branch_mse(row):
    return dict(mean=float(row.sum()),negative=float(2*row[0]),positive=float(2*row[1]))


@torch.inference_mode()
def execute(train,test,spec):
    finished=OUT/'completion.json'
    if finished.exists():
        done=read(finished)
        load_calibration()
        if (done['protocol_sha256']!=digest(OUT/'protocol.json') or done['fit_sha256']!=digest(OUT/'fit.json')
                or done['checkpoint_sha256']!=digest(OUT/'weights.safetensors') or done['native_contract_sha256']!=digest(OUT/'native_contract.json')
                or done['status']!='measured' or done['diagnostic_count']!=len(test) or set(done['diagnostic_mse'])!=set(LAYERS)):
            raise ValueError('Published K/V diagnostic does not match its calibration')
        return
    exclusive()
    if torch.cuda.get_device_capability()!=(12,0) or '5090' not in torch.cuda.get_device_name():
        raise ValueError('Requires native RTX 5090 SM120')
    torch.set_num_threads(4)
    pipe=load_pipeline('pixart')
    teachers={k:m for k,m in target_layers(pipe.transformer).items() if protected_text_kv(k)}
    if set(teachers)!=set(LAYERS) or any(m.weight.dtype!=torch.bfloat16 for m in teachers.values()):
        raise ValueError('Unmatched original BF16 K/V teachers')
    replaced=replace_layers(pipe.transformer,STATE,'native')
    pipe.transformer.eval().requires_grad_(False)
    if len(replaced)!=280 or any(replaced[k]['execution_kind']!='native_nvfp4' for k in LAYERS):
        raise ValueError('Incomplete SVD32 native installation')
    orig={k:torch.load(STATE/(k+'.pt'),map_location='cpu',weights_only=True)['up'].bfloat16().contiguous() for k in LAYERS}
    proof=OUT/'native_contract.json'
    if not proof.exists():
        details=capture_contract(pipe,train[0],spec['encoder_sha256'])
        record(proof,dict(protocol_sha256=digest(OUT/'protocol.json'),gpu=torch.cuda.get_device_name(),**details),immutable=True)
    if read(proof)['protocol_sha256']!=digest(OUT/'protocol.json') or read(proof)['id']!=train[0]['id']:
        raise ValueError('Changed native contract')
    if not (OUT/'fit.json').exists():
        captions=projected_rows(pipe,train,spec)
        tensors,stats={},{}
        for k in LAYERS:
            g,c,err=replay_layer(pipe.transformer.get_submodule(k),teachers[k],captions,orig[k])
            proposal,ridge=solve_update(g,c,orig[k])
            tensors[k+'.original_up'],tensors[k+'.proposed_up']=orig[k],proposal
            stats[k]=dict(original_sha256=sha_tensor(orig[k]),proposed_sha256=sha_tensor(proposal),ridge=ridge,
                          gram_sha256=sha_tensor(g),cross_sha256=sha_tensor(c),original_training_mse=branch_mse(err[0]),
                          rounded_delta_rms=float((proposal.double()-orig[k].double()).square().mean().sqrt()))
        path=OUT/'weights.safetensors'
        save_weights(path,tensors)
        record(OUT/'fit.json',dict(protocol_sha256=digest(OUT/'protocol.json'),contract_sha256=digest(proof),weights_sha256=digest(path),
                                  train_count=len(train),layers=stats),immutable=True)
        del captions,tensors
    frozen=load_calibration()
    if read(OUT/'fit.json')['contract_sha256']!=digest(proof):
        raise ValueError('Frozen physical proposals were produced by a different runtime')
    captions=projected_rows(pipe,test,spec)
    per={}
    for k,(old,new) in frozen.items():
        if not torch.equal(orig[k],old):
            raise ValueError('Training and diagnostic sources differ')
        _,_,err=replay_layer(pipe.transformer.get_submodule(k),teachers[k],captions,old,new)
        per[k]=dict(original=branch_mse(err[0]),proposed=branch_mse(err[1]))
    summary={}
    for role in ('k','v'):
        selected=[v for k,v in per.items() if k.endswith('to_'+role)]
        summary[role]={a:{m:sum(v[a][m] for v in selected)/len(selected) for m in ('mean','positive','negative')} for a in ('original','proposed')}
    record(OUT/'completion.json',dict(status='measured',protocol_sha256=digest(OUT/'protocol.json'),fit_sha256=digest(OUT/'fit.json'),
            checkpoint_sha256=digest(OUT/'weights.safetensors'),native_contract_sha256=digest(proof),diagnostic_count=len(test),
            native_layer_count=len(per),diagnostic_mse=per,mean_layer_mse=summary),immutable=True)
    print('Text K/V calibration',summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare',action='store_true')
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(2)
        data=register()
        if not args.prepare:
            execute(*data)
