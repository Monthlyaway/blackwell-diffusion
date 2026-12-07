"""Fit logical rank-32 SANA text K/V up factors with masked, prompt-balanced CPU calibration."""
import argparse
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from diffusers.models.normalization import RMSNorm
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from audit_next_round_data import lexical
import sana_masked_residual_scale as decoder
import pixart_text_kv_calibrate as pixart
from pixart_last_step_fit import sha_tensor
from pixart_terminal_gradient import record

ROOT = decoder.ROOT
OUT = ROOT/'results/sana/masked_kv_fid_transfer_v1'
NAMES = tuple(decoder.NAMES)
KEYS = ('original','proposal')
BRANCHES = ('negative','positive')
SPLITS = ('fit','diagnostic')
MANIFEST = dict(fit='calibration.json',diagnostic='calibration_diagnostic.json')
SHAPE = (2240,32)
read,digest = decoder.read,decoder.digest


def require(ok, text):
    if not ok:
        raise ValueError(text)


def token_population(counts):
    """Weights on valid tokens in prompt-major, then negative/positive branch order."""
    counts=torch.as_tensor(counts)
    require(counts.ndim==2 and counts.shape[1]==2 and counts.shape[0]>0 and
            counts.dtype in (torch.int32,torch.int64) and counts.min()>0,'Each CFG branch needs active tokens')
    n=len(counts)
    w=(1/(2*n*counts.double())).flatten().repeat_interleave(counts.flatten())
    branch=torch.arange(2).repeat(n).repeat_interleave(counts.flatten())
    return w,branch


def active_caption_tokens(cache,row,encoder_sha256):
    require(cache['model']=='sana' and cache['prompt']==row['prompt'] and cache['encoder_provenance_sha256']==encoder_sha256,
            'Cached SANA text or encoder differs from the manifest')
    kw=cache['kwargs']
    saved=[]; counts=[]
    for branch,prefix in zip(BRANCHES,('negative_',''),strict=True):
        x=kw[prefix+'prompt_embeds']
        mask=kw[prefix+'prompt_attention_mask']
        require(x.shape==(1,300,2304) and x.dtype==torch.bfloat16 and mask.shape==(1,300)
                and ((mask==0)|(mask==1)).all(),'Unexpected SANA text embedding or attention mask')
        valid=x[mask.bool()]
        require(len(valid)>0 and (branch!='negative' or len(valid)==1) and torch.isfinite(valid).all(),
                'Invalid positive or empty-negative CFG token population')
        saved.append(valid)
        counts.append(len(valid))
    return torch.cat(saved),counts


def phi_update(hidden,target,base,weights,original):
    """Use PixArt's ridge update on SANA's CPU-decoded hidden/input/output convention."""
    h=hidden.double()
    require(h.shape==(len(weights),original.shape[1]) and target.shape==base.shape==(len(h),len(original))
            and original.dtype==torch.bfloat16 and weights.ndim==1 and (weights>0).all()
            and abs(float(weights.double().sum())-1)<1e-10,'Unaligned or unnormalized ridge inputs')
    weighted=h*weights.double()[:,None]
    gram=h.T@weighted
    cross=(target.double()-base.double()).T@weighted
    return pixart.solve_update(gram,cross,original)


def mse(actual,pred,weights,branch):
    errors=(actual.double()-pred.double()).square().mean(1)
    branch_means={name:float((errors[branch==i]*weights[branch==i]).sum()*2)
                  for i,name in enumerate(BRANCHES)}
    return dict(**branch_means,mean=sum(branch_means.values())/2)


def cache_path(row):
    return ROOT/'artifacts/embeddings/sana'/(decoder.encoder_cache_key(row)+'.pt')


def static_inputs():
    cfg=read(decoder.CFG)
    state_dir=ROOT/cfg['state_dir']
    meta_file=decoder.CFG.with_name('layer_metadata.json')
    meta=read(meta_file)
    enc=decoder.embedding_provenance('sana')
    coverage=read(decoder.MASK/'coverage.json')
    require((cfg['model'],cfg['execution_kind'],cfg['backend'],cfg['resolution'],cfg['denoising_steps'],cfg['batch_size'])==
            ('sana','native','native',1024,20,1) and cfg['state_fingerprint']==decoder.state_fingerprint(state_dir)
            and cfg['encoder_provenance']==enc and enc['sha256']==coverage['encoder_sha256'] and
            all(digest(ROOT/'src/blackwell_quant'/name)==h for name,h in cfg['runtime_sha256'].items()),'Unexpected SANA source')
    require(len(meta)==200 and {k for k in meta if k.endswith(('.attn2.to_k','.attn2.to_v'))}==set(NAMES)
            and all((meta[k]['rank'],meta[k]['physical_rank'],meta[k]['in_features'],meta[k]['out_features'],
                     meta[k]['physical_out'],meta[k]['outer'],meta[k]['execution_kind'])==
                    (32,32,2240,2240,2304,'unit','native_nvfp4') for k in NAMES),'Changed native SANA K/V layer layout')
    teacher_hash=digest(decoder.MODEL)
    require(teacher_hash==coverage['model_sha256'],'Changed original BF16 teacher')
    rows={k:read(OUT/MANIFEST[k]) for k in SPLITS}
    combined=rows['fit']+rows['diagnostic']
    require(len(rows['fit'])==250 and len(rows['diagnostic'])==60 and len({r['id'] for r in combined})==310
            and len({lexical(r['prompt']) for r in combined})==310,
            'Calibration and diagnostic prompts must be disjoint, unique and correctly sized')
    files=[Path(__file__).resolve(),Path(decoder.__file__),Path(pixart.__file__),Path(__file__).with_name('pixart_text_kv_mask.py'),
           Path(__file__).with_name('sana_text_mask_coverage.py'),ROOT/'src/blackwell_quant/quantizer.py',ROOT/'src/blackwell_quant/artifacts.py']
    manifest_sha={k:digest(OUT/name) for k,name in MANIFEST.items()}
    cfg_sha=digest(decoder.CFG)
    design=read(OUT/'design.json')
    require(design['model']=='SANA-1.6B' and design['source_config_sha256']==cfg_sha
            and design['code_sha256']==digest(Path(__file__).with_name('sana_masked_kv_panel.py'))
            and pixart.RIDGE==.05 and design['deployment']['rank']==32
            and all(design['row_files'][k]==MANIFEST[k] and design['manifests'][k]==manifest_sha[k]
                    and design['stage_counts'][k]==len(rows[k]) for k in SPLITS),
            'The fitted population, ridge or model differs from the registered protocol')
    historical=set()
    for source in ('artifacts/data/search.json','artifacts/data/search_confirm256.json'):
        require(digest(ROOT/source)==design['source_manifests_sha256'][source],'Changed historical text manifest')
        historical.update((r['id'],r['prompt']) for r in read(ROOT/source))
    require(all((r['id'],r['prompt']) in historical for r in combined),'Calibration used a nonhistorical prompt')
    return rows,state_dir,dict(design_sha256=digest(OUT/'design.json'),source_config_sha256=cfg_sha,
        state_fingerprint=cfg['state_fingerprint'],teacher_sha256=teacher_hash,encoder_sha256=enc['sha256'],
        layer_metadata_sha256=digest(meta_file),fit_manifest_sha256=manifest_sha['fit'],diagnostic_manifest_sha256=manifest_sha['diagnostic'],
        caption_coverage_sha256=digest(decoder.MASK/'coverage.json'),counts={k:len(v) for k,v in rows.items()},
        sources={str(p.relative_to(ROOT)):digest(p) for p in files},
        state_layer_sha256={k:digest(state_dir/(k+'.pt')) for k in NAMES},
        embeddings={r['id']:digest(cache_path(r)) for r in combined})


def captions(model,rows,source):
    caption=[model.get_tensor('caption_projection.'+k).bfloat16() for k in
             ('linear_1.weight','linear_1.bias','linear_2.weight','linear_2.bias')]
    norm=RMSNorm(2240,eps=1e-5,elementwise_affine=True).bfloat16()
    norm.weight.copy_(model.get_tensor('caption_norm.weight'))
    parts=[]
    counts={}
    populations={}
    for split in SPLITS:
        counts[split]=[]
        for row in rows[split]:
            path=cache_path(row)
            require(digest(path)==source['embeddings'][row['id']],'Text embedding changed during calibration')
            valid,n=active_caption_tokens(decoder.load(path),row,source['encoder_sha256'])
            # Same BF16 projection, approximate GELU and learned caption RMSNorm as the SANA mask diagnostic.
            projected=norm(F.linear(F.gelu(F.linear(valid,*caption[:2]),approximate='tanh'),*caption[2:]))
            require(projected.shape==(sum(n),2240) and projected.dtype==torch.bfloat16 and torch.isfinite(projected).all(),
                    'Invalid SANA projected caption')
            parts.append(projected)
            counts[split].append(n)
        populations[split]=token_population(counts[split])
    return torch.cat(parts),populations,counts


def calibrate_layer(name,state,x,population,weight,bias):
    require(state['layer']==name and state['model']=='sana' and state['up'].shape==SHAPE
            and state['down'].shape==(32,2240) and state['smooth'].shape==(2240,), 'Wrong decoded layer')
    residual,lowrank,target,drift=decoder.project(x,state,weight,bias)
    original=state['up'].bfloat16().contiguous()
    down=(state['down'].bfloat16().double()/state['smooth'].bfloat16().double()).bfloat16()
    hidden=decoder.rounded(x.float()@down.float().T)
    require(torch.equal(hidden@original.float().T,lowrank), 'Hidden and decoded baseline low-rank projection disagree')
    before=decoder.predict(residual,lowrank,bias,1.)
    fit_weights=population['fit'][0]
    cut=len(fit_weights)
    proposal,ridge=phi_update(hidden[:cut],target[:cut],before[:cut],fit_weights,original)
    after=decoder.predict(residual,hidden@proposal.float().T,bias,1.)
    metrics={}
    start=0
    for split in SPLITS:
        wt,branch=population[split]
        section=slice(start,start+len(wt))
        metrics[split]=dict(original=mse(target[section],before[section],wt,branch),
                            proposal=mse(target[section],after[section],wt,branch))
        start+=len(wt)
    require(start==len(x),'Unaccounted caption rows')
    return original,proposal,dict(original_sha256=sha_tensor(original),proposal_sha256=sha_tensor(proposal),
        ridge=ridge,converter_max_code_drift=drift,rounded_delta_rms=float((proposal.float()-original.float()).square().mean().sqrt()),
        local_mse=metrics)


def verify_tensor_bank(tensors,layers):
    require(set(tensors)=={name+'.'+key for name in NAMES for key in KEYS} and set(layers)==set(NAMES),'Incomplete SANA proposal keys')
    output={}
    for name in NAMES:
        pair=tuple(tensors[name+'.'+key] for key in KEYS)
        for key,tensor in zip(KEYS,pair,strict=True):
            require(tensor.shape==SHAPE and tensor.dtype==torch.bfloat16 and torch.isfinite(tensor).all()
                    and sha_tensor(tensor)==layers[name][key+'_sha256'],'Invalid logical up matrix '+name+'.'+key)
        output[name]=pair
    return output


def load_proposals():
    receipt=read(OUT/'calibration_receipt.json')
    archive=OUT/'proposals.safetensors'
    require(receipt['design_sha256']==digest(OUT/'design.json') and receipt['source_config_sha256']==digest(decoder.CFG)
            and receipt['fit_manifest_sha256']==digest(OUT/MANIFEST['fit']) and receipt['diagnostic_manifest_sha256']==digest(OUT/MANIFEST['diagnostic'])
            and receipt['weights_sha256']==digest(archive),'Changed proposal receipt or archive')
    return verify_tensor_bank(load_file(str(archive),device='cpu'),receipt['layers'])


def summarize(layers):
    summaries={}
    for split in SPLITS:
        summaries[split]={}
        for axis in ('k','v'):
            data=[v['local_mse'][split] for k,v in layers.items() if k.endswith('to_'+axis)]
            summaries[split][axis]={tag:{b:sum(x[tag][b] for x in data)/len(data) for b in (*BRANCHES,'mean')} for tag in KEYS}
    return summaries


@torch.inference_mode()
def fit_or_verify(verify):
    rows,state_dir,source=static_inputs()
    marker=OUT/'calibration_receipt.json'
    if marker.exists():
        result=read(marker)
        require(all(result[k]==v for k,v in source.items()) and result['mean_layer_mse']==summarize(result['layers']),
                'Changed calibration inputs, code or local diagnostics')
        bound=load_proposals()
        for k in NAMES:
            require(torch.equal(bound[k][0],decoder.load(state_dir/(k+'.pt'))['up'].bfloat16()),'Changed physical baseline at '+k)
        return result
    if verify:
        raise FileNotFoundError(marker)
    layers,bank={},{}
    with safe_open(decoder.MODEL,framework='pt',device='cpu') as teacher:
        x,population,counts=captions(teacher,rows,source)
        print('Valid tokens', {s:torch.tensor(v).sum(0).tolist() for s,v in counts.items()},flush=True)
        for i,name in enumerate(NAMES,1):
            state=decoder.load(state_dir/(name+'.pt'))
            weight,bias=[teacher.get_tensor(name+'.'+k).bfloat16() for k in ('weight','bias')]
            orig,new,stats=calibrate_layer(name,state,x,population,weight,bias)
            bank[name+'.original'],bank[name+'.proposal']=orig,new
            layers[name]=dict(**stats,state_sha256=source['state_layer_sha256'][name])
            print('SANA CPU calibration',i,'/',len(NAMES),name,flush=True)
    out=OUT/'proposals.safetensors'
    if not out.exists():
        with TemporaryDirectory(dir=OUT) as tmp:
            stage=Path(tmp)/'proposals.safetensors'
            save_file(bank,str(stage))
            stage.replace(out)
    verify_tensor_bank(load_file(str(out),device='cpu'),layers)
    result=dict(**source,weights_sha256=digest(out),layers=layers,mean_layer_mse=summarize(layers),
        scope='CPU decoded NVFP4 projection with BF16 boundaries and FP32 matmuls. Local diagnostic only.',
        recipe='FP64 LS increment on decoded BF16 hidden. Equal prompt and CFG branch mass, uniform active tokens. Ridge 0.05 times mean Gram diagonal. BF16(original + delta).',
        rank=32,logical_shape=list(SHAPE),native_physical_output=2304,updated_projection_count=40,unchanged_projection_count=160,
        unchanged_in_all_200=['NVFP4 residual codes and scales','down','smooth','bias'],ridge_fraction=pixart.RIDGE,
        branch_counts_order=list(BRANCHES),prompt_token_counts={s:[dict(id=r['id'],negative=n[0],positive=n[1])
            for r,n in zip(rows[s],counts[s],strict=True)] for s in SPLITS},
        branch_weights=dict(negative=.5,positive=.5),new_generated_images=0)
    record(marker,result,immutable=True)
    load_proposals()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('fit','verify'))
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with (OUT/'.calibration.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        res=fit_or_verify(args.stage=='verify')
    print('SANA CPU K/V',res['counts'],res['weights_sha256'],res['mean_layer_mse']['diagnostic'],flush=True)


if __name__=='__main__':
    main()
