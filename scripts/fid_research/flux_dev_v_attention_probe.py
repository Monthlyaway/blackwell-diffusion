"""Evaluate physical V-only gain directions with first-step dev teacher attention held fixed."""
from contextlib import ExitStack
from pathlib import Path

from diffusers.models.transformers.transformer_flux import apply_rotary_emb
import numpy as np
from safetensors import safe_open
import torch

from blackwell_quant.quantizer import nvfp4
from blackwell_quant.research import flux_dev
import flux_dev_text_ff_inputs as inputs
import flux_dev_packed_weight_audit as packed
from search_fid_features import ROOT, digest
from search_flux_gains import save

OUT=ROOT/'results/flux_dev/v_row_gain_fid_v1/attention_probe'
CAL=OUT.parent/'calibration'
HEADS=[2,8,14,20]
CHANNELS=[16,48,80,112]
IND=torch.tensor([128*h+j for h in HEADS for j in CHANNELS])
QUERY=torch.cat((torch.arange(16)*32+16,512+torch.arange(16)*256+128))
STATES=('unit','plus','minus')


def observe(model, row, proof, encoder):
    raw={}
    def keep(key, part, before=False):
        def hook(_mod, args, output=None):
            value=args[0] if before else output
            raw[key]=part(value).detach().contiguous()
        return hook
    with ExitStack() as stack:
        def hook(mod,f,pre=False):
            reg=mod.register_forward_pre_hook if pre else mod.register_forward_hook
            stack.callback(reg(f).remove)
        def pos_hook(_mod,args,output):
            raw['rotary']=output
        hook(model.pos_embed,pos_hook)
        for b,block in enumerate(model.transformer_blocks):
            for stream, get_v, q, k, out in [
                ('text',block.attn.add_v_proj,block.attn.norm_added_q,block.attn.norm_added_k,block.attn.to_add_out),
                ('image',block.attn.to_v,block.attn.norm_q,block.attn.norm_k,block.attn.to_out[0])]:
                key=(b,stream)
                hook(get_v,keep((*key,'x'),lambda x:x[0],True),True)
                hook(get_v,keep((*key,'teacher_v'),lambda x:x[0,:,IND]))
                for letter,mod in [('q',q),('k',k)]:
                    hook(mod,keep((*key,letter),lambda x:x[:,:,HEADS,:]))
                hook(out,keep((*key,'teacher_out'),lambda x:x[0,:,IND],True),True)
        inputs.capture(model,row,proof,encoder)
    return raw


def state_rows():
    receipt=inputs.read(CAL/'completion.json')
    if receipt['checkpoint_sha256']!=flux_dev.NATIVE_SHA256 or receipt['status']!='measured':
        raise ValueError('Wrong V calibration or base model')
    result={}
    with ExitStack() as stack:
        opening=lambda p: stack.enter_context(safe_open(str(p),framework='pt',device='cpu'))
        fp=opening(flux_dev.NATIVE_FILE)
        idx=packed.convert_flux_state_dict({k:k for k in fp.keys()})
        files={}
        for a in ('plus','minus'):
            st=receipt['states'][a]
            path=CAL/st['file']
            if digest(path)!=st['sha256']:
                raise ValueError('V export bytes differ')
            files[a]=opening(path)
        for b in (0,1):
            for stream,group in [('text','add_qkv_proj'),('image','to_qkv')]:
                name=f'transformer_blocks.{b}.attn.{group}'
                get=lambda key: fp.get_tensor(idx[name+'.'+key])
                q=get('qweight')
                n=q.shape[0]//3
                rows=IND+2*n
                if n!=3072 or 2*q.shape[1]!=3072:
                    raise ValueError('Expected three QKV outputs and 3072 input channels')
                codes,micro=packed.packed_rows(q,get('wscales'),rows)
                outer=(packed.packed_vector(get('wcscales'))[rows] if name+'.wcscales' in idx else get('wtscale')).float()
                R=(torch.tensor(packed.E2M1)[codes.long()].reshape(*micro.shape,16)*micro.float()[:,:,None]).flatten(1)
                ups={}
                for a in STATES:
                    p=get('proj_up') if a=='unit' else files[a].get_tensor(name+'.proj_up')
                    ups[a]=packed.PACK.unpack_lowrank_weight(p,down=False)[rows].float()
                result[b,stream]=dict(R=R*outer.reshape(-1,1),smooth=packed.packed_vector(get('smooth_factor')),
                    down=packed.PACK.unpack_lowrank_weight(get('proj_down'),down=True).float(),
                    bias=packed.packed_vector(get('bias'))[rows].float(),up=ups)
    return result


def predicted_values(x,p):
    value={a:[] for a in STATES}
    for chunk in x.split(128):
        xq=nvfp4((chunk/p['smooth']).float(),outer='unit',round_scale_first=False)
        main=xq@p['R'].T
        h=(chunk.float()@p['down'].T).bfloat16().float()
        for a in STATES:
            v=(main+h@p['up'][a].T+p['bias']).bfloat16().float()
            value[a].append(v)
    return {a:torch.cat(v) for a,v in value.items()}


def stats(raw,b,weights):
    def cat(kind):
        return torch.cat([raw[b,s,kind] for s in ('text','image')],dim=1)
    q,k=[apply_rotary_emb(cat(m),raw['rotary'],sequence_dim=1)[0].permute(1,0,2).float() for m in ('q','k')]
    w=torch.softmax((q[:,QUERY]@k.transpose(1,2))/128**.5,dim=-1)
    def attend(v):
        z=v.float().reshape(4608,len(HEADS),len(CHANNELS)).permute(1,0,2)
        return (w@z).transpose(0,1).reshape(len(QUERY),-1)
    streams=('text','image')
    teacher=torch.cat([raw[b,s,'teacher_v'] for s in streams])
    actual_out=torch.cat([raw[b,s,'teacher_out'] for s in streams])[QUERY].float()
    target=attend(teacher)
    def energy(x):
        return x.double().square().sum().item()
    ref_err=(energy(target-actual_out)/energy(actual_out))**.5
    if ref_err>.03:
        raise ValueError(f'Attention reconstruction differs from upstream attention output by {ref_err:.4g}')
    arms=[predicted_values(raw[b,s,'x'],weights[b,s]) for s in streams]
    denom=energy(target)
    errors={}
    for a in STATES:
        pred=torch.cat([v[a] for v in arms])
        d=attend(pred)-target
        errors[a]=dict(v_sse=energy(pred-teacher.float()),out_sse=energy(d),
                       query_source_sse=[energy(part) for part in d.chunk(2,dim=0)])
    return dict(v_reference_sse=energy(teacher),out_reference_sse=denom,errors=errors,
                cpu_teacher_attention_reconstruction=ref_err,text_attention_mass=w[:,:,:512].sum(-1).mean(0).tolist())


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    proof=flux_dev.provenance('native')
    d=inputs.read(inputs.PARENT/'design.json')
    if proof!=d['source']['official']:
        raise ValueError('Dev runtime/source changed')
    rows=inputs.read(Path(d['search']['path']))[:4]
    w=state_rows()
    plan=dict(heads=HEADS,dimensions=CHANNELS,query_positions=QUERY.tolist(),all_keys=4608,ordered_rows=[r['id'] for r in rows],
              calibration=digest(CAL/'completion.json'),noise=digest(inputs.NOISE),capture=digest(Path(inputs.__file__)),
              source=digest(Path(__file__)),stats='Per block and prompt, compare unit and +/- V-only factors with BF16 on '
              'the same CPU BF16 first-step prefix. Q,K and rotary come from the teacher. Actual teacher attention input '
              'to the output projection must agree with explicit attention to within 3% relative L2. CPU decoded W4A4 '
              'diagnostic on four evenly spaced heads and four coordinates per head; target is the BF16 weighted sum.')
    save(OUT/'protocol.json',plan,immutable=True)
    model=inputs.load_prefix()
    notes=[]
    for i,(row,n) in enumerate(zip(rows,inputs.read(inputs.NOISE)['rows'],strict=True)):
        path=OUT/f'prompt_{i}.json'
        if path.exists():
            record=inputs.read(path)
            if record['protocol']!=digest(OUT/'protocol.json') or record['id']!=row['id']:
                raise ValueError('Previous prompt or experiment changed')
        else:
            raw=observe(model,row,n,proof['encoder_provenance']['sha256'])
            record=dict(id=row['id'],protocol=digest(OUT/'protocol.json'),blocks=[stats(raw,b,w) for b in (0,1)])
            save(path,record,immutable=True)
            del raw
        notes.extend(record['blocks'])
    pooled={a:{k:sum(z['errors'][a][k+'_sse'] for z in notes)/sum(z[k+'_reference_sse'] for z in notes)
               for k in ('v','out')} for a in STATES}
    out=dict(protocol=digest(OUT/'protocol.json'),per_prompt=[digest(OUT/f'prompt_{i}.json') for i in range(len(rows))],
             pooled_relative_mse=pooled,attention_minimum=min(STATES,key=lambda a:pooled[a]['out']),
             value_minimum=min(STATES,key=lambda a:pooled[a]['v']),n_prompts=len(rows),n_layers=2)
    save(OUT/'results.json',out,immutable=True)
    print(pooled,flush=True)


if __name__=='__main__':
    main()
