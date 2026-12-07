"""Fit, export and verify the two signed dev V-row directions for ordinary native FID screening."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import inspect
import json
from pathlib import Path
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
import torch

import flux_dev_packed_weight_audit as audit
from atomic_metadata import atomic_write_text
from compare_flux_supervisors import read
from search_fid_features import digest

OUT = audit.ROOT/'results/flux_dev/v_row_gain_fid_v1/calibration'
LIMIT = 1/32
STATES = {'minus': -1, 'plus': 1}
COLUMNS = ['error_dot_branch','branch_sse','c','unit_sse','minus_sse','plus_sse','teacher_sse']
PACK = audit.PACK
require = audit.require


def raw_hash(tensor):
    return hashlib.sha256(memoryview(tensor.detach().cpu().contiguous().view(torch.uint8).numpy())).hexdigest()


def correction(dot, energy):
    require(dot.dtype == energy.dtype == torch.float64 and dot.shape == energy.shape and
            torch.isfinite(dot).all() and torch.isfinite(energy).all() and (energy>=0).all(), 'Invalid row coefficients')
    out = torch.zeros_like(energy)
    nz = energy > 0
    out[nz] = (-dot[nz]/energy[nz]).clamp(-LIMIT,LIMIT)
    return out


def scaled_rows(up, c, alpha):
    require(up.dtype == torch.bfloat16 and c.dtype == torch.float64 and c.shape == (len(up),)
            and alpha in (-1,0,1), 'Wrong row gains')
    return ((1.+alpha*c).float()[:,None]*up.float()).bfloat16()


def packed_state(unit_up, c, alpha):
    n = unit_up.shape[0]
    require(n == 3*len(c) and unit_up.shape[1] == 32, 'V does not occupy the third 3072-output partition')
    physical = unit_up.clone()
    physical[2*len(c):] = scaled_rows(unit_up[2*len(c):],c,alpha)
    packed = PACK.pack_lowrank_weight(physical,down=False).contiguous()
    require(torch.equal(PACK.unpack_lowrank_weight(packed,down=False),physical), 'Exported up-factor roundtrip failed')
    return packed


def bind(verify_teacher):
    source = audit.SOURCE/'design.json'
    prior = audit.OUT/'measurements.json'
    report, design = read(prior), read(source)
    require(report['model']=='FLUX.1-dev' and design['model']=='dev' and design['train_base']=='official'
            and report['source_sha256'][str(source.relative_to(audit.ROOT))] == digest(source), 'Wrong dev model design')
    checkpoint = Path(design['source']['checkpoint_path'])
    index = audit.MODELS/'flux_dev/transformer/diffusion_pytorch_model.safetensors.index.json'
    mapping = read(index)['weight_map']
    hashes = report['model_sha256']
    require(hashes[str(checkpoint.relative_to(audit.ROOT))]==design['source']['official']['native_checkpoint_sha256']
            and set(hashes)=={str(p.relative_to(audit.ROOT)) for p in [checkpoint,index,*[index.parent/s for s in set(mapping.values())]]},
            'Wrong dev transformer sources')
    for rel,h in hashes.items():
        if verify_teacher or audit.ROOT/rel in (checkpoint,index):
            require(digest(audit.ROOT/rel)==h,'Changed checkpoint or teacher at '+rel)
    files = [Path(__file__),Path(audit.__file__),Path(inspect.getfile(audit.convert_flux_state_dict)),
             Path(inspect.getfile(type(PACK))),Path(inspect.getfile(audit.flux_group_specs)),
             Path(inspect.getfile(audit.unpack_weight))]
    with safe_open(str(checkpoint),framework='pt',device='cpu') as ck:
        converted = audit.convert_flux_state_dict({k:k for k in ck.keys()})
        specs = audit.flux_group_specs()
        require({n for n,s,p in specs} == {k.removesuffix('.proj_up') for k in converted if k.endswith('.proj_up')}
                and len(specs)==304, 'Wrong 304-group FLUX mapping')
        targets = {n+'.proj_up':s for n,s,p in specs if len(s)==3 and p is None}
        require(len(targets)==76 and {k for k in converted if k.endswith(('.attn.to_qkv.proj_up','.attn.add_qkv_proj.proj_up'))}
                ==set(targets), 'Wrong fused QKV coverage')
        for key,parts in targets.items():
            base=key.rsplit('.attn.',1)[0]+'.attn.'
            expected=[base+('add_'+s+'_proj' if '.add_qkv_proj.' in key else 'to_'+s) for s in 'qkv']
            require(parts==expected and all(p+'.weight' in mapping for p in parts),'Wrong Q/K/V order')
    protocol=dict(model='FLUX.1-dev',native_checkpoint=str(checkpoint.relative_to(audit.ROOT)),
        checkpoint_sha256=hashes[str(checkpoint.relative_to(audit.ROOT))],dev_model_sha256=hashes,
        input_source_design_sha256=digest(source),weight_audit_sha256=digest(prior),
        sources={str(f.relative_to(audit.ROOT)):digest(f) for f in files},
        family_map={key:dict(checkpoint_up=converted[key],teacher_v=parts[2]+'.weight') for key,parts in sorted(targets.items())},
        all_native_groups=len(specs),targeted_qkv_groups=len(targets),rank=32,clip=LIMIT,states=STATES,row_columns=COLUMNS,
        scope='All logical V rows in every fused QKV, fixed Q,K rows and all other parameters. Gains apply at every ordinary denoiser call.',
        weight_model='FP64 E2M1 times E4M3 microscale times outer scale divided by smooth, plus physical BF16-up times physical BF16-down.',
        correction='c=clip(-dot(W_unit-W_bf16,L)/dot(L,L),-1/32,1/32); exact zero-energy row gives zero; L=U D.',
        rounding='FP64 (1+alpha*c) to FP32, multiply FP32(up), one BF16 cast; unchanged official packed down.',
        tensor_hash='SHA256 of raw contiguous BF16 packed tensor bytes; file scopes use SHA256 of the full safetensors file.')
    return protocol,checkpoint,converted,index,mapping


def measure_group(ck, teacher, key, converted):
    group=key.removesuffix('.proj_up')
    def param(name):
        return ck.get_tensor(converted[group+'.'+name])
    q,sm=param('qweight'),param('wscales')
    smooth=audit.packed_vector(param('smooth_factor')).double()
    require(torch.equal(smooth,audit.packed_vector(param('smooth_factor_orig')).double()) and (smooth>0).all(),
            'Unresolved folded smoothing')
    n,k=q.shape[0],q.shape[1]*2
    require((n,k)==(9216,3072) and teacher.shape==(3072,3072) and teacher.dtype==torch.bfloat16
            and group+'.wtscale' not in converted, 'Non-registered fused dev QKV geometry or scale')
    channel=audit.packed_vector(param('wcscales')).double()
    require(channel.shape==(n,) and torch.isfinite(channel).all() and (channel>0).all(),'Wrong output scale')
    down_p=param('proj_down')
    down=PACK.unpack_lowrank_weight(down_p,down=True).contiguous()
    up_p=ck.get_tensor(converted[key])
    up=PACK.unpack_lowrank_weight(up_p,down=False).contiguous()
    require(down.shape==(32,k) and up.shape==(n,32) and torch.equal(PACK.pack_lowrank_weight(down,down=True),down_p)
            and torch.equal(PACK.pack_lowrank_weight(up,down=False),up_p), 'Changed native rank or packed layout')
    d=down.double(); lut=torch.tensor(audit.E2M1,dtype=torch.float64)
    rows=[]
    for start in range(0,k,128):
        v=torch.arange(start,start+128)+2*k
        codes,scales=audit.packed_rows(q,sm,v)
        residual=(lut[codes.long()].reshape(len(v),k//16,16)*scales.double()[:,:,None]).view(len(v),k)
        residual=residual*channel[v,None]/smooth
        base=up[v]
        branch=base.double()@d
        target=teacher[start:start+128].double()
        err=residual+branch-target
        dot=(err*branch).sum(1); energy=branch.square().sum(1)
        c=correction(dot,energy)
        losses=[err.square().sum(1)]
        for alpha in STATES.values():
            delta=(scaled_rows(base,c,alpha).double()-base.double())@d
            losses.append((err+delta).square().sum(1))
        rows.append(torch.stack([dot,energy,c,*losses,target.square().sum(1)],dim=1))
    stats=torch.cat(rows)
    require(torch.equal(packed_state(up,stats[:,2],0),up_p), 'Unit gain does not reproduce original bytes')
    return up,up_p,stats


def summary(stats):
    dot,energy,c,unit,minus,plus,teacher=stats.T
    require(stats.dtype==torch.float64 and torch.isfinite(stats).all() and torch.equal(c,correction(dot,energy))
            and (stats[:,3:]>=0).all(), 'Wrong FP64 calibration statistics')
    return dict(rows=len(c),zero_energy=int(energy.eq(0).sum()),clipped_low=int(c.eq(-LIMIT).sum()),
                clipped_high=int(c.eq(LIMIT).sum()),negative=int(c.lt(0).sum()),positive=int(c.gt(0).sum()),
                correction_quantiles=torch.quantile(c,torch.tensor([0.,.1,.25,.5,.75,.9,1.],dtype=c.dtype)).tolist(),
                teacher_sse=float(teacher.sum()),weight_sse={s:float(v.sum()) for s,v in [('unit',unit),('minus',minus),('plus',plus)]})


def atomic_tensor_file(path, tensors):
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.safetensors',delete=False) as tmp:
        dest=Path(tmp.name)
    try:
        save_file(tensors,str(dest))
        dest.replace(path)
    finally:
        dest.unlink(missing_ok=True)


def write_json(path,obj):
    atomic_write_text(path,json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')


def check_outputs(folder,protocol,checkpoint,converted,receipt):
    require(read(folder/'protocol.json')==protocol and receipt['protocol_sha256']==digest(folder/'protocol.json')
            and receipt['source_sha256']==digest(Path(__file__)) and receipt['checkpoint_sha256']==protocol['checkpoint_sha256']
            and receipt['status']=='measured' and receipt['row_statistics_sha256']==digest(folder/'row_statistics.safetensors')
            and receipt['diagnostics_sha256']==digest(folder/'diagnostics.json') and set(receipt['states'])==set(STATES),
            'Changed dev V calibration completion')
    keys=set(protocol['family_map'])
    diag=read(folder/'diagnostics.json')
    require(set(receipt['unit_tensor_sha256'])==keys==set(diag['groups']),'Missing calibrated group')
    with ExitStack() as stack:
        def open_cpu(path):
            return stack.enter_context(safe_open(str(path),framework='pt',device='cpu'))
        ck=open_cpu(checkpoint)
        stats=open_cpu(folder/'row_statistics.safetensors')
        require(set(stats.keys())==keys,'Wrong row-statistics keys')
        banks={}
        for state,alpha in STATES.items():
            h=receipt['states'][state]; path=folder/f'alpha_{state}.safetensors'
            require(h['file']==path.name and h['alpha']==alpha and h['sha256']==digest(path)
                    and set(h['tensor_sha256'])==keys, 'Wrong physical '+state+' export')
            banks[state]=open_cpu(path)
            require(set(banks[state].keys())==keys,'Incorrect export scope')
        records=[]
        for key in sorted(keys):
            unit=ck.get_tensor(converted[key])
            u=PACK.unpack_lowrank_weight(unit,down=False)
            st=stats.get_tensor(key)
            require(st.shape==(3072,len(COLUMNS)) and receipt['unit_tensor_sha256'][key]==raw_hash(unit)
                    and torch.equal(packed_state(u,st[:,2],0),unit), 'Changed official source up')
            checked=summary(st)
            changed={}
            for state,alpha in STATES.items():
                tensor=banks[state].get_tensor(key)
                expected=packed_state(u,st[:,2],alpha)
                require(tensor.dtype==unit.dtype==torch.bfloat16 and tensor.shape==unit.shape and torch.equal(tensor,expected)
                        and raw_hash(tensor)==receipt['states'][state]['tensor_sha256'][key], 'Different '+state+' signed row gain')
                changed[state]=int((tensor!=unit).sum())
            require(diag['groups'][key]==dict(checked,changed_bf16_elements=changed), 'Changed per-group diagnostics')
            records.append(st)
        require(diag['totals']==summary(torch.cat(records)),'Changed aggregate diagnostics')
    return receipt


def verify_exports(folder=OUT):
    folder=Path(folder)
    protocol,checkpoint,converted,_,_=bind(verify_teacher=False)
    return check_outputs(folder,protocol,checkpoint,converted,read(folder/'completion.json'))


def build(folder=OUT):
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/'.calibration.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (folder/'completion.json').exists():
            return verify_exports(folder)
        protocol,checkpoint,converted,index,mapping=bind(verify_teacher=True)
        pf=folder/'protocol.json'
        if pf.exists():
            require(read(pf)==protocol, 'Existing calibration protocol changed')
        else:
            write_json(pf,protocol)
        stats,unit_hash,group_diagnostics={}, {}, {}
        export={s:{} for s in STATES}
        with ExitStack() as stack:
            def opened(p):
                return stack.enter_context(safe_open(str(p),framework='pt',device='cpu'))
            ck=opened(checkpoint)
            shards={n:opened(index.parent/n) for n in set(mapping.values())}
            for i,(key,record) in enumerate(sorted(protocol['family_map'].items()),1):
                v=record['teacher_v']
                up,unit,st=measure_group(ck,shards[mapping[v]].get_tensor(v),key,converted)
                stats[key]=st; unit_hash[key]=raw_hash(unit)
                for name,alpha in STATES.items():
                    export[name][key]=packed_state(up,st[:,2],alpha)
                group_diagnostics[key]=dict(summary(st),changed_bf16_elements={s:int((export[s][key]!=unit).sum()) for s in STATES})
                if i%10==0:
                    print('Measured dev V groups',i,flush=True)
        atomic_tensor_file(folder/'row_statistics.safetensors',stats)
        diag=dict(groups=group_diagnostics,totals=summary(torch.cat([stats[key] for key in sorted(stats)])))
        write_json(folder/'diagnostics.json',diag)
        states={}
        for state,alpha in STATES.items():
            path=folder/f'alpha_{state}.safetensors'
            atomic_tensor_file(path,export[state])
            states[state]=dict(alpha=alpha,file=path.name,sha256=digest(path),
                               tensor_sha256={k:raw_hash(t) for k,t in export[state].items()})
        receipt=dict(status='measured',checkpoint_sha256=protocol['checkpoint_sha256'],source_sha256=digest(Path(__file__)),
                     protocol_sha256=digest(pf),diagnostics_sha256=digest(folder/'diagnostics.json'),
                     row_statistics_sha256=digest(folder/'row_statistics.safetensors'),unit_tensor_sha256=unit_hash,states=states)
        check_outputs(folder,protocol,checkpoint,converted,receipt)
        write_json(folder/'completion.json',receipt)
        return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['build','verify'])
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    receipt=(build if args.stage=='build' else verify_exports)()
    print('Official dev V calibration',receipt['status'],receipt['protocol_sha256'],flush=True)
