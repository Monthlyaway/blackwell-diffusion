"""Measure static smoothing floors on the first two official dev text FF down projections."""
import argparse
from collections import Counter
from importlib import metadata
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
import torch

from blackwell_quant.quantizer import nvfp4
from blackwell_quant.research import flux_dev
import flux_dev_text_ff_error as previous
from search_fid_features import digest
from search_flux_gains import save

capture,packed=previous.capture,previous.packed
ROOT=capture.ROOT
OUT=capture.OUT.parent/'text_ff_smooth_floor_v1'
FLOORS={'unit':None,'p13':2.**-13,'p10':2.**-10,'p7':2.**-7}
LIMIT=1.e-4
require=packed.require
read=capture.read
sha=capture.tensor_hash


def kernel_evidence():
    import inspect
    from diffusers import FluxTransformer2DModel
    from diffusers.models.activations import GELU
    from nunchaku.models.attention import NunchakuFeedForward
    from nunchaku.models.transformers.transformer_flux_v2 import NunchakuFluxTransformerBlock
    from nunchaku.ops import fused
    import nunchaku
    folder=ROOT/'vendor/nunchaku/src/kernels/zgemm'
    root=Path(nunchaku.__file__).parent
    files={folder/'gemm_w4a4.cuh':'74ea0faebb3da3ad3e57cdf42f32a12cd45b38513d362ebde398eed9796512ce',
           folder/'gemm_w4a4_launch_impl.cuh':'4d2c4413cba20eac3ae7157aa29dbfcd9491f809df6b9bc718a0cecc6fb94334',
           root/'ops/fused.py':'c89adeb15080d933c7dcb0849c651eb26e397d62c2b919096448e2b0301b688d',
           root/'models/attention.py':'d2e0a25cfd312c8f40bcaf4276913848e1e1d361f4cd707930c8d94cbf2c5c70',
           root/'csrc/ops.h':'6adc1e708c246079350b928f309791ecf1e593fa04bd1df99ef37542d4cb8a77'}
    require(all(digest(p)==h for p,h in files.items()) and metadata.version('nunchaku')=='1.0.2+torch2.7'
            and 'self.ff_context = NunchakuFeedForward(block.ff_context' in inspect.getsource(NunchakuFluxTransformerBlock.__init__)
            and 'self.ff_context(norm_encoder_hidden_states)' in inspect.getsource(NunchakuFluxTransformerBlock.forward),'Unexpected dev kernel path')
    # Exercise the installed Python forward dispatch with the real dev module dimensions on meta tensors.
    # The patched kernel captures the actual argument objects without launching CUDA.
    with torch.device('meta'):
        config=FluxTransformer2DModel.load_config(flux_dev.BASE/'transformer')
        model=FluxTransformer2DModel.from_config(config,num_layers=2,num_single_layers=0)
        for block in model.transformer_blocks:
            ff=NunchakuFeedForward(block.ff_context,precision='nvfp4',rank=32)
            require(isinstance(ff.net[0],GELU) and ff.net[0].approximate=='tanh','Unexpected dev text FF activation')
            a,b=ff.net[0].proj,ff.net[2]
            with patch.object(a,'quantize',return_value=(None,None,None)),patch.object(fused,'svdq_gemm_w4a4_cuda') as launch,\
                 patch.object(b,'forward_quant',side_effect=lambda *args,output:output) as second:
                ff(torch.empty((1,512,a.in_features),dtype=torch.bfloat16))
                kw=launch.call_args.kwargs
                require(launch.call_count==second.call_count==1 and kw['smooth_factor'] is b.smooth_factor
                        and kw['smooth_factor'] is not b.smooth_factor_orig and kw['lora_down'] is b.proj_down
                        and kw['fp4'] and second.call_args.args[0] is kw['qout'] and second.call_args.args[1] is kw['oscales'],
                        'Official fused feedforward did not forward the active packed smooth vector')
    return dict(tag='v1.0.2',tag_commit='c01772562ab103d4958349250df626696d763d89',
                checked_files={str(p.relative_to(ROOT)):v for p,v in files.items()},
                binary_sha256=digest(next(root.glob('_C.*.so'))),installed_flux_driver_sha256=digest(Path(inspect.getfile(NunchakuFluxTransformerBlock))),
                checked_dispatch='Actual installed NunchakuFeedForward on both dev GELU/tanh meta modules; traced argument identity into stubbed native launch, including qout and oscales into second projection.',
                precision='GELU followed by LoRA-down on the unsmoothed intermediate, then zero shift for FP4 and h2div by packed smooth. Kernel encodes E2M1 with min(maxabs/6,448) before rounding the stored E4M3 microscale.',
                active='smooth_factor',archive_only='smooth_factor_orig',smooth_inverse='divide')


def plan():
    cap=read(capture.OUT/'capture.json')
    require(len(cap['rows'])==4 and cap['layers']==capture.LAYERS and cap['tokens_per_layer']==2048,'Changed teacher inputs')
    files=[capture.OUT/'capture.json',capture.OUT/'capture_protocol.json',capture.OUT/'errors.json',packed.OUT/'measurements.json',
           packed.OUT/'sampled_rows.npz',Path(previous.__file__),Path(capture.__file__),Path(packed.__file__),
           ROOT/'src/blackwell_quant/quantizer.py']
    spec=dict(layers=capture.LAYERS,prompts=[r['id'] for r in cap['rows']],fit_positions=[0,1],diagnostic_positions=[2,3],
              floors=FLOORS,threshold=LIMIT,inputs={str(p.relative_to(ROOT)):digest(p) for p in files},kernel=kernel_evidence(),
              rule='For each layer, preserve the official vector at all columns with s >= 1e-4. At the other columns only, replace active packed s by max(s,floor). Leave smooth_orig, all qweights, weight scales, bias and both LoRA factors fixed. Compare unit plus three preselected floors.',
              selection='Per layer, choose the minimum pooled full sampled-output SSE on first two prompts; exact ties keep input order (unit first). Evaluate the frozen choice on the last two prompts. Report all four candidates and 64 sampled output rows on every prompt, using all 512 tokens and all 12288 input channels.',
              measures='Compare output versus the BF16 teacher pre-bias matmul in FP64 and compare candidate to unit. Partition changed decoded activations into target and remaining channels, group by number of targets among each 16 and by whether a target uniquely drives the baseline group maximum. Track E4M3 spills, saturating clips, zero scales, E2M1 code changes and neighbor effects.')
    path=OUT/'protocol.json'
    require(path.is_file() or not (OUT/'results.json').exists(),'Register before measuring new floor variants')
    save(path,spec,immutable=True)
    return spec


def variants(name,logical):
    with safe_open(str(flux_dev.NATIVE_FILE),framework='pt',device='cpu') as fp:
        idx=packed.convert_flux_state_dict({k:k for k in fp.keys()})
        params={key:fp.get_tensor(idx[name+'.'+key]) for key in ('smooth_factor','smooth_factor_orig','proj_down','proj_up','qweight','wscales','wtscale','bias')}
        orig=params['smooth_factor_orig']
        raw=params['smooth_factor']
        require(torch.equal(raw,orig) and torch.equal(packed.packed_vector(raw),logical)
                and bool((logical>0).all()),'Unexpected active/original smoothing relation')
        target=logical.float()<LIMIT
        packed_mask=packed.PACK.pack_scale(target.bfloat16()[:,None],-1).reshape_as(raw).bool()
        outputs={}
        changes={}
        for tag,floor in FLOORS.items():
            candidate=logical.clone()
            if floor is not None:
                candidate[target]=candidate[target].clamp_min(floor)
            stored=packed.PACK.pack_scale(candidate[:,None],-1).reshape_as(raw)
            want=packed_mask if floor is not None else torch.zeros_like(packed_mask)
            require(torch.equal(packed.packed_vector(stored),candidate) and torch.equal(stored!=raw,want) and
                    torch.equal(candidate[~target],logical[~target]) and torch.equal(packed.packed_vector(orig),logical),
                    'Incorrect physical floor packing or modified archived original')
            outputs[tag]=candidate
            changes[tag]=dict(active_packed_sha256=sha(stored),changed=int(want.sum()),archived_original_sha256=sha(orig))
        # Hash the original official tensors that are held fixed in the controlled comparison.
        fixed={k:sha(v.reshape(-1)) for k,v in params.items() if k!='smooth_factor'}
    return outputs,target,dict(fixed=fixed,variants=changes,min=float(logical.min()),max=float(logical.max()),
                              logical_channel_indices=target.nonzero().view(-1).tolist(),packed_channel_indices=packed_mask.nonzero().view(-1).tolist())


def quantize(x,smooth):
    divided=(x/smooth).float().reshape(len(x),-1,16)
    q=nvfp4(divided.flatten(1),outer='unit',round_scale_first=False,return_metadata=True)
    return divided,q.codes,q.block_scale.float().squeeze(-1),q.values.reshape_as(divided)


def count_metrics(mask,target,unit,q):
    d0,c0,s0,v0=unit
    d,c,s,v=q
    mate=(~target)[None,:,:]&mask[:,:,None]
    dead=target[None,:,:]&mask[:,:,None]
    shifted=(s!=s0)&mask
    old_clip=d0.abs()>2688
    clip=d.abs()>2688
    return dict(group_tokens=int(mask.sum()),microscale_changes=int(shifted.sum()),microscale_decreases=int(((s<s0)&mask).sum()),
                microscale_increases=int(((s>s0)&mask).sum()),clip_groups=int((clip.any(-1)&mask).sum()),
                unit_clip_groups=int((old_clip.any(-1)&mask).sum()),clipped_values=int((clip&mask[:,:,None]).sum()),
                values_at_max_code=int(((c.abs()==6)&mask[:,:,None]).sum()),nonzero_groups_underflowed=int(((s==0)&(d.abs().amax(-1)>0)&mask).sum()),
                neighbor_elements=int(mate.sum()),neighbor_codes_changed=int(((c!=c0)&mate).sum()),
                neighbor_decoded_changed=int(((v!=v0)&mate).sum()),target_codes_changed=int(((c!=c0)&dead).sum()),
                target_decoded_changed=int(((v!=v0)&dead).sum()))


def prompt(x,teacher,resid,up,down,scales,target):
    counts=target.reshape(-1,16).sum(-1)
    affected=counts>0
    tmask=target.reshape(-1,16)[affected]
    mult=counts[affected]
    active_idx=affected[:,None].expand(-1,16).reshape(-1)
    # Unaffected channel-groups are independent under block16 sharing and are bit-identical.
    w=resid[:,active_idx].T.contiguous()
    integer=[int(z) for z in torch.unique(mult)]
    rc={a:dict(rows=[],teacher=[],delta=[],own=[],neighbors=[],stats={}) for a in FLOORS}
    for block in x.split(64):
        xf=block.double()
        reference=xf@teacher.T
        lowrank=(xf@down.T).bfloat16().double()@up.double().T
        base=quantize(block,scales['unit'])
        unit_out=base[3].reshape(len(block),-1).double()@resid.T+lowrank
        yerr=unit_out-reference
        u=tuple(m[:,affected] for m in base)
        amag=u[0].abs()
        deadmax=amag.masked_fill(~tmask[None],0).amax(-1)
        goodmax=amag.masked_fill(tmask[None],0).amax(-1)
        driver=deadmax>goodmax
        masks={**{'columns_'+str(z):(mult==z)[None,:].expand(len(block),-1) for z in integer},'target_dominates':driver,'other_or_tie':~driver}
        for tag,sm in scales.items():
            if tag=='unit':
                q=u
            else:
                q=quantize(block[:,active_idx],sm[active_idx])
            v=q[3]-u[3]
            own=v.masked_fill(~tmask[None],0).flatten(1).double()@w
            mate=v.masked_fill(tmask[None],0).flatten(1).double()@w
            delta=own+mate
            err=yerr+delta
            z=rc[tag]
            z['rows'].append(err.square().sum(0))
            z['teacher'].append(reference.square().sum(0))
            z['delta'].append(delta.square().sum(0))
            z['own'].append(own.square().sum())
            z['neighbors'].append(mate.square().sum())
            for group,mask in masks.items():
                z['stats'].setdefault(group,Counter()).update(count_metrics(mask,tmask,u,q))
    result={}
    for tag,z in rc.items():
        pool=lambda field:torch.stack(z[field]).sum(0)
        ss=pool('rows'); den=pool('teacher'); ds=pool('delta')
        result[tag]=dict(output_sse=float(ss.sum()),teacher_sse=float(den.sum()),output_relative_l2=float(torch.sqrt(ss.sum()/den.sum())),
                         per_output_row_sse=ss.tolist(),per_output_row_teacher_sse=den.tolist(),
                         per_output_row_relative_l2=(ss/den).sqrt().tolist(),per_output_row_delta_from_unit_sse=ds.tolist(),
                         output_delta_sse=float(ds.sum()),target_output_delta_sse=float(pool('own')),neighbor_output_delta_sse=float(pool('neighbors')),
                         stats={k:dict(v) for k,v in z['stats'].items()})
    base_sse=result['unit']['output_sse']
    for val in result.values():
        val['output_sse_difference_vs_unit']=val['output_sse']-base_sse
        val['per_output_row_sse_difference_vs_unit']=(np.array(val['per_output_row_sse'])-result['unit']['per_output_row_sse']).tolist()
    return result


def compute(spec):
    upstream=read(capture.OUT/'capture.json')
    err=read(capture.OUT/'errors.json')
    require(err['prompts']==spec['prompts'] and all(digest(ROOT/k)==v for k,v in err['sources'].items()),'Changed error-audit source')
    raw=[]
    for i,entry in enumerate(upstream['rows']):
        p=capture.OUT/f'input_{i}.pt'
        require(read(p.with_suffix('.json'))==entry and digest(p)==entry['sha256'],'Changed teacher capture')
        data=torch.load(p,map_location='cpu',weights_only=True)
        require(set(data)==set(capture.LAYERS) and all(v.dtype==torch.bfloat16 and v.shape==(512,12288)
                and sha(v)==entry['activation'][k] for k,v in data.items()),'Wrong BF16 teacher inputs')
        raw.append(data)
    prior=read(packed.OUT/'measurements.json')
    require(prior['model_sha256'][str(flux_dev.NATIVE_FILE.relative_to(ROOT))]==digest(flux_dev.NATIVE_FILE)==flux_dev.NATIVE_SHA256,
            'Different official checkpoint')
    path=packed.OUT/'sampled_rows.npz'
    require(digest(path)==prior['sampled_rows_sha256'],'Changed 64-output sample')
    results={}
    with np.load(path,allow_pickle=False) as f:
        for name in capture.LAYERS:
            gidx=next(i for i,g in enumerate(prior['groups']) if g['name']==name)
            ix=torch.from_numpy(f['row'][f['group']==gidx])
            require(len(ix)==64 and ix.tolist()==err['results'][name]['sampled_rows'],'Changed output row identities')
            teacher,resid,logical,up,down=previous.decode(name,ix)
            scales,target,checks=variants(name,logical)
            counts=Counter(target.reshape(-1,16).sum(-1).tolist())
            per=[]
            for i,params in enumerate(raw):
                stats=prompt(params[name],teacher,resid,up,down,scales,target)
                old=err['results'][name]['per_prompt'][i]
                require(np.isclose(old['teacher_sse'],stats['unit']['teacher_sse'],rtol=1e-10,atol=1e-8)
                        and np.isclose(old['qdq_sse'],stats['unit']['output_sse'],rtol=1e-10,atol=1e-8),
                        'Baseline does not reproduce the independent full 64-output Q/DQ calculation')
                per.append(dict(id=spec['prompts'][i],arms=stats))
                print(name,i,{k:round(z['output_relative_l2'],8) for k,z in stats.items()},flush=True)
            summary={}
            for split,indices in [('fit',spec['fit_positions']),('held',spec['diagnostic_positions']),('all',list(range(4)))]:
                arms={}
                for tag in FLOORS:
                    rows=[per[i]['arms'][tag] for i in indices]
                    den=sum(v['teacher_sse'] for v in rows)
                    total=sum(v['output_sse'] for v in rows)
                    base=sum(per[i]['arms']['unit']['output_sse'] for i in indices)
                    unit_per_row=np.sum([per[i]['arms']['unit']['per_output_row_sse'] for i in indices],axis=0)
                    per_row=np.sum([v['per_output_row_sse'] for v in rows],axis=0)
                    strata={g:{k:sum(v['stats'][g][k] for v in rows) for k in rows[0]['stats'][g]} for g in rows[0]['stats']}
                    arms[tag]=dict(output_sse=total,teacher_sse=den,relative_l2=float(np.sqrt(total/den)),sse_fraction_vs_unit=total/base-1,
                                   num_output_rows_improved=int((per_row<unit_per_row).sum()),num_output_rows_worsened=int((per_row>unit_per_row).sum()),
                                   output_delta_sse=sum(v['output_delta_sse'] for v in rows),target_output_delta_sse=sum(v['target_output_delta_sse'] for v in rows),
                                   neighbor_output_delta_sse=sum(v['neighbor_output_delta_sse'] for v in rows),strata=strata)
                summary[split]=arms
            winner=min(FLOORS,key=lambda k:summary['fit'][k]['output_sse'])
            held=summary['held'][winner]
            results[name]=dict(physical=checks,group_counts={str(k):v for k,v in sorted(counts.items())},per_prompt=per,
                               sampled_output_rows=ix.tolist(),summary=summary,selected_on_fit=winner,held_sse_fraction_vs_unit=held['sse_fraction_vs_unit'])
    return dict(source_sha256=digest(Path(__file__)),protocol_sha256=digest(OUT/'protocol.json'),rank=32,
                native_checkpoint_sha256=flux_dev.NATIVE_SHA256,scope='Fixed BF16 teacher GELU outputs, four actual search prompts, first dev step. Independent local Q/DQ calculations for two layers and the original 64 sampled output coordinates using all input dimensions. Matched biases cancel from SSE. The reference norm uses the same pre-bias teacher contraction as the original audit. No full-model or native GPU outcome measured.',
                results=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','run','verify'))
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    spec=plan()
    if args.stage!='prepare':
        target=OUT/'results.json'
        if args.stage=='verify':
            require(target.exists(),'Missing completed computation')
        result=compute(spec)
        if target.exists():
            from pixart_reround_fid import verify_values
            verify_values(read(target),result)
        else:
            save(target,result,immutable=True)
