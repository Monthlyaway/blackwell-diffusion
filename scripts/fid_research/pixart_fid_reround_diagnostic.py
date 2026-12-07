"""CPU replay of fixed-code and joint scale/code moves at PixArt's rank32 terminal FF output."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from deepcompressor.backend.nunchaku.convert import convert_to_nunchaku_w4x4y16_linear_state_dict as convert
from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
from blackwell_quant.artifacts import expand_state
from blackwell_quant.native import unpack_native_activation
from blackwell_quant.quantizer import nvfp4, round_e2m1
from blackwell_quant.research.deterministic_down import analytic_offsets, unpack_hidden
from pixart_scale_fit import BUDGETS, OUT as FIT
from pixart_terminal_scale import E2M1, pack_scales, step_scales, unpack_scales, unpack_weight
from pixart_terminal_gradient import LAYER, ROOT, STATE, checked_checkpoint, digest, record
from pixart_last_step_fit import read, sha_tensor

OUT=FIT.parent/'fid_reround_diagnostic_v1'
STATEFILE=STATE/(LAYER+'.pt')
ARCHIVE=STATE.parent/'heldout_activations'/(LAYER+'.pt')
AUDIT=FIT.parent/'native_trajectory_vjp_v1/projection_cpu_audit.json'
TEACHER=FIT.parent/'terminal_teacher_error/fid_updates.json'
GEMM=STATE.parent/'teacher_error_native_inputs/terminal_rows_eight_prompts.pt'


def require(ok,message):
    if not ok:
        raise ValueError(message)


def load(path):
    return torch.load(path,map_location='cpu',mmap=True,weights_only=True)


def bits(q):
    lut=torch.tensor(E2M1[:8],dtype=q.dtype)
    idx=torch.searchsorted(lut,q.abs().contiguous()).byte()
    require((idx<8).all() and torch.equal(lut[idx.long()],q.abs()),'Illegal E2M1 code')
    return idx | (torch.signbit(q).byte()<<3)


def layout(q):
    return q.reshape(1152,288,16)


def encoded(target,scales,outer):
    factor=scales.double()[...,None]*outer
    require((factor>0).all(), 'Unexpected zero scale in PixArt terminal archive')
    x=target.reshape_as(factor.expand(-1,-1,16))/factor
    return torch.copysign(round_e2m1(x),x).float()


def packed_state(state,residual,s):
    return convert(residual.reshape(1152,4608).bfloat16(),scale=state['global_scale'].view(1),
                   subscale=s.float().reshape(1152,1,288,1),lora=(state['down'].bfloat16(),state['up'].bfloat16()),
                   bias=state['bias'],smooth=state['smooth'].bfloat16(),float_point=True)


def get_model():
    raw=load(STATEFILE)
    saved=load(ARCHIVE)
    old=read(TEACHER)
    audit=read(AUDIT)['layers'][LAYER]
    require(old['state_sha256']==audit['state_sha256']==digest(STATEFILE) and old['archive_sha256']==digest(ARCHIVE)
            and raw['layer']==LAYER and raw['method']=='svd_iter_r32' and raw['permutation'] is None and raw['config']['weight_round_scale_first']
            and raw['config']['weight_outer']=='tensor' and raw['config']['activation_outer']=='unit'
            and not raw['config']['ridge_compensation'] and raw['config']['scale_search']=='max', 'Different PixArt calibration or activation archive')
    require(saved['weight'].dtype==torch.bfloat16 and tuple(saved['weight'].shape)==(1152,4608), 'Wrong teacher matrix')
    s=raw['scales']
    outer=raw['global_scale'].item()
    w=saved['weight']
    state=expand_state(raw)|{'bias':saved['bias']}
    orig=packed_state(state,state['residual'],s)
    packed={'qweight':'qweight','wscales':'wscales','bias':'bias','lora_down':'proj_down','lora_up':'proj_up',
            'smooth':'smooth_factor','smooth_orig':'smooth_factor_orig'}
    require(all(sha_tensor(orig[k])==audit['physical_hashes'][v] for k,v in packed.items())
            and outer==audit['global_scale'] and torch.equal(pack_scales(s).view(torch.uint8),orig['wscales'].view(torch.uint8)),
            'Packed CPU conversion disagrees with archived native projection')
    nib=raw['residual_nibbles']
    logical=layout(torch.stack((nib&15,nib>>4),-1))
    native=layout(unpack_weight(orig['qweight']))
    nb=bits(native)
    require(torch.equal((logical&7),(nb&7)) and torch.equal(torch.where(logical==8,0,logical),nb),
            'Native and stored code mismatch beyond signed zero')
    # Calibrator uses FP32 smooth and factors; the unit-outer deployed down factor is rounded in raw-input coordinates.
    cal_target=w.float()*state['smooth'] - state['up']@state['down']
    cal=nvfp4(cal_target,outer='tensor',round_scale_first=True,return_metadata=True)
    cb=bits(layout(cal.codes))
    packer=NunchakuWeightPacker(4)
    u=packer.unpack_lowrank_weight(orig['lora_up'],down=False)
    d=packer.unpack_lowrank_weight(orig['lora_down'],down=True)
    sphys=state['smooth'].bfloat16()
    require(torch.equal(u,state['up'].bfloat16()) and torch.equal(d,(state['down'].bfloat16().double()/sphys.double()).bfloat16()),
            'Packed branch differs from logical unit-outer conversion')
    target=(w.double()-u.double()@d.double())*sphys.double()
    decoded=encoded(target,s,outer)
    db=bits(decoded)
    mismatched=db!=logical
    proof=dict(state_sha256=digest(STATEFILE),heldout_bf16_sha256=digest(ARCHIVE),archived_native_hashes_sha256=digest(AUDIT),
               calibrated_groups=s.numel(),weights=native.numel(),global_alpha=outer,converter_reported_bf16_alpha=float(orig['wtscale']),
               source_weight_sha256=sha_tensor(w),factor_smooth_rounded_count=int((sphys.float()!=state['smooth']).sum()),
               compact_negative_zero=int((logical==8).sum()),native_negative_zero=int((nb==8).sum()),
               native_vs_compact_magnitude_mismatches=int(((nb&7)!=(logical&7)).sum()),
               native_vs_compact_nibble_mismatches=int((nb!=logical).sum()),native_hashes={v:sha_tensor(orig[k]) for k,v in packed.items()},
               fp32_calibrator_reencoded_code_mismatches=int((cb!=logical).sum()),
               fp32_calibrator_reencoded_magnitude_mismatches=int(((cb&7)!=(logical&7)).sum()),
               fp32_calibrator_reencoded_microscale_mismatches=int((cal.block_scale.view_as(s).view(torch.uint8)!=s.view(torch.uint8)).sum()),
               fp32_calibrator_reencoded_outer=float(cal.outer_scale),physical_target_fixed_grid_code_mismatches=int(mismatched.sum()),
               physical_target_fixed_grid_magnitude_mismatches=int(((db&7)!=(logical&7)).sum()),
               physical_target_fixed_grid_groups_with_mismatches=int(mismatched.any(-1).sum()),
               calibration_vs_deployed_target_relative_l2=float((target-cal_target).norm()/cal_target.norm()),
               target='(W_BF16 - U_native @ D_native)*smooth_native in FP64; D_native acts on raw activations. Outer alpha is the FP32 GEMM scalar.')
    return (state,s,outer,orig,logical,native,target,sphys,u),saved,proof


def gradient_bank(s):
    path=FIT/'selection.json'
    selection=read(path)
    design=read(FIT/'design.json')['design']
    rows=read(FIT/'fit_manifest.json')
    require(len(rows)==100 and len({r['id'] for r in rows})==100 and sorted(Counter(r['category'] for r in rows).values())==[10]*10
            and design['fit_ids']==[r['id'] for r in rows] and design['fit_manifest_sha256']==digest(FIT/'fit_manifest.json')
            and selection['design_sha256']==digest(FIT/'design.json') and sha_tensor(s)==design['original_scale_sha256']
            and selection['fit_selection_sha256']==digest(FIT/'fit_selection.json')
            and selection['checkpoint_sha256']==digest(FIT/'frozen_scales.safetensors'),'Unexpected original FID100 study')
    gradients=[]
    proofs={}
    for r in rows:
        p=FIT/'gradients'/(r['filename']+'.pt')
        grad=checked_checkpoint(p,dict(id=r['id'],run=selection['design_sha256'],original_scale_sha256=sha_tensor(s)))['gradient']
        require(grad.shape==s.shape and grad.dtype==torch.float32 and torch.isfinite(grad).all(),'Incorrect FID scale cotangent')
        proofs[r['id']]=digest(p)
        gradients.append(grad.flatten())
    return torch.stack(gradients),selection,rows,proofs


def geometry(before,after,s0,s1,outer):
    # Work in units of the recorded scale parameter so its existing VJP applies only to this radial coordinate.
    base=before.double()
    change=s1.double()[...,None]*after.double()-s0.double()[...,None]*base
    norm2=base.square().sum(-1)
    proj=(base*change).sum(-1)/norm2.clamp_min(1.e-30)
    tangent=change-proj[...,None]*base
    rel=proj[...,None]*base
    total=float(change.square().sum())
    moved=(s1.double()!=s0.double())
    dt=s1.double()-s0.double()
    require((rel*tangent).sum(-1).abs().max()<1e-8,'Invalid orthogonal projection')
    return proj,dict(update_frobenius_norm=outer*total**.5,radial_frobenius_norm=outer*float(rel.norm()),
                     orthogonal_frobenius_norm=outer*float(tangent.norm()),
                     radial_energy_fraction=float(rel.square().sum())/total if total else None,
                     orthogonal_energy_fraction=float(tangent.square().sum())/total if total else None,
                     changed_groups_with_orthogonal_update=int((tangent.square().sum(-1)>1e-16).sum()),
                     changed_groups_with_reversed_radial_step=int(((proj*dt<0)&moved).sum()),
                     changed_groups_with_zero_radial_step=int(((proj.abs()<1e-12)&moved).sum()),
                     unchanged_groups_with_nonzero_update=int((change.square().sum(-1)[~moved]>0).sum()))


def local_inputs(saved,sphys,u):
    meta,info=saved['metadata'],saved['token_info']
    require(meta['execution_kind']=='bf16' and (meta['denoising_steps'],meta['offset'],meta['sample_count'])==(20,8,8)
            and info['calls']==160 and tuple(saved['x'].shape)==(2080,4608)
            and tuple(saved['spatial_x'].shape)==(8,4096,4608),'Unexpected held-out token capture')
    x=saved['x'].reshape(8,20,13,4608)
    final=x[:,-1].reshape(-1,4608)
    native=load(GEMM)
    old=read(TEACHER)
    require(old['panels']['terminal_rows_eight_prompts']['packed_input_sha256']==digest(GEMM)
            and native['archive_sha256']==old['archive_sha256'] and native['state_sha256']==old['state_sha256']
            and native['input_sha256']==sha_tensor(final)
            and torch.equal(final[-13:],saved['spatial_x'][-2:].reshape(-1,4608)[torch.linspace(0,8191,13).long()]),
            'Wrong terminal prompt or cached native activations')
    codes,scales=unpack_native_activation(native['qact'],native['ascales'])
    xq=(codes.reshape(*scales.shape,16)*scales.float().unsqueeze(-1)).flatten(1)[:len(final)].double()
    h=unpack_hidden(native['hidden'],analytic_offsets())[:len(final)].bfloat16().double()
    return (x.reshape(-1,4608).double()/sphys.double(), xq, h@u.double().T-final.double()@saved['weight'].double().T)


def local_mse(x,residual,target):
    error=residual.double().reshape(1152,4608)-target
    y=(x[0]@error.T).reshape(8,20,13,1152)
    z=x[1]@residual.double().reshape(1152,4608).T+x[2]
    return dict(raw_bf16_inputs_all_steps_fp64_projection=float(y.square().mean()),
                raw_bf16_inputs_terminal_fp64_projection=float(y[:,-1].square().mean()),
                recorded_native_fp4_inputs_terminal_fp64_projection=float(z.square().mean()),
                terminal_fp4_inputs_by_prompt=z.reshape(8,13,1152).square().mean((1,2)).tolist())


def run():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model,saved,proof=get_model()
    state,s0,outer,orig,logical,before,target,sphys,u=model
    gradients,selection,rows,hashes=gradient_bank(s0)
    total_grad=gradients.double().sum(0).reshape_as(s0)
    x=local_inputs(saved,sphys,u)
    beforew=(s0.double()[...,None]*before.double()*outer)
    original_scales=load_file(str(FIT/'frozen_scales.safetensors'))
    require(sha_tensor(s0)==sha_tensor(original_scales['original_scales']), 'Frozen baseline differs')
    original_error=beforew-layout(target)
    baseline=dict(smoothed_weight_mse=float(original_error.square().mean()),
                  raw_input_weight_mse=float((original_error.reshape_as(target)/sphys.double()).square().mean()),
                  **local_mse(x,beforew,target))
    trials=[]
    for frac,prior in zip(BUDGETS,selection['training'],strict=True):
        s1=step_scales(s0,total_grad,frac)
        ds=s1.double()-s0.double()
        mask=ds!=0
        require(prior['fraction']==frac and prior['changed_groups']==int(mask.sum()) and prior['weight']==sha_tensor(s1)
                and abs(float((ds*total_grad).sum())-prior['linear_prediction'])<1e-10, 'Could not reproduce original physical FID step')
        if frac==selection['fraction']:
            require(prior['weight']==sha_tensor(original_scales['logical_scales']), 'Winner physical scales differ')
        reports={}
        level=torch.tensor(E2M1)
        for name in ('fixed','joint'):
            symbols=logical.clone()
            if name=='joint' and mask.any():
                symbols[mask]=bits(encoded(target,s1,outer))[mask]
            signed=level[symbols.long()]
            residual=signed*(outer*s1.float())[...,None]
            new=packed_state(state,residual,s1) if mask.any() else orig
            actual=layout(unpack_weight(new['qweight']))
            require(torch.equal(bits(actual),torch.where(symbols==8,0,symbols)) and
                    torch.equal(new['wscales'].view(torch.uint8),pack_scales(s1).view(torch.uint8))
                    and all(torch.equal(new[k],orig[k]) for k in ('bias','lora_down','lora_up','smooth','smooth_orig','wtscale')),
                    'Proposed levels or scales failed the ordinary physical converter round trip')
            a=bits(actual)
            if not mask.any() or name=='fixed':
                require(sha_tensor(new['qweight'])==proof['native_hashes']['qweight'], 'Zero/fixed candidate changed physical code bytes')
            proj,geo=geometry(before,actual,s0,s1,outer)
            if name=='fixed':
                require(torch.allclose(proj,ds,atol=1e-12,rtol=1e-12),'Fixed-code radial coordinate has incorrect sign or scale')
            by_prompt=gradients.double()@proj.flatten()
            if name=='fixed':
                require(abs(float(by_prompt.sum())-prior['linear_prediction'])<1e-10,'Fixed-code per-prompt Taylor terms fail to sum')
            neww=actual.double()*s1.double()[...,None]*outer
            err=(neww-layout(target))
            nib=symbols.reshape(1152,4608)
            packed_logical=nib[:,::2] | (nib[:,1::2]<<4)
            reports[name]=dict(physical_qweight_sha256=sha_tensor(new['qweight']),physical_wscales_sha256=sha_tensor(new['wscales']),
                    logical_packed_nibbles_sha256=sha_tensor(packed_logical),changed_stored_nibbles=int((symbols!=logical).sum()),
                    changed_physical_codes=int((a!=bits(before)).sum()),changed_group_codes=int((a!=bits(before)).any(-1).sum()),
                    smoothed_weight_mse=float(err.square().mean()),raw_input_weight_mse=float((err.reshape_as(target)/sphys.double()).square().mean()),
                    changed_groups_smoothed_weight_mse=float(err[mask].square().mean()) if mask.any() else None,
                    radial_fid_taylor_sum=float(by_prompt.sum()),radial_fid_terms_by_prompt=by_prompt.tolist(),**geo,**local_mse(x,neww,target))
        if mask.any():
            require(reports['joint']['changed_groups_smoothed_weight_mse']<=reports['fixed']['changed_groups_smoothed_weight_mse']+1e-14,
                    'Nearest teacher rounding increased changed-group error')
        trials.append(dict(fraction=frac,groups_changed=int(mask.sum()),microscale_sha256=sha_tensor(s1),
                    changed_groups_baseline_smoothed_weight_mse=float(original_error[mask].square().mean()) if mask.any() else None,
                    previous_fixed_fid100=prior['fid'],previous_fixed_fid100_change=prior['delta'],previous_fixed_taylor=prior['linear_prediction'],
                    arms=reports))
        print(frac,{k:(v['changed_physical_codes'],v['radial_fid_taylor_sum'],v['raw_bf16_inputs_terminal_fp64_projection'])
                    for k,v in reports.items()},flush=True)
    files=[Path(__file__),ROOT/'scripts/calibrate_layers.py',ROOT/'src/blackwell_quant/quantizer.py',ROOT/'src/blackwell_quant/artifacts.py',
           ROOT/'src/blackwell_quant/native.py',Path(__file__).with_name('pixart_terminal_scale.py'),
           ROOT/'vendor/deepcompressor/deepcompressor/backend/nunchaku/convert.py',ROOT/'vendor/deepcompressor/deepcompressor/backend/nunchaku/utils.py',
           ROOT/'vendor/deepcompressor/deepcompressor/backend/utils.py']
    result=dict(model='PixArt-Sigma',layer=LAYER,source_sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in files},
                torch=str(torch.__version__),fit_selection_sha256=digest(FIT/'selection.json'),gradient_sha256_in_order=hashes,
                fit_prompt_order=[r['id'] for r in rows],native_input_sha256=digest(GEMM),archived_fixed_fid160_change=selection['rerank_delta'],
                reconstruction=proof,baseline=baseline,trials=trials,
                evaluation='2080 held-out BF16 input rows from 8 prompts x 20 calls x 13 sparse tokens, plus their 104 terminal rows. '
                'Eight prompts in the independent activation archive are the replication units; selected tokens from each prompt are correlated. '
                'The FP4-input panel uses archived native packed activations, scales and rounded hidden rows. Local projections use FP64 accumulation '
                'and the exact linear teacher with shared bias cancelled. They exclude native kernel arithmetic, BF16 accumulator/bias epilogues, '
                'other layers, upstream trajectory changes, decoder and image scorer.',
                interpretation='For each group, project (s_new*c_new - s_old*c_old) onto c_old. Dot its coefficient (microscale units) with the '
                '100 archived per-prompt FID100 scale gradient terms. Only the component along the original code vector is observable through these '
                'gradients. Orthogonal code jumps have unknown image derivative and finite changes carry curvature. Historical FIDs apply only to fixed-code arms.')
    record(OUT/'diagnostic.json',result,immutable=True)


if __name__=='__main__':
    run()
