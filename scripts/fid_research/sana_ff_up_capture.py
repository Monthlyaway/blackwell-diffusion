"""Exact last FF-native GEMM and full image suffix replay using one ordinary SANA trajectory."""
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch

from nunchaku.ops.gemm import svdq_gemm_w4a4_cuda
import sana_mjhq_channel_capture as cap
from sana_physical_head_capture import geom, replay
from verify_flux_prompt_gain import require

BLOCK = 'transformer_blocks.19'
POINT = BLOCK+'.ff.point_conv'
KEY = POINT+'.lora_up'
WEIGHTS = cap.ROOT/'artifacts/models/sana_public_nvfp4/transformer_blocks.safetensors'


def native_weights():
    with safe_open(WEIGHTS,framework='pt',device='cpu') as src:
        require(POINT+'.wtscale' not in src.keys(), 'Unexpected tensor alpha')
        return {k:src.get_tensor(POINT+'.'+k).to('cuda') for k in ('qweight','wscales','wcscales')}


def point_output(s, weight, up):
    # C++ allocates the physical image width (2240); both weights and UP use 2304 padded output rows.
    # The released archive contains a bias tensor but the native constructor passes false for point_conv.bias.
    out=torch.empty((2,1024,2240),device=up.device,dtype=torch.bfloat16)
    svdq_gemm_w4a4_cuda(act=s['codes'],wgt=weight['qweight'],out=out,ascales=s['scales'],
                        wscales=weight['wscales'],lora_act_in=s['rank'],lora_up=up,lora_scales=[1.,1.],
                        fp4=True,alpha=1.,wcscales=weight['wcscales'],act_unsigned=False)
    return out


def gated(ff,gate,residual,mode):
    if mode=='separate':
        return ff*gate+residual
    require(mode=='fma','Unknown residual arithmetic')
    return torch.addcmul(residual.double(), ff.double(), gate.double()).bfloat16()


def gate_mode(ff,gate,residual,actual):
    valid=[k for k in ('separate','fma') if torch.equal(gated(ff,gate,residual,k),actual)]
    require(len(valid)==1, 'Native FF residual is ambiguous or does not match either BF16 arithmetic path')
    return valid[0]


def suffix(pipe,s,w,up,mode,spec):
    ff=point_output(s,w,up)
    hidden=gated(ff,s['gate'],s['residual'],mode)
    trans=pipe.transformer
    normalized=trans.norm_out(hidden,s['temb'],trans.scale_shift_table)
    tokens=trans.proj_out(normalized)
    velocity=geom.guided_head(tokens)
    z=replay(velocity,s,spec)
    return ff,hidden,velocity,z,cap.decode(pipe,z)


def fields(m):
    all_values=m.getDebugResults()
    names=dict(codes=POINT+'.quantize.qact',scales=POINT+'.quantize.ascales',rank=POINT+'.quantize.lora_act',
               residual=BLOCK+'.hidden_states_ff',mod=BLOCK+'.shifted_timestep',
               ff=POINT+'.gemm.out',layer_output=BLOCK+'.hidden_states_out')
    try:
        selected={k:all_values[name].detach().to('cuda') for k,name in names.items()}
    finally:
        del all_values
    selected['gate']=selected.pop('mod')[:,5:6].contiguous()
    for key,shape,dtype in [('codes',(2048,2816),torch.uint8),('scales',(352,2048),torch.float8_e4m3fn),
            ('rank',(2048,32),torch.float32),('residual',(2,1024,2240),torch.bfloat16),
            ('ff',(2,1024,2240),torch.bfloat16),('layer_output',(2,1024,2240),torch.bfloat16),
            ('gate',(2,1,2240),torch.bfloat16)]:
        require(selected[key].shape==shape and selected[key].dtype==dtype,'Unexpected native field '+key)
    return selected


@torch.inference_mode()
def observe(pipe,native,row,spec,weight,up,expected_mode=None):
    """Debug snapshots are collected only at the last physical call. The original forward advances the scheduler."""
    m=native.m
    call=0
    recording=False
    states={}
    live={}
    def before(_module,args):
        nonlocal call,recording
        call+=1
        if call==20:
            m.startDebug()
            recording=True
    def after(_module,args,result):
        nonlocal recording
        if call==20:
            try:
                states.update(fields(m))
            finally:
                m.stopDebug()
                recording=False
            live['branch']=result[0].detach().clone()
    def norm_input(_module,args):
        if call==20:
            live['block']=args[0].detach().clone()
            states['temb']=args[1].detach().clone()
    sched=pipe.scheduler
    step=sched.step
    ticks=[]
    @wraps(step)
    def measured(flow,t,sample,*args,**kwargs):
        ticks.append(t.detach())
        if call==20:
            require(sched.step_index==19 and sched.lower_order_nums==2 and len(ticks)==20,'Wrong terminal solver')
            states.update(history0=sched.model_outputs[0].clone(),history1=sched.model_outputs[1].clone(),
                          sample=sample.clone())
            live['velocity']=flow.clone()
        out=step(flow,t,sample,*args,**kwargs)
        if call==20:
            live['latent']=out[0].clone()
        return out
    try:
        with ExitStack() as stack:
            stack.enter_context(pipe.transformer.register_forward_pre_hook(before))
            stack.enter_context(pipe.transformer.register_forward_hook(after))
            stack.enter_context(pipe.transformer.norm_out.register_forward_pre_hook(norm_input))
            stack.enter_context(patch.object(sched,'step',measured))
            im=cap.generate_one(pipe,'sana',row,1024,20)
    finally:
        if recording:
            m.stopDebug()
    require(call==20 and torch.stack(ticks).tolist()==spec['timesteps'] and sched.sigmas.tolist()==spec['sigmas']
            and pipe.guidance_scale==4.5 and torch.equal(live['block'],states['layer_output']), 'Changed ordinary block or grid')
    ref_ff=states.pop('ff')
    ref_hidden=states.pop('layer_output')
    mode=gate_mode(ref_ff,states['gate'],states['residual'],ref_hidden)
    if expected_mode is not None:
        require(mode==expected_mode,'Native residual arithmetic changed between captures')
    ff,hidden,vel,z,test=suffix(pipe,states,weight,up,mode,spec)
    observed={'gemm':torch.equal(ff,ref_ff),'gate':torch.equal(hidden,ref_hidden),
              'cfg':torch.equal(vel,live['velocity']),'solver':torch.equal(z,live['latent']),
              'rgb':np.array_equal(np.asarray(im),np.asarray(test))}
    require(all(observed.values()),'Same-realization native FF replay mismatch '+str(observed))
    require(torch.equal(geom.guided_head(live['branch'].flatten(2).transpose(1,2)),vel),'Ordinary branch layout differs')
    evidence=dict(mode=mode,exact=observed,native_calls=call,stock_rgb=cap.rgb_hash(im),latent=cap.tensor_hash(z),
                  ff=cap.tensor_hash(ff),packed_rank_rms=float(states['rank'].double().square().mean().sqrt()),
                  gate_rms=float(states['gate'].double().square().mean().sqrt()))
    return im,states,evidence
