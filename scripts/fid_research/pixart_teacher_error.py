"""Compare local BF16 reconstruction to the terminal-image FID objective at frozen native up matrices."""
import argparse
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn.functional import linear

from benchmark_frozen_runs import exclusive
from blackwell_quant.artifacts import load_state
from blackwell_quant.native import build_native, unpack_native_activation
from blackwell_quant.research.deterministic_down import analytic_offsets, unpack_hidden
from blackwell_quant.runtime import ROOT
from pixart_large_real_fit import OUT as LARGE, MATCHED, PARENT
from pixart_last_step_fit import LAYER, STATE, read, sha_tensor
from pixart_terminal_gradient import checked_checkpoint, digest, record, save_tensors
from pixart_terminal_up import pack_up
from pixart_validated_step import OUT as VAL

ARCHIVE = STATE.parent / 'heldout_activations' / (LAYER+'.pt')
OUT = LARGE.parent/'terminal_teacher_error'


def cosine(x,y):
    denom=x.norm()*y.norm()
    if denom==0:
        return None
    return float((x*y).sum()/denom)


def physical_weights(include_kid):
    sources=[('matched_plain',PARENT),('matched_shrink',MATCHED),('small_step',VAL),('large_real_shrink',LARGE)]
    if include_kid:
        sources.append(('large_real_KID',LARGE.parent/'large_real_shrunk_kid400_v1'))
    arms={}
    signatures={}
    for name,folder in sources:
        params=folder/'frozen_up.safetensors'
        sel=read(folder/'selection.json')
        weights=load_file(str(params))
        if digest(params)!=sel['checkpoint_sha256']:
            raise ValueError('Incorrect frozen weight artifact')
        if 'original' in arms and not torch.equal(arms['original'],weights['original_up']):
            raise ValueError('Original up changed across fits')
        arms['original']=weights['original_up']
        arms[name]=weights['logical_up']
        signatures[name]=digest(folder/'selection.json')
    return arms,signatures


@torch.no_grad()
def run(include_kid):
    exclusive()
    if torch.cuda.get_device_capability()!=(12,0):
        raise RuntimeError('Requires the Blackwell native path')
    saved=torch.load(ARCHIVE,weights_only=True,map_location='cpu',mmap=True)
    meta=saved['metadata']
    info=saved['token_info']
    if ((meta['execution_kind'],meta['denoising_steps'],meta['offset'],meta['sample_count'])!=('bf16',20,8,8)
            or info['calls']!=160 or tuple(saved['x'].shape)!=(2080,4608)
            or tuple(saved['spatial_x'].shape)!=(8,4096,4608)
            or meta['runtime_sha256']['runtime.py']!=digest(ROOT/'src/blackwell_quant/runtime.py')):
        raise ValueError('Wrong BF16 calibration capture')
    # Runtime recorded 13 uniform rows per call and four complete two-CFG frames,
    # including call 159. Verify the last frame against its independently stored rows.
    terminal=saved['x'].reshape(8,20,13,4608)[:,-1].reshape(-1,4608)
    full=saved['spatial_x'][-2:].reshape(-1,4608)
    loc=torch.linspace(0,len(full)-1,13).long()
    if not torch.equal(full[loc],terminal[-13:]):
        raise ValueError('Last archived frame does not match the stated timestep')
    state=load_state(STATE/(LAYER+'.pt'))
    keys=('residual','down','up','smooth','permutation','scales','global_scale')
    params={k:(v.cuda() if isinstance(v,torch.Tensor) else v) for k in keys if (v:=state.get(k)) is not None}
    layer=build_native(**params,bias=saved['bias'].cuda(),outer='unit')
    native=layer.native
    arms,signatures=physical_weights(include_kid)
    if not torch.equal(pack_up(arms['original']).to(native.proj_up),native.proj_up):
        raise ValueError('Installed native up differs')
    grads={}
    objectives=[('matched_FID',PARENT),('large_real_FID',LARGE)]
    if include_kid:
        objectives.append(('large_real_KID',LARGE.parent/'large_real_shrunk_kid400_v1'))
    for method,folder in objectives:
        grad=torch.zeros_like(arms['original'], dtype=torch.float64)
        source=digest(folder/'design.json')
        for row in read(PARENT/'fit_manifest.json'):
            g=checked_checkpoint(folder/'gradients'/(row['filename']+'.pt'),dict(id=row['id'],run=source))
            grad+=g['gradient'].double()
        grads[method]=grad
    results={}
    archive_hash=digest(ARCHIVE)
    state_hash=digest(STATE/(LAYER+'.pt'))
    for name,cpu in [('terminal_rows_eight_prompts',terminal),('terminal_full_frame_one_prompt',full)]:
        x=cpu.contiguous().to('cuda',torch.bfloat16)
        target=linear(x,saved['weight'].to(x),saved['bias'].to(x))
        cache=STATE.parent/'teacher_error_native_inputs'/(name+'.pt')
        identity=dict(archive_sha256=archive_hash, state_sha256=state_hash, input_sha256=sha_tensor(cpu),
                      torch_version=str(torch.__version__),native_runtime_sha256=digest(ROOT/'src/blackwell_quant/native.py'))
        if not cache.exists():
            packed,ascales,h=native.quantize(x)
            save_tensors(cache,{**identity,'qact':packed.cpu(),'ascales':ascales.cpu(),'hidden':h.cpu()})
        realized=checked_checkpoint(cache,identity)
        packed,ascales,h=(realized[key].cuda() for key in ('qact','ascales','hidden'))
        levels,scales=unpack_native_activation(packed,ascales)
        xq=(levels.reshape(*scales.shape,16)*scales.float().unsqueeze(-1)).flatten(1)[:len(x)]
        smoothed=x.float()/state['smooth'].to(x).float()
        activation_l2=float((smoothed-xq).norm()/smoothed.norm())
        hidden=unpack_hidden(h.cpu(),analytic_offsets())[:len(x)].bfloat16().double()
        values={}
        baseline=None
        for role,w in arms.items():
            native.proj_up.copy_(pack_up(w))
            output=torch.empty_like(target)
            native.forward_quant(packed,ascales,h,output=output)
            error=(output.float()-target.float()).double().cpu()
            if role=='original':
                baseline=error
            delta=error-baseline
            values[role]=dict(mse=float(error.square().mean()),relative_l2=float(error.norm()/target.double().cpu().norm()),
                 update_rms=float(delta.square().mean().sqrt()),update_vs_desired_correction=cosine(delta,-baseline))
        local=2*baseline.T@hidden/baseline.numel()
        results[name]=dict(rows=len(x),packed_input_sha256=digest(cache),activation_relative_l2=activation_l2,weights=values,
                           teacher_vs_image_gradient_cosines={k:cosine(local,g) for k,g in grads.items()})
    record(OUT/('including_kid.json' if include_kid else 'fid_updates.json'),
           dict(implementation=digest(Path(__file__)),archive_sha256=archive_hash,state_sha256=state_hash,weights=signatures,panels=results,
                scope='Calibration activations from the earlier independent eight BF16 QDiff prompts at denoising call 20. '
                      'The complete frame comes from the last of those eight. All weights reuse identical packed FP4 '
                      'activations, E4M3 activation scales and native low-rank sums. Target is BF16 F.linear on true '
                      'archived inputs. MSE gradient uses the native-up BF16 rounding STE at original weights. '
                      'Image FID gradients are from the separate 400 MJHQ training trajectories.'),immutable=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--include-kid',action='store_true')
    run(p.parse_args().include_kid)
