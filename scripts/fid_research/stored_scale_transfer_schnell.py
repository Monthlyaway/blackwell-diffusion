"""Replay two activation encoders on the released Schnell FP4 checkpoint and real BF16 image tokens."""
import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F

import flux_dev_packed_weight_audit as packed
from blackwell_quant.quantizer import nvfp4, round_e2m1
from search_fid_features import ROOT, digest
from search_flux_gains import save

REPORT = ROOT/'results/reports/stored_scale_transfer_v1/schnell.json'
NATIVE = ROOT/'artifacts/models/flux_native/svdq-fp4_r32-flux.1-schnell.safetensors'
BF = ROOT/'artifacts/models/flux/transformer'
STUDY = ROOT/'results/flux/direct_fid_gains_v1/design.json'
SUFFIXES = ('attn.to_out.0', 'ff.net.0.proj')
NAMES = [f'transformer_blocks.{block}.{suffix}' for block in (0, 9, 18) for suffix in SUFFIXES]
METRICS = ('activation', 'projected', 'output')
TOKEN_ROWS = torch.arange(4, 64, 8)
OUTPUT_ROWS = 96
require = packed.require


def read(path):
    return json.loads(path.read_text())


def words(value):
    raw = value.contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(raw).hexdigest()


def capture_sources(split):
    dirname, offset = ('activations', 0) if split == 'train' else ('heldout_activations', 8)
    run = ROOT/f'results/flux/capture_{dirname}_1024'
    source = ROOT/'artifacts/calibration/flux_fused'/dirname
    config = read(run/'config.json')
    manifest = read(run/'manifest.json')
    original = ROOT/config['manifest']
    require((config['model'],config['execution_kind'],config['resolution'],config['denoising_steps'],config['tokens']) ==
            ('flux','bf16',1024,4,2048) and digest(original)==config['manifest_sha256'] and
            config['offset']==offset and manifest==read(original)[offset:offset+8], 'Different captured trajectories')
    calls = [json.loads(s) for s in (run/'samples.jsonl').read_text().splitlines()]
    require([(r['filename'],r['seed']) for r in calls]==[(r['filename'],r['seed']) for r in manifest] and
            all(r['includes_capture_hooks'] for r in calls), 'Capture hooks or prompt order changed')
    recorded = read(source/'manifest.json')
    files = [run/'config.json', run/'manifest.json', run/'samples.jsonl', source/'manifest.json', original]
    return config, manifest, source, recorded, files


def read_input(data,name,inds,weight,bias):
    config, manifest, source, recorded, _ = data
    path = source/(name+'.pt')
    signature = recorded['output_signatures'][name]
    require((path.stat().st_size,path.stat().st_mtime_ns)==(signature['bytes'],signature['mtime_ns']),'Capture file changed')
    blob = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    info, group = blob['token_info'], blob['fused_group']
    require(group['source_layers']==[name] and group['deployed_module']==name and group['input_columns'] is None and
            group['bias_policy']=='source' and group.items() <= recorded['layers'][name].items(),
            'Expected direct, unsliced image projection')
    require(blob['metadata']['prompts']==manifest and all(blob['metadata'][k]==config[k] for k in ('model','manifest_sha256','offset','runtime_sha256')) and
            info['sampling']=='uniform rows per full denoising call' and info['steps']==4 and info['calls']==32 and
            info['shapes']==[[1,4096,3072]] and blob['x'].shape==(2048,3072) and blob['x'].dtype==torch.bfloat16 and
            torch.equal(blob['weight'][inds],weight) and torch.equal(blob['bias'][inds],bias),
            'Capture does not match same-input BF16 teacher')
    chosen = blob['x'].reshape(8,4,64,3072)[:,:,TOKEN_ROWS].contiguous()
    return chosen, dict(path=str(path.relative_to(ROOT)), capture_manifest_signature=signature,
                        bf16_selected_word_sha256=words(chosen))


def read_checkpoint(fp, index, name, bfindex):
    param = lambda key: fp.get_tensor(index[name+'.'+key])
    q, micro = param('qweight'),param('wscales')
    n,k = q.shape[0],2*q.shape[1]
    require(k==3072 and n== (3072 if name.endswith(SUFFIXES[0]) else 12288) and n%OUTPUT_ROWS==0, 'Different layout')
    # Pick one midpoint per equal-width output stratum, independent of data and of error.
    inds = torch.arange(OUTPUT_ROWS)*(n//OUTPUT_ROWS) + n//(2*OUTPUT_ROWS)
    tile = packed.check_tile(q,micro, (int(name.split('.')[1])+1)*73)
    codes, scales = packed.packed_rows(q,micro,inds)
    residual = (torch.tensor(packed.E2M1)[codes.long()].reshape(len(inds),k//16,16)*scales.float()[...,None]).flatten(1)
    smooth = packed.packed_vector(param('smooth_factor'))
    require(torch.equal(smooth,packed.packed_vector(param('smooth_factor_orig'))) and (smooth>0).all() and
            name+'.wtscale' in index and name+'.wcscales' not in index,'Unexpected smooth folding or channel scales')
    alpha = param('wtscale').float().reshape(())
    require(torch.isfinite(alpha) and alpha>0,'Invalid tensor scale')
    raw_down,raw_up = param('proj_down'),param('proj_up')
    down = packed.PACK.unpack_lowrank_weight(raw_down,down=True).contiguous()
    full_up = packed.PACK.unpack_lowrank_weight(raw_up,down=False).contiguous()
    require(torch.equal(raw_down,packed.PACK.pack_lowrank_weight(down,down=True)) and
            torch.equal(raw_up,packed.PACK.pack_lowrank_weight(full_up,down=False)) and
            down.dtype==full_up.dtype==torch.bfloat16 and down.shape==(32,k) and full_up.shape==(n,32),
            'Different physical rank32 factors')
    up = full_up[inds]
    deployed_bias = packed.packed_vector(param('bias'))[inds]
    teacher = []
    shards = {}
    for key in ('weight','bias'):
        source = name+'.'+key
        shards[source] = bfindex[source]
        with safe_open(str(BF/bfindex[source]),framework='pt',device='cpu') as bf:
            selected = bf.get_slice(source)
            teacher.append(torch.cat([selected[i:i+1] for i in inds.tolist()]))
    weight,bias = teacher
    require(weight.dtype==bias.dtype==torch.bfloat16 and torch.equal(bias,deployed_bias),
            'Unexpected released bias offset at '+name)
    used = dict(output_rows=inds.tolist(),weight_shape=[n,k],input_columns='all',native_prefix=index[name+'.qweight'].rsplit('.',1)[0],
                native_alpha=float(alpha),independent_pack_tile=list(tile),teacher_shards=shards,
                selected_words_sha256={key:words(value) for key,value in dict(
                    codes=codes,scales=scales,smooth=smooth,alpha=alpha,bf16_up=up,bf16_raw_down=down,bias=bias,teacher_weight=weight).items()})
    return inds, weight, bias, (smooth,residual,alpha,down,up), used


def encode(z):
    blocks = z.reshape(len(z),-1,16)
    stock = nvfp4(z,outer='unit',round_scale_first=False,return_metadata=True)
    e4m3 = (blocks.abs().amax(-1,keepdim=True)*(1./6.)).clamp_max(448.).to(torch.float8_e4m3fn)
    require(torch.equal(e4m3.view(torch.uint8),stock.block_scale.view(torch.uint8)), 'E4M3 words differ')
    s = e4m3.float()
    # Products of the E4M3 scale and seven E2M1 midpoints are exactly representable.
    mag = torch.zeros_like(blocks,dtype=torch.int32)
    for i,mid in enumerate((.25,.75,1.25,1.75,2.5,3.5,5.)):
        mag += blocks.abs().ge(s*mid) if i%2 else blocks.abs().gt(s*mid)
    signed = torch.copysign(blocks.new_tensor([0.,.5,1.,1.5,2.,3.,4.,6.])[mag.long()],blocks)
    recode = torch.where(s==0,0.,signed)
    raw = (blocks.abs().amax(-1,keepdim=True)*(1./6.)).clamp_max(448.)
    rn = torch.copysign(round_e2m1(blocks*torch.where(raw>0,raw.reciprocal(),0.)).abs(),blocks)
    old = (rn*s).reshape_as(z)
    new = (recode*s).reshape_as(z)
    defined = (blocks.abs().amax(-1,keepdim=True)>0).expand_as(blocks)
    changed = (rn.view(torch.int32)!=recode.view(torch.int32))&defined
    decoded_changes = int((old!=new).sum())
    zero_scale_changes = int((changed & (s==0)).sum())
    require(decoded_changes+zero_scale_changes==int(changed.sum()),'Unexpected signed-zero change at nonzero scale')
    # Rounding the reciprocal in stock normalization can only change a midpoint decision.
    tie = torch.zeros_like(blocks,dtype=torch.bool)
    ideal_den = blocks.abs().amax(-1,keepdim=True).double().clamp_max(2688.)
    for mid in (.25,.75,1.25,1.75,2.5,3.5,5.):
        tie |= blocks.abs().double()*6 == ideal_den*mid
    require(not ((rn!=stock.codes)&defined&~tie).any() and ((new-z).abs()<=(old-z).abs()).all(),
            'Nearest error rose or reciprocal sensitivity outside a tie')
    return old,new,dict(elements=z.numel(),groups=s.numel(),changed_levels=int(changed.sum()),
                        changed_decoded_elements=decoded_changes,changed_codes_at_zero_scale=zero_scale_changes,
                        defined_levels=int(defined.sum()),zero_input_groups=int((~defined[...,0]).sum()),
                        scale_bytes_changed=0,zero_stored_groups=int((s==0).sum()),
                        clipped_groups=int((blocks.abs().amax(-1)>2688).sum()),
                        stock_rn_reciprocal_vs_divide_disagreements=int(((stock.codes!=rn)&defined).sum()),
                        stock_ideal_midpoint_elements=int((tie&defined).sum())),dict(
                            stock_code_levels=words(rn),recoded_code_levels=words(recode),e4m3=words(e4m3))


def sums(x,weight,bias,params):
    smooth,residual,alpha,down,up = params
    z = (x/smooth).float()
    old,new,c,sh = encode(z)
    hidden = F.linear(x,down).float()
    teacher = F.linear(x,weight,bias).float()
    c['outputs'] = teacher.numel()
    sse = {k:[] for k in METRICS}
    for q in (old,new):
        e = q-z
        projected = F.linear(e,residual)*alpha
        main = (F.linear(q,residual)*alpha).bfloat16()
        output = torch.addmm((main+bias).float(),hidden,up.float().T).bfloat16().float()
        for name,error in zip(METRICS,(e,projected,output-teacher),strict=True):
            sse[name].append(float(error.double().square().sum()))
    return dict(counts=c,sse=sse,encoded_words_sha256=sh)


def pool(rows):
    c = {k:sum(row['counts'][k] for row in rows) for k in rows[0]['counts']}
    mse = {}
    for metric in METRICS:
        n = c['elements' if metric=='activation' else 'outputs']
        a,b = [sum(r['sse'][metric][i] for r in rows)/n for i in range(2)]
        mse[metric] = dict(stock=a,recoded=b,ratio=b/a)
    return dict(counts=c,changed_code_fraction=c['changed_levels']/c['defined_levels'],mse=mse)


def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    data = {s:capture_sources(s) for s in ('train','heldout')}
    ids = [r['id'] for d in data.values() for r in d[1]]
    require(len(set(ids))==len(ids)==16,'Nonindependent splits')
    native_record = read(STUDY)['source']['official']
    bfmap_path = BF/'diffusion_pytorch_model.safetensors.index.json'
    bfmap = read(bfmap_path)['weight_map']
    files = {p for d in data.values() for p in d[-1]}|{STUDY,bfmap_path,Path(__file__),Path(packed.__file__),
        ROOT/'src/blackwell_quant/quantizer.py',ROOT/'vendor/nunchaku/src/kernels/zgemm/gemm_w4a4.cuh',
        ROOT/'vendor/nunchaku/src/kernels/zgemm/gemm_base.cuh',ROOT/'vendor/nunchaku/src/kernels/zgemm/lora.cuh'}
    import inspect
    from nunchaku.models.attention_processors.flux import NunchakuFluxFA2Processor
    from nunchaku.models.linear import SVDQW4A4Linear
    from nunchaku.ops.fused import fused_gelu_mlp
    for obj in (NunchakuFluxFA2Processor,SVDQW4A4Linear,fused_gelu_mlp,packed.convert_flux_state_dict):
        files.add(Path(inspect.getfile(obj)).resolve())
    require('attn.to_out[0](hidden_states)' in inspect.getsource(NunchakuFluxFA2Processor) and
            'fc1.quantize(x)' in inspect.getsource(fused_gelu_mlp) and
            inspect.signature(SVDQW4A4Linear).parameters['act_unsigned'].default is False, 'Changed signed, unshifted input dispatch')
    layers = {}
    with safe_open(str(NATIVE),framework='pt',device='cpu') as fp:
        meta = json.loads(fp.metadata()['quantization_config'])
        cfg = json.loads(fp.metadata()['config'])
        require(not cfg['guidance_embeds'] and all(meta[key]['dtype']=='fp4_e2m1_all' and
                meta[key]['group_size']==16 for key in ('weight','activation')),'Unexpected public format')
        index = packed.convert_flux_state_dict({k:k for k in fp.keys()})
        for name in NAMES:
            inds, weight, bias, params, desc = read_checkpoint(fp,index,name,bfmap)
            layers[name] = dict(projection=desc)
            for split,d in data.items():
                x,rec = read_input(d,name,inds,weight,bias)
                prompts = [sums(prompt.flatten(0,1),weight,bias,params) for prompt in x]
                layers[name][split] = dict(inputs=rec,by_prompt=prompts,summary=pool(prompts))
    summary = {}
    for split in data:
        summary[split] = {}
        for suffix in ('all',*SUFFIXES):
            rows = [p for name in NAMES if suffix=='all' or name.endswith(suffix) for p in layers[name][split]['by_prompt']]
            summary[split][suffix] = pool(rows)
    report = dict(model='FLUX.1-schnell',checkpoint='released SVDQuant FP4 rank32',checkpoint_path=str(NATIVE.relative_to(ROOT)),
        # Hashes of the used words above are recomputed. This full-file hash was recorded in the original release study.
        prior_checkpoint_sha256=native_record['native_checkpoint_sha256'],quantization=meta,
        scope='Official dual-block image attention output and image feedforward first projection (pre-GELU), blocks 0, 9, 18. '
              'Direct signed, zero-shift activations. Real BF16 teacher trajectories, 8+8 prompts, all four calls. '
              '8 positions of 64 captured 4096 image tokens per call. 96 output strata and all 3072 input columns per projection. '
              'No text, concatenated/split tensors, GELU-output encoder, single blocks or QKV.',
        model_math='Unit activation outer. BF16(raw / packed smooth). Decode signed E2M1 x same E4M3; stock multiplies by the '
                   'FP32 reciprocal of the unrounded capped scale, recode uses exact stored midpoint comparisons and canonical zero. '
                   'Count changes to the signed code on nonzero input groups, including signed zero. Main matmul x scalar '
                   'wtscale then BF16, bias addition BF16; raw unsmoothed BF16 rank32 hidden then rank-up plus biased main, BF16. '
                   'Projected error is (Q(z)-z) @ residual.T * alpha before the epilogue. CPU reductions approximate native '
                   'accumulation/atomic order and stock approximate reciprocal. Targets use same-input BF16 dense F.linear.',
        capture_ids={k:[r['id'] for r in d[1]] for k,d in data.items()},seeds={k:[r['seed'] for r in d[1]] for k,d in data.items()},
        selected_rows_within_each_64=TOKEN_ROWS.tolist(),layers=layers,summaries=summary, torch=str(torch.__version__),
        files_sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in sorted(files)}, cuda_initialized=torch.cuda.is_initialized())
    require(not report['cuda_initialized'],'Unexpected CUDA use')
    save(REPORT,report,immutable=True)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    with torch.inference_mode():
        main()
