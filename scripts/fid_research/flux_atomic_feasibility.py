"""Audit the native FLUX graph and replay rank32 tile reductions on real BF16 trajectories."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import distribution
import json
from pathlib import Path

import numpy as np
import torch

from atomic_metadata import atomic_write_text
from blackwell_quant.flux_fused import flux_group_specs
from blackwell_quant.research import lattice_down
from flux_context_gain import save
from pixart_poll_winner import store_result
import pixart_rank32_atomic_lattice as tile
from verify_flux_prompt_gain import digest,read,require

ROOT=tile.ROOT
OUT=ROOT/'results/flux/atomic_reduction_v1'
FLUX=OUT.parent
STATES=ROOT/'artifacts/calibration/flux_fused/svd_iter_r32'
DESIGN=FLUX/'direct_fid_gains_v1/design.json'
META=FLUX/'search1024/custom_svd_iter_r32/layer_metadata.json'
CFG=ROOT/'artifacts/models/flux/transformer/config.json'
SPLITS={'train':'activations','heldout':'heldout_activations'}
POSITIONS=[0,3,31,63]
ORDERS={'seed':20261208,'random_permutations':4}
PROBE='transformer_blocks.0.attn.to_qkv'


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT))


def family(name):
    stack,_,suffix=name.split('.',2)
    return stack+'.'+suffix


def producer(name):
    if name.endswith(('.ff.net.2','.ff_context.net.2','.mlp_fc2')):
        return 'fused_gelu_gemm_epilogue'
    if name.endswith(('attn.to_qkv','attn.add_qkv_proj')):
        return 'qkv_calls_standalone_quantize'
    return 'standalone_quantize'


def inventory():
    from nunchaku import NunchakuFluxTransformer2DModelV2
    from nunchaku.models.linear import SVDQW4A4Linear
    from nunchaku.models.attention_processors.flux import NunchakuFluxFA2Processor
    from diffusers.models.activations import GELU
    cfg=read(CFG)
    # Execute the actual wheel patcher against the saved architecture on a meta device.
    with torch.device('meta'):
        model=NunchakuFluxTransformer2DModelV2.from_config(cfg).to(torch.bfloat16)
        model._patch_model(precision='nvfp4',rank=32)
    cores={n:m for n,m in model.named_modules() if isinstance(m,SVDQW4A4Linear)}
    meta=read(META)
    require(set(meta)==set(cores)=={n for n,_,_ in flux_group_specs()} and len(cores)==304,
            'Archive and installed wheel group names differ')
    require(len(model.transformer_blocks)==19 and len(model.single_transformer_blocks)==38
            and all(isinstance(b.ff.net[0],GELU) and isinstance(b.ff_context.net[0],GELU)
                    for b in model.transformer_blocks)
            and all(isinstance(b.act_mlp,torch.nn.GELU) for b in model.single_transformer_blocks)
            and all(type(b.attn.processor) is NunchakuFluxFA2Processor and b.attn.heads==24 and b.attn.head_dim==128
                    for b in [*model.transformer_blocks,*model.single_transformer_blocks]),'Different FLUX branches')
    for n,m in cores.items():
        p=meta[n]
        require(m.rank==32 and m.precision=='nvfp4' and not m.act_unsigned and p['outer']=='unit'
                and p['dtype']=='torch.bfloat16' and not p['spatial'] and not p['permutation']
                and m.proj_down.shape==(p['physical_in'],32) and m.proj_up.shape==(p['physical_out'],32)
                and p['physical_in']==p['in_features'] and p['physical_out']==p['out_features'],
                'Different packed layer or native flags at '+n)
    bins={k:sorted(n for n in cores if producer(n)==k) for k in sorted({producer(n) for n in cores})}
    require([len(bins[k]) for k in ('standalone_quantize','qkv_calls_standalone_quantize','fused_gelu_gemm_epilogue')]
            ==[152,76,76],'Wrong reduction inventory')
    dist=distribution('nunchaku')
    wheel=[p for p in dist.files if str(p) in [
        'nunchaku/models/linear.py','nunchaku/models/attention.py','nunchaku/models/attention_processors/flux.py',
        'nunchaku/models/transformers/transformer_flux_v2.py','nunchaku/ops/fused.py','nunchaku/ops/gemm.py',
        'nunchaku/ops/quantize.py'] or (str(p).startswith('nunchaku/_C.') and str(p).endswith('.so'))]
    require(len(wheel)==8,'Incomplete wheel source set')
    vendor=ROOT/'vendor/nunchaku/src/kernels/zgemm'
    sources=[Path(__file__),DESIGN,META,CFG,Path(tile.__file__),Path(lattice_down.__file__),
             Path(flux_group_specs.__code__.co_filename),ROOT/'src/blackwell_quant/native.py',
             ROOT/'vendor/deepcompressor/deepcompressor/backend/nunchaku/convert.py',
             ROOT/'vendor/deepcompressor/deepcompressor/backend/nunchaku/utils.py',
             *(vendor/p for p in ('gemm_w4a4_launch_impl.cuh','gemm_base.cuh','gemm_utils.cuh','lora.cuh','epilogues.cuh')),
             FLUX/'repeated_prompt_gain_fid_v1/diagnostic.json', ROOT/'results/pixart/rank32_lattice_smoke_v1/completion.json',
             ROOT/'results/flux_fused_numeric_svd_r32.json',lattice_down.DEFAULT_LIBRARY.parent/'build.json']
    selected=[n for n in cores if int(n.split('.')[1]) in (0,18 if n.startswith('transformer_blocks.') else 37)]
    require(len(selected)==24 and sorted(Counter(family(n) for n in selected).values())==[2]*12,
            'Sample first and last of each physical family')
    spec=dict(wheel={str(p):digest(Path(dist.locate_file(p))) for p in wheel},
        sources={rel(p):digest(p) for p in sources},selection=selected,entry_points=bins,
        graph='Installed wheel reconstructed on meta; 19 dual stream and 38 single stream, '
             '24 heads x 128, FlashAttention-2 processor (PyTorch SDPA), 304 actual archived rank32 NVFP4 groups.',
        sampling='Every one of eight calibration and eight disjoint BF16 diagnostic prompts, four denoising calls, '
                 'four archived token positions [0,3,31,63] of 64 evenly spaced saved tokens, first and last block of '
                 'each of 12 physical projection families. Both text/image portions of single-stream inputs are sampled.',
        math='K=128 partial simulated by eight K=16 BF16 input/block matrix products (FP64 local product, FP32 after '
             'each accumulation). This estimate is not a hardware MMA oracle. FP32 ascending/reverse/4 fixed permutations. '
             'For each layer and rank lane fit binary gauge on calibration only with fourfold headroom; round tile partials '
             'to 2^-12, cap integer magnitude floor(2^24/tiles), exactly restore inverse gauge in BF16 UP.',
        error_scope='Reconstruct BF16 low-rank UP output only against ascending-order BF16 rank hidden. '
                    'Fused FC2 sites use captured BF16 teacher GELU activations as surrogate for a native epilogue input.')
    save(OUT/'protocol.json',spec)
    return spec


def verify_sources():
    src=read(DESIGN)['source']['custom']
    cache=ROOT/'artifacts/fingerprints'/(sha256(str(STATES).encode()).hexdigest()+'.json')
    states=read(cache)
    fingerprint=sha256(json.dumps({k:v['sha256'] for k,v in states.items()},sort_keys=True).encode()).hexdigest()
    require(src['states']==str(STATES) and fingerprint==src['state_fingerprint'],'Wrong custom rank factors')
    manifests={}
    for split,folder in SPLITS.items():
        capture=FLUX/('capture_'+folder+'_1024')
        cfg=read(capture/'config.json')
        rows=read(capture/'manifest.json')
        times=[json.loads(s) for s in (capture/'samples.jsonl').read_text().splitlines()]
        require(len(rows)==8 and (cfg['denoising_steps'],cfg['execution_kind'],cfg['tokens'],cfg['resolution'])
                ==(4,'bf16',2048,1024) and rows==read(ROOT/cfg['manifest'])[cfg['offset']:cfg['offset']+8]
                and [(r['filename'],r['seed']) for r in rows]==[(r['filename'],r['seed']) for r in times]
                and all(r['includes_capture_hooks'] for r in times),'Different 1024px BF16 trajectories')
        source=STATES.parent/folder/'manifest.json'
        if split=='train':
            require(digest(source)==src['groups_manifest_sha256'],'Different training capture grouping')
        manifests[split]=dict(rows=rows,cfg=cfg,group=read(source),manifest_sha=digest(source))
    for key in ('id','prompt','seed'):
        require({r[key] for r in manifests['train']['rows']}.isdisjoint(r[key] for r in manifests['heldout']['rows']),
                'Calibration/diagnostic overlap')
    return states,manifests


def capture(name,split,manifests):
    archive=STATES.parent/SPLITS[split]/(name+'.pt')
    m=manifests[split]
    sig=m['group']['output_signatures'][name]
    require(sig==dict(bytes=archive.stat().st_size,mtime_ns=archive.stat().st_mtime_ns),'Changed fused activation archive')
    cap=tile.load(archive)
    info=cap['token_info']
    expected_meta=dict(m['cfg'],prompts=m['rows'])
    require(cap['metadata']==expected_meta and json.loads(json.dumps(cap['fused_group']))=={k:v for k,v in m['group']['layers'][name].items()
            if k!='weight_shape'} and info['calls']==32 and info['steps']==4
            and info['sampling']=='uniform rows per full denoising call','Changed trajectory provenance for '+name)
    x=cap['x']
    require(x.dtype==torch.bfloat16 and x.shape==(2048,cap['weight'].shape[1]) and len(info['shapes'])==1,
            'Unsupported BF16 capture')
    width=x.shape[1]
    length=info['shapes'][0][1]
    x=x.reshape(8,4,64,width)[:,:,POSITIONS].reshape(-1,width).contiguous()
    positions=torch.linspace(0,length-1,64).long()[POSITIONS].tolist()
    if name.startswith('single_'):
        require(length==4352 and [r<256 for r in positions]==[True,True,False,False],
                'Single-stream sample misses text or image')
    return x,dict(path=rel(archive),selected_words_sha256=tile.words(x),tokens=length,token_positions=positions)


def factors(name,states):
    path=STATES/(name+'.pt')
    require(digest(path)==states[path.name]['sha256'],'Wrong calibrated weight for '+name)
    s=tile.load(path)
    require(s['layer']==name and s['method']=='svd_iter_r32' and s['permutation'] is None
            and s['config']['activation_outer']=='unit' and s['config']['effective_rank']==32,'Different rank factors')
    smooth=s['smooth'].bfloat16()
    down=(s['down'].bfloat16().double()/smooth.double()).bfloat16()
    up=s['up'].bfloat16()
    packer=tile.NunchakuWeightPacker(4)
    packed={}
    for role,m in (('down',down),('up',up)):
        is_down=role=='down'
        p=packer.pack_lowrank_weight(m,down=is_down).contiguous()
        require(p.shape==(down.shape[1] if is_down else up.shape[0],32) and
                torch.equal(packer.unpack_lowrank_weight(p,down=is_down),m),'Failed native rank packing')
        packed[role]=tile.words(p)
    sm=packer.pack_scale(packer.pad_scale(smooth.reshape(-1,1),group_size=-1),group_size=-1)
    packed['smooth']=tile.words(sm)
    return down.float().numpy(),up.float().numpy(),packed


def analysis():
    torch.set_num_threads(2)
    spec=inventory()
    states,manifests=verify_sources()
    ids={k:[r['id'] for r in v['rows']] for k,v in manifests.items()}
    design=dict(ids=ids,orders=ORDERS)
    results={}
    for name in spec['selection']:
        d,u,words=factors(name,states)
        x,cal=capture(name,'train',manifests)
        p=tile.partials(x.float().numpy(),d)
        e=tile.fit(p)
        train_peak=float(np.max(np.abs(np.ldexp(p,e-tile.GRID_EXP)))/((1<<24)//len(p)))
        del p,x
        x,hold=capture(name,'heldout',manifests)
        x=x.float().numpy()
        data=tile.compare(name,design,'heldout',x,tile.partials(x,d),d,u,e)
        results[name]=dict(state=states[name+'.pt']['sha256'],original_packed=words,calibration=cal,heldout=hold,
                           exponents=e.tolist(),calibration_cap_fraction=train_peak,prompts=data)
    summary={}
    for mode in ('all',*spec['entry_points']):
        chosen=[v for n,v in results.items() if mode=='all' or producer(n)==mode]
        p=[r for v in chosen for r in v['prompts'].values()]
        s={k:sum(x[k] for x in p) for k in ('hidden_elements','tile_elements','clipped','ordinary_order_fp32_changed',
                                              'ordinary_order_bf16_changed','lattice_vs_ascending_bf16_changed')}
        worst=max(p,key=lambda r:r['error']['lattice_vs_ascending_post']['relative_rms'])
        s.update(sites=len(chosen),max_cap_fraction=max(x['max_unsnapped_cap_fraction'] for x in p),
                 max_relative_rms_lowrank_output=worst['error']['lattice_vs_ascending_post']['relative_rms'],
                 worst_site=worst['layer'])
        summary[mode]=s
    store_result(OUT/'cpu.json',dict(protocol=digest(OUT/'protocol.json'),sampling=POSITIONS,order=ORDERS,
                 split_ids=ids,manifests={k:v['manifest_sha'] for k,v in manifests.items()},layers=results,summary=summary))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('register','analyse'))
    if cli.parse_args().stage=='register':
        inventory()
    else:
        analysis()
