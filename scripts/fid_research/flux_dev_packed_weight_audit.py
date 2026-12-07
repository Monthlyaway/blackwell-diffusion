"""Compare physical FLUX.1-dev rank-32 gains with the dev BF16 weights and nine measured search FIDs."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy.stats import kendalltau, spearmanr
import torch

from atomic_metadata import atomic_write_text
from blackwell_quant.flux_fused import flux_group_specs
from deepcompressor.backend.nunchaku.utils import NunchakuWeightPacker
from nunchaku.models.transformers.transformer_flux_v2 import convert_flux_state_dict
from flux_dev_final5000 import reference, verified_features
from pixart_terminal_scale import E2M1, unpack_weight, unpack_scales
from search_fid_features import ROOT, digest
from search_flux_gains import optimize
from compare_flux_supervisors import label, read, row_hash

SOURCE = ROOT/'results/flux_dev/direct_fid_gains_v1'
MODELS = ROOT/'artifacts/models'
OUT = ROOT/'results/flux_dev/packed_weight_audit_v1'
GAINS = [1., .9375, 1.0625, .96875, 1.03125]
ROWS = 64
PACK = NunchakuWeightPacker(4)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def packed_vector(x):
    n = x.numel()
    require(x.dtype == torch.bfloat16 and n % 128 == 0, 'Bad packed BF16 vector')
    logical = x.reshape(n//128, 8, 4, 2, 2).transpose(2, 3).contiguous().view(n)
    require(torch.equal(PACK.pack_scale(logical[:,None], -1).view(-1), x.view(-1)), 'Vector pack mismatch')
    return logical


def packed_rows(q, micro, rows):
    """Gather all input columns for arbitrary logical output rows from interleaved SM120 tiles."""
    n, half = q.shape
    k = 2*half
    require(q.dtype == torch.int8 and micro.dtype == torch.float8_e4m3fn and
            micro.shape == (k//16,n) and n%128 == k%128 == 0, 'Bad E2M1/E4M3 geometry')
    kt = torch.arange(k//64)
    w = q.view(torch.int32).view(n//128,k//64,8,8,4,2,2)
    # Advanced index into (output tile, input tile, output pack, output lane,
    # input lane, output subpack, input subpack). Each word contains eight nibbles.
    i, t = rows[:,None], kt[None,:]
    words = w[i//128, t, (i%128)//16, i%8, :, (i//8)%2, :]
    words = words.transpose(2,3)
    codes = ((words[...,None] >> torch.arange(0,32,4,dtype=torch.int32)) & 15).reshape(len(rows),k)
    b = micro.view(torch.uint8).view(n//128,k//64,8,4,4,4)
    scales = b[i//128,t,i%8,(i//8)%4,(i//32)%4,:].reshape(len(rows),k//16)
    require((scales<=126).all(), 'Nonfinite or negative E4M3 scale')
    return codes, scales.view(torch.float8_e4m3fn)


def check_tile(q, micro, index):
    """Invert a physical 128×128 tile of each deployed matrix with the original DeepCompressor packer."""
    n,k = q.shape[0],2*q.shape[1]
    a,b = index%(n//128),2*((index//7)%(k//128))
    raw = q.view(n//128,k//64,-1)[a,b:b+2].reshape(128,64)
    sm = micro.view(torch.uint8).view(n//128,k//64,-1)[a,b:b+2].reshape(8,128).view(torch.float8_e4m3fn)
    codes,scales = packed_rows(raw,sm,torch.arange(128))
    require(torch.equal(PACK.pack_weight(codes.clone()),raw) and
            torch.equal(PACK.pack_scale(scales.bfloat16(),16).view(torch.uint8),sm.view(torch.uint8)) and
            torch.equal(unpack_weight(raw).view(torch.int32),torch.tensor(E2M1)[codes.long()].view(torch.int32)) and
            torch.equal(unpack_scales(sm).view(torch.uint8),scales.view(torch.uint8)), 'Tile roundtrip mismatch')
    return a,b


def selector(group):
    seed = int.from_bytes(hashlib.sha256(('flux-dev-weight-row-audit-v1/'+group).encode()).digest()[:8],'little')
    return np.random.default_rng(seed)


def search_receipts():
    design,selection = read(SOURCE/'design.json'),read(SOURCE/'selection.json')
    m = Path(design['search']['path'])
    rows = read(m)[:128]
    require(design['model']=='dev' and design['train_base']=='official' and design['steps']==50 and
            selection['design_sha256']==digest(SOURCE/'design.json') and design['search']['sha256']==digest(m) and
            row_hash(rows)==design['search']['selected_rows_sha256'] and len(rows)==len({r['id'] for r in rows})==128,
            'Wrong dev search identity')
    real,h = reference(SOURCE,design,'search',rows)
    def verify(point):
        result = read(SOURCE/'official/search'/label(point)/'fid.json')
        verified_features(SOURCE,design,'search',point,rows,result,real,h)
        return result
    def check_round(i,actual):
        require(actual==read(SOURCE/'rounds'/f'{i}.json'), 'Search round changed')
    chosen,trials=optimize(verify,2,1/16,check_round)
    require(chosen==selection['chosen'] and trials==selection['realized_search_scores'] and len(trials)==9,
            'Search archive does not reproduce')
    return design,trials


def family_type(group, part):
    if 'qkv' in group:
        return ('q','k','v')[part]
    if '.attn.' in group:
        return 'attn_out'
    return 'ff_up' if group.endswith(('mlp_fc1','net.0.proj')) else 'ff_down'


def sample_group(name,parts,span,native,bf,weight_map,index):
    def param(key):
        return native.get_tensor(index[name+'.'+key])
    q,sm = param('qweight'),param('wscales')
    n,k = q.shape[0],2*q.shape[1]
    rng=selector(name)
    tile=check_tile(q,sm,int(rng.integers(0,100000)))
    smooth,orig=packed_vector(param('smooth_factor')),packed_vector(param('smooth_factor_orig'))
    require(torch.equal(smooth,orig) and (smooth>0).all() and smooth.shape==(k,),
            'Unresolved upstream smooth-factor folding or bad geometry')
    ckey,tkey=name+'.wcscales',name+'.wtscale'
    require((ckey in index) != (tkey in index), 'Ambiguous dev outer scale representation')
    outer=packed_vector(param('wcscales')).double() if ckey in index else param('wtscale').double().view(1).expand(n)
    require(outer.shape==(n,) and (outer>0).all() and torch.isfinite(outer).all(), 'Bad outer scale')
    actual={}
    for key,down in [('proj_down',True),('proj_up',False)]:
        p=param(key)
        v=PACK.unpack_lowrank_weight(p,down=down).contiguous()
        require(torch.equal(PACK.pack_lowrank_weight(v,down=down),p) and v.dtype==torch.bfloat16, 'Rank32 pack mismatch')
        actual[key]=v
    down,up=actual['proj_down'].double(),actual['proj_up']
    require(down.shape==(32,k) and up.shape==(n,32),'Incorrect up/down rank or orientation')
    bias=packed_vector(param('bias'))
    width=n//len(parts)
    require(n==width*len(parts) and len(parts) in (1,3),'Unexpected fused split')
    sample=np.stack([np.sort(rng.choice(width,ROWS,replace=False)) for part in parts])
    selected=torch.as_tensor((sample+width*np.arange(len(parts))[:,None]).reshape(-1))
    codes,micros=packed_rows(q,sm,selected)
    decoded=torch.tensor(E2M1,dtype=torch.float64)[codes.long()].view(len(selected),k//16,16)
    residual=(decoded*micros.double()[:,:,None]).reshape(len(selected),k)*outer[selected,None]/smooth.double()[None,:]
    base_up=up[selected]
    branch=base_up.double()@down
    cols=slice(*span) if span else slice(None)
    teacher,teacher_bias=[],[]
    for part,rows in zip(parts,sample,strict=True):
        key=part+'.weight'
        weight=bf[weight_map[key]].get_tensor(key)
        checked_cols=(span[1]-span[0]) if span else weight.shape[1]
        require(weight.dtype==torch.bfloat16 and weight.shape==(width,15360 if span else k) and checked_cols==k,
                'Different BF16 weight or input slice '+part)
        teacher.append(weight[torch.from_numpy(rows),cols].double())
        bkey=part+'.bias'
        b=bf[weight_map[bkey]].get_tensor(bkey)[torch.from_numpy(rows)] if bkey in weight_map else torch.zeros(ROWS)
        teacher_bias.append(torch.zeros_like(b) if span and span[0]==0 else b)
    teacher=torch.cat(teacher)
    offset=bias[selected].double()-torch.cat(teacher_bias).double()
    error=residual+branch-teacher
    # Compute BF16-rounded gain shifts once. Quadratic differences below do not subtract two large losses.
    shifts=[((base_up.float()*g).bfloat16().double()-base_up.double()) for g in GAINS]
    gram=down@down.T
    dot=error@down.T
    delta=torch.stack([(2*dot*du + (du@gram)*du).sum(1) for du in shifts],dim=1)
    coeff=torch.stack([(error*branch).sum(1),branch.square().sum(1)],dim=1)
    require(torch.isfinite(delta).all() and torch.isfinite(coeff).all() and (coeff[:,1]>0).all(), 'Invalid row statistics')
    # An exact dense check on one sampled output for every realized BF16 gain per physical layer.
    for j,g in enumerate(GAINS):
        d=((base_up[:1].float()*g).bfloat16().double()@down)-branch[:1]
        target=((2*error[:1]+d)*d).sum()
        require(torch.isclose(target,delta[0,j],atol=1e-10,rtol=1e-8),'Dense row and Gram losses differ')
    return dict(name=name, native_prefix=index[name+'.qweight'].removesuffix('.qweight'),
                shape=[n,k],parts=parts,input_slice=span,checked_tile=tile,
                outer='channel' if ckey in index else 'global',
                smooth_min=float(smooth.min()),smooth_max=float(smooth.max()),
                bias_mismatch_rows=int(offset.ne(0).sum()),bias_max_abs=float(offset.abs().max())), dict(
        row=selected.numpy(), part=np.repeat([family_type(name,p) for p in range(len(parts))],ROWS),
        expansion=np.full(len(selected),width/ROWS), inputs=np.full(len(selected),k),
        teacher_sq=teacher.square().sum(1).numpy(),error_sq=error.square().sum(1).numpy(),
        branch_sq=coeff[:,1].numpy(),error_dot_branch=coeff[:,0].numpy(),delta=delta.numpy())


def aggregate(data,mask):
    w=data['expansion'][mask]
    def total(key):
        return float(w@data[key][mask])
    T=total('teacher_sq'); B=total('error_sq')
    dot=total('error_dot_branch'); branch=total('branch_sq')
    d=w@data['delta'][mask]
    require(B>0 and T>0 and branch>0,'Empty or degenerate stratum')
    opts=1-data['error_dot_branch'][mask]/data['branch_sq'][mask]
    return dict(parameters=int(total('inputs')),sampled_outputs=len(w),error_sse=B,teacher_sse=T,
                rel_frobenius=(B/T)**.5,continuous_optimum=1-dot/branch,
                row_opt_quantiles=np.quantile(opts,[.1,.25,.5,.75,.9]).tolist(),
                row_opt_below_unit=float(np.mean(opts<1)),row_grid_opt_counts=np.bincount(
                    data['delta'][mask].argmin(axis=1),minlength=len(GAINS)).tolist(),
                rounded_delta_sse=d.tolist(),rounded_best_gain=GAINS[np.argmin(d)])


def run():
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    design,trials=search_receipts()
    bfbase=MODELS/'flux_dev'
    receipt=ROOT/'results/flux_dev/checkpoints_bf16.json'
    require(digest(receipt)==design['source']['official']['base_receipt_sha256'],'BF16 source receipt changed')
    nativefile=Path(design['source']['checkpoint_path'])
    idx=bfbase/'transformer/diffusion_pytorch_model.safetensors.index.json'
    weight_map=read(idx)['weight_map']
    shards=sorted(set(weight_map.values()))
    files={nativefile:design['source']['official']['native_checkpoint_sha256']}
    for path in [idx,*[idx.parent/s for s in shards]]:
        files[path]=read(receipt)['files'][str(path.relative_to(bfbase))]['sha256']
    for path,h in files.items():
        require(digest(path)==h, 'Different physical model file '+str(path))
    specs=flux_group_specs()
    groups=[]; raw=defaultdict(list)
    with ExitStack() as stack:
        def opened(path):
            return stack.enter_context(safe_open(str(path),framework='pt',device='cpu'))
        native=opened(nativefile)
        index=convert_flux_state_dict({k:k for k in native.keys()})
        meta=json.loads(native.metadata()['quantization_config'])
        require(meta['weight']['group_size']==16 and meta['weight']['dtype']=='fp4_e2m1_all' and
                set(n for n,p,s in specs)=={k.removesuffix('.proj_up') for k in index if k.endswith('.proj_up')},
                'Wrong released model class/scope')
        bf={s:opened(idx.parent/s) for s in shards}
        for i,(name,parts,span) in enumerate(specs):
            info,arrays=sample_group(name,parts,span,native,bf,weight_map,index)
            groups.append(info)
            for k,v in arrays.items():
                raw[k].append(v)
            raw['group'].append(np.full(len(arrays['row']),i))
            if (i+1)%32==0:
                print(f'Dev weights {i+1}/{len(specs)}',flush=True)
    data={k:np.concatenate(v) for k,v in raw.items()}
    all_rows=np.ones(len(data['row']),dtype=bool)
    att=np.isin(data['part'],['q','k','v','attn_out'])
    by={a:aggregate(data,m) for a,m in [('all',all_rows),('attention',att),('feedforward',~att),
                  *((s,data['part']==s) for s in np.unique(data['part']))]}
    for i,g in enumerate(groups):
        g['stats']=aggregate(data,data['group']==i)
    comparison=[]
    for s in trials:
        a,f=s['gains']
        change=by['attention']['rounded_delta_sse'][GAINS.index(a)] + by['feedforward']['rounded_delta_sse'][GAINS.index(f)]
        comparison.append(dict(gains=[a,f],fid128=s['fid'],delta_fid128=s['fid']-trials[0]['fid'],
            weight_sse=by['all']['error_sse']+change,delta_weight_mse=change/by['all']['parameters'],
            delta_weight_sse_percent=100*change/by['all']['error_sse'],feature_sha256=s['features_sha256'],
            score_sha256=digest(SOURCE/'official/search'/label((a,f))/'fid.json')))
    def rank(points):
        x=[r['delta_weight_mse'] for r in points];y=[r['fid128'] for r in points]
        return dict(n=len(x),spearman=float(spearmanr(x,y).statistic),kendall=float(kendalltau(x,y).statistic))
    correlations=dict(all=rank(comparison),nonunit=rank(comparison[1:]),
                      attention_nonunit=rank([r for r in comparison if r['gains'][0]!=1]),
                      feedforward_nonunit=rank([r for r in comparison if r['gains'][1]!=1]))
    OUT.mkdir(parents=True,exist_ok=True)
    cache=OUT/'sampled_rows.npz'
    with cache.with_suffix('.tmp').open('wb') as stream:
        np.savez_compressed(stream,**data)
    cache.with_suffix('.tmp').replace(cache)
    paths=[Path(__file__),SOURCE/'selection.json',SOURCE/'design.json',SOURCE/'rounds/0.json',SOURCE/'rounds/1.json',
           receipt,ROOT/'src/blackwell_quant/flux_fused.py',Path(__file__).with_name('pixart_terminal_scale.py'),
           Path(__file__).with_name('flux_dev_final5000.py'),ROOT/'scripts/search_fid_features.py']
    for rel in ['deepcompressor/deepcompressor/backend/nunchaku/utils.py','deepcompressor/deepcompressor/backend/nunchaku/convert.py',
                'nunchaku/nunchaku/models/transformers/transformer_flux_v2.py','nunchaku/nunchaku/models/transformers/utils.py',
                'nunchaku/nunchaku/models/linear.py','nunchaku/src/kernels/zgemm/gemm_w4a4.cuh',
                'nunchaku/src/kernels/zgemm/gemm_base.cuh','nunchaku/src/kernels/zgemm/gemm_w4a4_launch_impl.cuh']:
        paths.append(ROOT/'vendor'/rel)
    result=dict(model='FLUX.1-dev',device='CPU',search_images=128,new_images=0,rows_per_source_output_matrix=ROWS,
                sampling='uniform without replacement within every original output matrix; all input columns, separately sliced single-block outputs; inverse inclusion weights',
                gains=GAINS,quantization=meta,groups=groups,aggregates=by,comparisons=comparison,rank_correlations=correlations,
                estimator='raw pre-activation weight Frobenius SSE, isotropic input second moment. Continuous optimum uses unrounded up; all nine queries use physical BF16 up rounding.',
                model_sha256={str(p.relative_to(ROOT)):h for p,h in files.items()},source_sha256={str(p.relative_to(ROOT)):digest(p) for p in paths},
                reference_features_sha256=trials[0]['ref_features_sha256'],sampled_rows_sha256=digest(cache))
    atomic_write_text(OUT/'measurements.json',json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Finished', OUT, flush=True)


if __name__=='__main__':
    run()
