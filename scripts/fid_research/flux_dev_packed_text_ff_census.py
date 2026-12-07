"""Census every element of FLUX.1-dev's 19 double-stream text FF down projections."""
from collections import Counter
from contextlib import ExitStack
from importlib.metadata import version
import inspect
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy.stats import kendalltau, spearmanr
import torch

import flux_dev_packed_weight_audit as audit
from atomic_metadata import atomic_write_text
from search_fid_features import digest

OUT = audit.OUT


def full_group(name, native, teacher, weight_map, index):
    def tensor(key):
        return native.get_tensor(index[name+'.'+key])
    q, micro = tensor('qweight'),tensor('wscales')
    n, k = q.shape[0], 2*q.shape[1]
    layer = teacher[weight_map[name+'.weight']].get_tensor(name+'.weight')
    bias = teacher[weight_map[name+'.bias']].get_tensor(name+'.bias')
    audit.require(layer.shape==(3072,12288)==(n,k) and layer.dtype==torch.bfloat16 and
                  torch.equal(bias,audit.packed_vector(tensor('bias'))) and name+'.wcscales' not in index,
                  'Text FF target shape, bias or scale changed')
    smooth = audit.packed_vector(tensor('smooth_factor')).double()
    audit.require(torch.equal(smooth, audit.packed_vector(tensor('smooth_factor_orig')).double()), 'Different physical smoothing')
    outer=tensor('wtscale').item()
    up=audit.PACK.unpack_lowrank_weight(tensor('proj_up'),down=False)
    down=audit.PACK.unpack_lowrank_weight(tensor('proj_down'),down=True).double()
    gram=down@down.T
    energy=torch.zeros((4,k),dtype=torch.float64)
    cross=0.;quadratic=0.;ratio_dot=0.
    moves=torch.zeros(len(audit.GAINS),dtype=torch.float64)
    decoded_lut=torch.tensor(audit.E2M1,dtype=torch.float64)
    for start in range(0,n,128):
        rows=torch.arange(start,start+128)
        # Decode the contiguous physical output tile by the independent dense unpackers.
        # Treat contiguous E4M3 bytes as [input-block,128] only within this 128-output tile.
        packed=q.view(n//128,128,k//2)[start//128]
        scales=micro.view(torch.uint8).view(n//128,k//16,128)[start//128].view(torch.float8_e4m3fn)
        codes=audit.unpack_weight(packed).double()
        scales=audit.unpack_scales(scales).double()
        a,b=audit.packed_rows(q,micro,rows[[0,63,127]])
        audit.require(torch.equal(decoded_lut[a.long()],codes[[0,63,127]]) and torch.equal(b.double(),scales[[0,63,127]]),
                      'Full-width dense and sparse tile disagree')
        raw=(codes.view(128,k//16,16)*scales[:,:,None]).reshape(128,k)*outer/smooth
        unit=up[rows].double()
        branch=unit@down
        actual=layer[start:start+128].double()
        error=raw+branch-actual
        for j,t in enumerate((error,raw,branch,actual)):
            energy[j]+=t.square().sum(0)
        dot=error@down.T
        cross+=float((error*branch).sum());quadratic+=float(branch.square().sum())
        ratio_dot+=float(((raw+branch)*actual).sum())
        for j,gain in enumerate(audit.GAINS):
            du=(up[rows].float()*gain).bfloat16().double()-unit
            moves[j]+=(2*dot*du+(du@gram)*du).sum()
    err,raw,low,truth=energy
    order=torch.argsort(err,descending=True)
    total=float(err.sum())
    up_name=name.replace('.net.2','.net.0.proj')
    pred=teacher[weight_map[up_name+'.weight']].get_tensor(up_name+'.weight')
    pred_bias=teacher[weight_map[up_name+'.bias']].get_tensor(up_name+'.bias')
    def top_channel(j):
        i=int(j)
        return dict(input_channel=i,smooth=float(smooth[i]),error_fraction=float(err[i]/total),
                    raw_residual_rms=float((raw[i]/n).sqrt()),rank32_rms=float((low[i]/n).sqrt()),
                    teacher_rms=float((truth[i]/n).sqrt()),previous_fc1_bf16_weight_l2=float(pred[i].double().norm()),
                    previous_fc1_bf16_bias=float(pred_bias[i]))
    return dict(name=name,shape=[n,k],all_full_rows=n,bias_roundtrip_equal=True,smooth_min=float(smooth.min()),smooth_max=float(smooth.max()),
                scalar_outer_scale=outer,error_sse=total,teacher_sse=float(truth.sum()),branch_sse=quadratic,error_dot_branch=cross,
                relative_frobenius=float((err.sum()/truth.sum()).sqrt()),
                cosine=float(ratio_dot/(truth.sum()*(err.sum()-truth.sum()+2*ratio_dot)).sqrt()),
                rounded_delta_sse=moves.tolist(),continuous_optimum=1-cross/quadratic,
                columns_smooth_lt_1e_4=int((smooth<1e-4).sum()),sse_share_smooth_lt_1e_4=float(err[smooth<1e-4].sum()/total),
                top_channels=[top_channel(i) for i in order[:5]])


def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    report=audit.read(OUT/'measurements.json')
    keep=np.load(OUT/'sampled_rows.npz',allow_pickle=False)
    audit.require(digest(OUT/'sampled_rows.npz')==report['sampled_rows_sha256'] and
                  digest(Path(audit.__file__))==report['source_sha256'][str(Path(audit.__file__).relative_to(audit.ROOT))],
                  'Original diagnostic inputs do not match')
    for rel,h in report['model_sha256'].items():
        audit.require(digest(audit.ROOT/rel)==h,'Different model '+rel)
    folder=audit.MODELS/'flux_dev/transformer'
    weight_map=audit.read(folder/'diffusion_pytorch_model.safetensors.index.json')['weight_map']
    checkpoint=next((audit.MODELS/'flux_dev_native').glob('*.safetensors'))
    targets=[g for g in report['groups'] if g['name'].endswith('.ff_context.net.2')]
    audit.require(len(targets)==19,'Missing double-stream text groups')
    census=[]
    with ExitStack() as stack:
        native=stack.enter_context(safe_open(str(checkpoint),framework='pt',device='cpu'))
        idx=audit.convert_flux_state_dict({k:k for k in native.keys()})
        shards={key:stack.enter_context(safe_open(str(folder/key),framework='pt',device='cpu')) for key in set(weight_map.values())}
        controls = {}
        for key in sorted(set(native.keys()) & set(weight_map)):
            if not key.endswith('.weight'):
                continue
            w=native.get_tensor(key)
            v=shards[weight_map[key]].get_tensor(key)
            controls[key]=dict(shape=list(w.shape),dtype=str(w.dtype),exact=torch.equal(w,v))
        audit.require(len(controls)==10 and all(c['exact'] for c in controls.values()),
                      'Original dev teacher and official dev checkpoint differ at untargeted weights')
        for g in targets:
            result=full_group(g['name'],native,shards,weight_map,idx)
            census.append(result)
            print(result['name'],result['relative_frobenius'],result['top_channels'][0],flush=True)
    roles=np.array([g['name'] for g in report['groups']])[keep['group']]
    subset=~np.isin(roles,[r['name'] for r in census])
    att=np.isin(keep['part'],['q','k','v','attn_out'])
    ffs=audit.aggregate(keep,subset & ~att)
    ats=audit.aggregate(keep,att)
    cef=sum(np.array(c['rounded_delta_sse']) for c in census)
    selections=[]
    for r in report['comparisons']:
        a,f=r['gains']
        excluded=ats['rounded_delta_sse'][audit.GAINS.index(a)]+ffs['rounded_delta_sse'][audit.GAINS.index(f)]
        combined=excluded+cef[audit.GAINS.index(f)]
        selections.append(dict(gains=r['gains'],fid128=r['fid128'],delta_fid128=r['delta_fid128'],
                               delta_mse_all=combined/report['aggregates']['all']['parameters'],
                               delta_mse_excl_text_ff_down=excluded/(ats['parameters']+ffs['parameters'])))
    def correlation(k,rows):
        x=[r[k] for r in rows];y=[r['fid128'] for r in rows]
        return dict(n=len(x),spearman=float(spearmanr(x,y).statistic),kendall=float(kendalltau(x,y).statistic))
    ranks={scope:{name:correlation(k,v) for name,v in [('all',selections),('nonunit',selections[1:]),
                   ('attention_nonunit',[r for r in selections if r['gains'][0]!=1]),
                   ('feedforward_nonunit',[r for r in selections if r['gains'][1]!=1])]}
           for scope,k in [('all','delta_mse_all'),('excl_text_ff_down','delta_mse_excl_text_ff_down')]}
    outliers=sorted(census,key=lambda c:-c['error_sse'])
    Bt=ats['error_sse']+ffs['error_sse']+sum(c['error_sse'] for c in census)
    Tt=ats['teacher_sse']+ffs['teacher_sse']+sum(c['teacher_sse'] for c in census)
    # Record the installed wheel files actually resolving the official loader and fused FF calls.
    inst=Path(inspect.getfile(audit.convert_flux_state_dict)).parents[2]
    paths=[inst/rel for rel in ('models/transformers/transformer_flux_v2.py','models/transformers/utils.py','models/linear.py',
                                'models/attention.py','ops/fused.py','ops/quantize.py','ops/gemm.py')]
    paths.extend(inst.glob('_C*.so'))
    # These three source hashes were independently fetched from upstream release v1.0.2.
    tag_kernel={'gemm_w4a4.cuh':'74ea0faebb3da3ad3e57cdf42f32a12cd45b38513d362ebde398eed9796512ce',
                'gemm_w4a4_launch_impl.cuh':'4d2c4413cba20eac3ae7157aa29dbfcd9491f809df6b9bc718a0cecc6fb94334',
                'gemm_base.cuh':'701003851bbdaefd0dde2a75695258bdd0aee7fa345da79f545d64ffa492adcc'}
    for name,h in tag_kernel.items():
        audit.require(digest(audit.ROOT/'vendor/nunchaku/src/kernels/zgemm'/name)==h, 'Wrong tagged kernel '+name)
    def ranking_groups():
        exact={c['name']:c for c in census}
        return Counter(str(audit.GAINS[np.argmin(exact[g['name']]['rounded_delta_sse'])]) if g['name'] in exact else
                       str(g['stats']['rounded_best_gain']) for g in report['groups'])
    def optimum(mask,include_census):
        w=keep['expansion'][mask]
        cross=w@keep['error_dot_branch'][mask]
        energy=w@keep['branch_sq'][mask]
        if include_census:
            cross+=sum(c['error_dot_branch'] for c in census)
            energy+=sum(c['branch_sse'] for c in census)
        return float(1-cross/energy)
    output=dict(nunchaku=version('nunchaku'),code_sha256=digest(Path(__file__)),
                tagged_kernel_commit='c01772562ab103d4958349250df626696d763d89',tagged_kernel_sha256=tag_kernel,
                unquantized_teacher_controls=controls,rounded_group_best_counts=ranking_groups(),
                continuous_optimum=dict(attention=optimum(att,False),feedforward=optimum(subset & ~att,True),
                                        all=optimum(subset,True)),

                installed_sha256={str(p.relative_to(audit.ROOT)):digest(p) for p in paths},
                sample_report_sha256=digest(OUT/'measurements.json'),census=census,
                total_elements_censused=sum(c['shape'][0]*c['shape'][1] for c in census),all_rel_frobenius=(Bt/Tt)**.5,
                excluded_rel_frobenius=((ats['error_sse']+ffs['error_sse'])/(ats['teacher_sse']+ffs['teacher_sse']))**.5,
                largest_group=outliers[0]['name'],largest_group_sse_share=outliers[0]['error_sse']/Bt,
                top5_group_sse_share=sum(c['error_sse'] for c in outliers[:5])/Bt,
                correlations=ranks,comparisons=selections,other_ff_stats=ffs)
    atomic_write_text(OUT/'text_ff_census.json',json.dumps(output,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()
