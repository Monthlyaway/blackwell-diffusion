"""Weight-only and activation-conditioned errors of official dev text FF outputs on real BF16 inputs."""
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from blackwell_quant.quantizer import nvfp4
from blackwell_quant.research import flux_dev
import flux_dev_packed_weight_audit as packed
import flux_dev_text_ff_inputs as capture
from search_fid_features import digest
from search_flux_gains import save


def decode(name, inds):
    with safe_open(str(flux_dev.NATIVE_FILE),framework='pt',device='cpu') as fp:
        index=packed.convert_flux_state_dict({k:k for k in fp.keys()})
        param=lambda key: fp.get_tensor(index[name+'.'+key])
        q, s = packed.packed_rows(param('qweight'), param('wscales'), inds)
        smooth=packed.packed_vector(param('smooth_factor'))
        if name+'.wtscale' not in index or name+'.wcscales' in index:
            raise ValueError('Expected the official scalar outer scale for these two layers')
        outer=param('wtscale').double()
        resid=(torch.tensor(packed.E2M1,dtype=torch.float64)[q.long()].reshape(*s.shape,16)
               *s.double()[:,:,None]*outer).flatten(1)
        up=packed.PACK.unpack_lowrank_weight(param('proj_up'),down=False)[inds]
        down=packed.PACK.unpack_lowrank_weight(param('proj_down'),down=True).double()
        bias=packed.packed_vector(param('bias'))[inds]
    folder=flux_dev.BASE/'transformer'
    index=capture.read(folder/'diffusion_pytorch_model.safetensors.index.json')['weight_map']
    key=name+'.weight'
    with safe_open(str(folder/index[key]),framework='pt',device='cpu') as fp:
        teacher=fp.get_tensor(key)[inds].double()
    key=name+'.bias'
    with safe_open(str(folder/index[key]),framework='pt',device='cpu') as fp:
        if not torch.equal(bias,fp.get_tensor(key)[inds]):
            raise ValueError('Projected bias differs')
    return teacher,resid,smooth,up,down


def assess(name,inds,inputs,expected):
    teacher,resid,smooth,up,down=decode(name,inds)
    w_raw=resid/smooth.double()+up.double()@down
    error=w_raw-teacher
    col_energy=error.square().sum(0)
    raw_ratio=(col_energy.sum()/teacher.square().sum()).sqrt().item()
    if not np.isclose(raw_ratio,expected,atol=1e-7,rtol=1e-8):
        raise ValueError('Isotropic estimate differs from the independent packed weight audit')
    worst=torch.zeros_like(smooth,dtype=torch.bool)
    worst[col_energy.argmax()]=True
    masks={'largest_raw_error_column':worst,'smooth_lt_1e-4':smooth<1e-4}
    def total(x):
        return x.double().square().sum().item()
    def share(x,m):
        return x[m].sum().item()/x.sum().item()
    stats={k:dict(columns=int(m.sum()),weight_error_share=share(col_energy,m)) for k,m in masks.items()}
    prompt=[]
    for x in inputs:
        energy=x.double().square().sum(0)
        activation={k:dict(energy_share=share(energy,m),nonzero=int(torch.count_nonzero(x[:,m])))
                    for k,m in masks.items()}
        xf=x.double()
        t=xf@teacher.T
        h=xf@down.T
        smooth_x=x/smooth
        # SM120 encodes E2M1 against the unrounded max/6 and stores the E4M3 microscale.
        # Keep the Q/DQ result in fp32 to preserve representable small values.
        xq=torch.cat([nvfp4(chunk.float(),outer='unit',round_scale_first=False) for chunk in smooth_x.split(64)])
        main=xq.double()@resid.T
        e=xf@error.T
        base=main + h.bfloat16().double()@up.double().T-t
        rounded={}
        for g in packed.GAINS:
            u=(up.float()*g).bfloat16().double()
            rounded[str(g)]=total(main+h.bfloat16().double()@u.T-t)
        prompt.append(dict(teacher_sse=total(t),weight_only_sse=total(e),qdq_sse=total(base),
                           diagonal_sse=(energy*col_energy).sum().item(),
                           isotropic_error_relative_l2=raw_ratio,channels=activation,qdq_gain_error_sse=rounded))
    den=sum(r['teacher_sse'] for r in prompt)
    gains={str(g):sum(r['qdq_gain_error_sse'][str(g)] for r in prompt)/den for g in packed.GAINS}
    return dict(sampled_rows=inds.tolist(),raw_weight_rel_l2=raw_ratio,groups=stats,per_prompt=prompt,
                activation_weight_only_rel_l2=(sum(r['weight_only_sse'] for r in prompt)/den)**.5,
                activation_qdq_rel_l2=(sum(r['qdq_sse'] for r in prompt)/den)**.5,
                simulated_relative_output_mse=gains,local_winner=float(min(gains,key=gains.get)))


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    features=capture.read(capture.OUT/'capture.json')
    tensors=[]
    for i,receipt in enumerate(features['rows']):
        path=capture.OUT/f'input_{i}.pt'
        if receipt['sha256']!=digest(path):
            raise ValueError('Capture file changed')
        tensors.append(torch.load(path,map_location='cpu',weights_only=True))
    old=capture.read(packed.OUT/'measurements.json')
    sampled=packed.OUT/'sampled_rows.npz'
    if (old['sampled_rows_sha256']!=digest(sampled)
            or old['model_sha256'][str(flux_dev.NATIVE_FILE.relative_to(capture.ROOT))]!=flux_dev.NATIVE_SHA256):
        raise ValueError('Local weight study changed')
    results={}
    with np.load(sampled,allow_pickle=False) as archive:
        for name in capture.LAYERS:
            i,g=next((i,g) for i,g in enumerate(old['groups']) if g['name']==name)
            ix=torch.from_numpy(archive['row'][archive['group']==i])
            results[name]=assess(name,ix,[v[name] for v in tensors],g['stats']['rel_frobenius'])
    out=dict(results=results,prompts=[r['id'] for r in features['rows']],token_count=features['tokens_per_layer'],
             sources={str(p.relative_to(capture.ROOT)):digest(p) for p in [capture.OUT/'capture.json',
                 packed.OUT/'measurements.json',sampled,Path(__file__),Path(packed.__file__),Path(capture.__file__)]},
             scope='First step of the dev 50-step schedule. Two teacher text FF modules, fixed BF16 teacher '
                   'inputs; CPU decoded packed weights and rank32 gains, CPU Q/DQ approximation; no GPU outputs compared.')
    save(capture.OUT/'errors.json',out,immutable=True)
    for name,v in results.items():
        print(name,'raw / on inputs / with QDQ:',v['raw_weight_rel_l2'],v['activation_weight_only_rel_l2'],
              v['activation_qdq_rel_l2'],'local gain',v['local_winner'])


if __name__=='__main__':
    main()
