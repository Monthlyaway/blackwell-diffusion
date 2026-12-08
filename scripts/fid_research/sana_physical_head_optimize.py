"""Differentiate fresh SANA FID120 and round one geometry-constrained rank-one physical head."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from pixart_fid_cotangent import fid_cotangent
from pixart_terminal_cpu_scorer import cpu_features_and_vjp
from sana_physical_head_capture import (GUARDS,LOCAL,OUT,ImageEvaluator,atomic_save_png,cap,decoded_rgb_uint8,digest,
    gaussian_fid,geom,head_input,local,lock,marker,old,read,register,replay,replay_from_head,require,round_bf16,
    saved_head,state_files,store_result,tensor_sha)


def bank(rows):
    audit=read(OUT/'capture.json')
    archive=OUT/'stock_features.npz'
    require(audit['protocol']==digest(OUT/'protocol.json') and audit['features']==digest(archive) and
            audit['smoke']==digest(OUT/'smoke.json') and audit['rows']==[digest(marker(r)) for r in rows] and
            audit['pngs']==[digest(local(r,'stock_png')) for r in rows] and len(rows)==audit['n']==120,
            'Changed same-realization stock capture')
    with np.load(archive,allow_pickle=False) as f:
        require(f['ids'].tolist()==[r['id'] for r in rows],'Wrong stock order')
        x,y,cpu=f['generated'],f['reference'],f['cpu_png']
    score=gaussian_fid(x,y)
    require(abs(score-audit['fid'])<1e-7,'Wrong fresh stock FID')
    return audit,x,y,cpu


def grad_path(r):
    return LOCAL/'gradients'/(r['filename']+'.safetensors')


def grad_marker(r):
    return OUT/'gradients'/(r['filename']+'.json')


def backward(rows,spec):
    _,x,y,cpu=bank(rows)
    protocol=digest(OUT/'protocol.json')
    base,cot=fid_cotangent(x,y)
    require(abs(base-read(OUT/'capture.json')['fid'])<1e-7,'Wrong official gradient origin')
    cap.midpoint.prepare_device()
    vae=old.decoder()
    ev=ImageEvaluator(device='cpu',batch_size=1)
    cpu_head=saved_head()
    basis=geom.row_basis(cpu_head['weight'].double().numpy())
    head={k:v.to('cuda') for k,v in cpu_head.items()}
    for i,r in enumerate(rows):
        m=grad_marker(r);p=grad_path(r)
        origin=dict(protocol=protocol,id=r['id'],seed=r['seed'],row=digest(marker(r)),capture=digest(OUT/'capture.json'),
                    cotangent=old.word_hash(cot[i]),stock_feature=old.word_hash(x[i]),cpu_feature=old.word_hash(cpu[i]))
        if not m.exists():
            state,rec=state_files(r,'cuda',protocol)
            hidden=head_input(state,rec['hidden_stride'])
            branch=torch.nn.functional.linear(hidden,head['weight'],head['bias'])
            flow=geom.guided_head(branch).detach().requires_grad_()
            require(torch.equal(branch,state['branch_output']) and torch.equal(flow.detach(),state['velocity']),
                    'Different BF16 physical stock head replay')
            latent=replay(flow,state,spec)
            require(torch.equal(latent.detach(),state['stock_latent']),'Different terminal stock solver input')
            rgb=old.decoded(vae,latent)
            with Image.open(local(r,'stock_png')) as im:
                require(np.array_equal(np.asarray(im),decoded_rgb_uint8(rgb)[0]),'GPU replay changed ordinary stock RGB')
            ig,same=cpu_features_and_vjp(rgb.detach().cpu(),ev,torch.from_numpy(cot[i:i+1]).float(),
                                         torch.from_numpy(cpu[i:i+1]))
            require(same['cpu_gpu_feature_max_abs']<GUARDS['vjp_vs_cpu_abs'] and
                    same['cpu_gpu_feature_relative_l2']<GUARDS['vjp_vs_cpu_rel'],'Same-device image adjoint forward differs')
            adj,=torch.autograd.grad(rgb,flow,grad_outputs=ig.to(rgb))
            raw=geom.weight_vjp(adj,hidden)
            coords=geom.guided_hidden(hidden)@basis
            moment=coords.T@coords
            require(np.isfinite(raw).all() and np.isfinite(moment).all(),'Nonfinite physical head VJP')
            cap._save_tensors(p,dict(raw=torch.from_numpy(raw),sum_xx=torch.from_numpy(moment)))
            m.parent.mkdir(parents=True,exist_ok=True)
            store_result(m,dict(**origin,tensor=digest(p),tokens=len(coords),feature_check=same,
                                guided_grad_norm=float(adj.double().norm()),raw_weight_grad_norm=float(np.linalg.norm(raw))))
            del state,hidden,branch,flow,latent,rgb,adj,ig
        saved=read(m)
        require(all(saved[k]==v for k,v in origin.items()) and saved['tensor']==digest(p),'Stale physical head derivative')
        if (i+1)%20==0:
            print('Image FD weight VJP',i+1,'/',len(rows),flush=True)
    store_result(OUT/'backward.json',dict(capture=digest(OUT/'capture.json'),fid=base,rows=[digest(grad_marker(r)) for r in rows]))


def propose(rows,plan):
    audit=read(OUT/'backward.json')
    require(audit['capture']==digest(OUT/'capture.json') and audit['rows']==[digest(grad_marker(r)) for r in rows],
            'Incomplete fresh head derivatives')
    head=saved_head()
    w=head['weight'].double().numpy()
    basis=geom.row_basis(w)
    gradients=[np.zeros_like(w),np.zeros_like(w)]
    second=np.zeros((32,32));norms=[];tokens=0
    for i,r in enumerate(rows):
        rec=read(grad_marker(r));p=grad_path(r)
        require(rec['id']==r['id'] and digest(p)==rec['tensor'] and rec['tokens']==1024,'Changed gradient row')
        s=load_file(str(p),device='cpu')
        raw=s['raw'].numpy()
        gradients[plan['halves'][i]]+=raw
        second+=s['sum_xx'].numpy();tokens+=rec['tokens']
        norms.append(float(np.vdot(raw,raw)))
    full=gradients[0]+gradients[1];cov=second/tokens
    rad=plan['radius']['rms_velocity']
    delta,singular,eigenvalues=geom.proposal(full,basis,cov,rad)
    transform=delta@basis
    expected=float(np.sqrt(np.trace(transform@cov@transform.T)/32))
    require(abs(expected-rad)<1e-8 or not delta.any(),'Failed velocity-metric radius')
    root,_=geom.inverse_root(cov)
    whitened=[(g@basis)@root for g in gradients];wg=sum(whitened)
    stored=round_bf16(torch.from_numpy(w+delta))
    out=OUT/'candidate_head.safetensors'
    physical=dict(weight=stored,bias=head['bias'])
    if not out.exists():
        cap._save_tensors(out,physical)
    published=load_file(str(out))
    require(all(torch.equal(published[k],v) for k,v in physical.items()),'Different frozen rounded head')
    actual=published['weight'].double().numpy()-w
    record=dict(protocol=digest(OUT/'protocol.json'),capture=digest(OUT/'capture.json'),backward=digest(OUT/'backward.json'),
        candidate=digest(out),words=cap.head.word_ids(physical),stock_fid=audit['fid'],radius=rad,expected_rms=expected,
        rank1_linear_change=float(np.vdot(full,delta)),after_bf16_rounding_linear_change=float(np.vdot(full,actual)),
        predicted_half_changes=[float(np.vdot(g,delta)) for g in gradients],changed_weight_words=int((stored!=head['weight']).sum()),
        changed_bias_words=0,n_tokens=tokens,covariance_eigenvalues=eigenvalues.tolist(),numerical_rank=int(np.count_nonzero(
            eigenvalues>32*np.finfo(float).eps*eigenvalues[-1])),
        raw_gradient_spectrum=geom.spectrum(full),raw_half_spectra=[geom.spectrum(g) for g in gradients],
        raw_half_cosine=geom.cosine(*gradients),physical_raw_half_dot=float(np.vdot(*gradients)),
        projected_gradient_energy_fraction=float(np.square(full@basis).sum()/np.square(full).sum()) if full.any() else None,
        normalized_metric_spectrum=geom.spectrum(wg),normalized_metric_half_spectra=[geom.spectrum(g) for g in whitened],
        normalized_half_cosine=geom.cosine(*whitened),normalized_half_dot=float(np.vdot(*whitened)),
        cross_prompt_raw_inner_product_mean=float((np.vdot(full,full)-sum(norms))/(len(rows)*(len(rows)-1))),
        after_rounding_fraction_outside_basis=float(np.linalg.norm(actual-(actual@basis)@basis.T)/np.linalg.norm(actual))
            if np.linalg.norm(actual)>0 else 0.)
    store_result(OUT/'proposal.json',record)
    print('Sealed proposal',digest(OUT/'proposal.json'),'predicted change',record['after_bf16_rounding_linear_change'],flush=True)


def render(rows,spec):
    audit,x,y,_=bank(rows)
    proposal=read(OUT/'proposal.json')
    require(proposal['capture']==digest(OUT/'capture.json') and proposal['candidate']==digest(OUT/'candidate_head.safetensors')
            and proposal['backward']==digest(OUT/'backward.json') and proposal['protocol']==audit['protocol'],'Different proposal')
    cap.midpoint.prepare_device()
    vae=old.decoder()
    hw=load_file(str(OUT/'candidate_head.safetensors'),device='cuda')
    require(torch.equal(hw['bias'].cpu(),saved_head()['bias']),'Physical bias changed')
    paths=[];per_row=[]
    for r in rows:
        p=LOCAL/'candidate_png'/(r['filename']+'.png')
        m=OUT/'candidate_rows'/(r['filename']+'.json')
        source=dict(proposal=digest(OUT/'proposal.json'),stock=digest(marker(r)),id=r['id'],seed=r['seed'])
        if not m.exists():
            state,rec=state_files(r,'cuda',audit['protocol'])
            with torch.no_grad():
                z,_,v=replay_from_head(state,rec['hidden_stride'],hw,spec)
                diff=v-state['velocity']
                rgb=old.decoded(vae,z)
                p.parent.mkdir(parents=True,exist_ok=True)
                atomic_save_png(Image.fromarray(decoded_rgb_uint8(rgb)[0]),p)
            m.parent.mkdir(parents=True,exist_ok=True)
            store_result(m,dict(**source,image=digest(p),latent=tensor_sha(z),velocity_delta_mse=float(diff.double().square().mean())))
        info=read(m)
        require(all(info[k]==v for k,v in source.items()) and info['image']==digest(p),'Stale physical candidate render')
        paths.append(p);per_row.append(info['velocity_delta_mse'])
    fx,fy,fid=cap.score_paths(rows,paths)
    require(np.array_equal(y,fy) and abs(gaussian_fid(fx,fy)-fid)<1e-7,'Changed matched reference or FID')
    bankfile=OUT/'selection_features.npz'
    old.save_bank(bankfile,ids=np.asarray([r['id'] for r in rows]),stock=x,candidate=fx,reference=y)
    selected='candidate' if proposal['changed_weight_words'] and fid<audit['fid'] else 'stock'
    store_result(OUT/'selection.json',dict(protocol=audit['protocol'],proposal=digest(OUT/'proposal.json'),features=digest(bankfile),
        pngs=[digest(p) for p in paths],n=len(rows),realized_guided_rms=float(np.sqrt(np.mean(per_row))),
        scores=dict(stock=audit['fid'],candidate=fid),winner=selected))
    print('Physical FID120',audit['fid'],fid,selected,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('backward','propose','render','fit'))
    stage=cli.parse_args().stage
    with lock():
        rows,spec,plan=register()
        if stage in ('backward','fit'):
            backward(rows,spec)
        if stage in ('propose','fit'):
            propose(rows,plan)
        if stage in ('render','fit'):
            render(rows,spec)
