"""Constrain a physical PixArt final-step FID update by local BF16 reconstruction at fixed native inputs."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
from tempfile import NamedTemporaryFile

from safetensors.torch import load_file, save_file
import torch
from torch.nn.functional import linear

from benchmark_frozen_runs import exclusive
from blackwell_quant.artifacts import load_state
from blackwell_quant.native import build_native
from blackwell_quant.research.deterministic_down import analytic_offsets, unpack_hidden
from blackwell_quant.runtime import ROOT
from pixart_teacher_error import ARCHIVE, LARGE, LAYER, OUT as PRIOR, PARENT, STATE, physical_weights
from pixart_last_step_fit import read, sha_tensor
from pixart_terminal_gradient import checked_checkpoint, digest, record, save_tensors
from pixart_terminal_up import pack_up

OUT = LARGE.parent/'terminal_reconstruction_ellipsoid_v1'
TRAIN = STATE.parent/'activations'/(LAYER+'.pt')
PACKED = STATE.parent/'teacher_error_native_inputs'
RIDGE = .05
PANELS = ('terminal_rows_eight_prompts','terminal_full_frame_one_prompt')


def require(test, msg):
    if not test:
        raise ValueError(msg)


def energy(delta, A):
    return ((delta@A)*delta).sum()


def solve(e, gram, g, ridge=RIDGE):
    """e and gram average over rows; g is the summed image-loss gradient in physical coordinates."""
    e,gram,g = e.double(),gram.double(),g.double()
    require(e.ndim==2 and e.shape==g.shape and gram.shape==(e.shape[1],e.shape[1]) and ridge>0 and
            all(torch.isfinite(x).all() for x in (e,gram,g)), 'Invalid local quadratic or FID gradient')
    eye = torch.eye(len(gram),dtype=gram.dtype,device=gram.device)
    lam = ridge*gram.trace()/len(gram)
    A = (gram+gram.T)*.5+lam*eye
    chol = torch.linalg.cholesky(A)
    center = -torch.cholesky_solve(e.T,chol).T
    natural = torch.cholesky_solve(g.T,chol).T
    radius2 = energy(center,A)
    grad2 = energy(natural,A)
    zero = torch.zeros_like(e)
    step = -natural*(radius2/grad2).sqrt() if grad2>0 else zero
    optimum = center+step if grad2>0 else zero
    opts = dict(original=zero,teacher_center=center,fid_only_radius=step,
                fid_only_matched_norm=step*(energy(optimum,A)/radius2).sqrt() if radius2>0 else zero,
                constrained_full=optimum,constrained_half=optimum/2)
    fact = dict(ridge=float(lam),radius_squared=float(radius2),fid_dual_norm_squared=float(grad2),
                eigenvalues=torch.linalg.eigvalsh(A).tolist(),
                theoretical_max_fid_decrease=float(-(g*center).sum()+(radius2*grad2).sqrt()))
    return opts,A,fact


def describe(delta,e,A,gradient):
    d = e.shape[0]
    return dict(predicted_fid_decrease=float(-(gradient*delta).sum()),
                regularized_mse_delta=float((2*(e*delta).sum()+energy(delta,A))/d),
                metric_squared_norm=float(energy(delta,A)))


def select(rows,baseline):
    """Only the native calibration panel and physical first-order objective choose the exported candidate."""
    eligible = [k for k in ('original','constrained_full','constrained_half')
                if rows[k]['train_mse']<=baseline and rows[k]['regularized_mse_delta']<=0 and rows[k]['predicted_fid_decrease']>=0]
    return max(eligible,key=lambda k:rows[k]['predicted_fid_decrease'])


def capture(path,offset):
    data = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    meta,info = data['metadata'],data['token_info']
    rows = read(ROOT/meta['manifest'])[offset:offset+8]
    require((meta['execution_kind'],meta['denoising_steps'],meta['offset'],meta['sample_count'])==('bf16',20,offset,8) and
            meta['prompts']==rows and meta['manifest_sha256']==digest(ROOT/meta['manifest']) and
            meta['runtime_sha256']['runtime.py']==digest(ROOT/'src/blackwell_quant/runtime.py') and info['calls']==160 and
            info['shapes']==[(2,4096,4608)] and data['x'].shape==(2080,4608) and data['x'].dtype==torch.bfloat16 and
            data['spatial_x'].shape==(8,4096,4608),'Unmatched BF16 PixArt activation archive')
    return data


def grad_sum(base):
    rows = read(PARENT/'fit_manifest.json')
    require(len(rows)==len({r['id'] for r in rows})==400,'Changed image objective population')
    proof = digest(LARGE/'design.json')
    grad = torch.zeros_like(base,dtype=torch.float64)
    hashes = []
    for row in rows:
        file = LARGE/'gradients'/(row['filename']+'.pt')
        item = checked_checkpoint(file,dict(run=proof,id=row['id'],original_up_sha256=sha_tensor(base)))
        part = item['gradient']
        require(part.shape==base.shape and part.dtype==torch.float32 and torch.isfinite(part).all() and
                item['audit']['capture_up_exact'] and item['audit']['logical_rows']==8192,
                'Invalid FID contribution or matched native capture')
        grad += part.double()
        hashes.append(digest(file))
    return grad,hashes


def prepare():
    train,hold = capture(TRAIN,0),capture(ARCHIVE,8)
    require(torch.equal(train['weight'],hold['weight']) and torch.equal(train['bias'],hold['bias']) and
            not {p['id'] for p in train['metadata']['prompts']}&{p['id'] for p in hold['metadata']['prompts']},
            'Training and holdout share prompts or use different teachers')
    base_rows=hold['x'].reshape(8,20,13,4608)[:,-1].reshape(-1,4608)
    full=hold['spatial_x'][-2:].reshape(-1,4608)
    require(torch.equal(full[torch.linspace(0,len(full)-1,13).long()],base_rows[-13:]), 'Wrong terminal frame')
    old = read(PRIOR/'fid_updates.json')
    arms,signatures=physical_weights(False)
    require(old['archive_sha256']==digest(ARCHIVE) and old['state_sha256']==digest(STATE/(LAYER+'.pt')) and old['weights']==signatures,
            'Changed frozen comparison weights or held-out reconstruction results')
    source = read(LARGE/'design.json')['design']
    require(sha_tensor(arms['original'])==source['original_up_sha256'],'Mismatch in original logical up')
    g,hashes = grad_sum(arms['original'])
    pinned = {name:digest(PACKED/(name+'.pt')) for name in PANELS}
    require(all(old['panels'][k]['packed_input_sha256']==v for k,v in pinned.items()),'Previous terminal packed input changed')
    spec=dict(model='PixArt-Sigma',layer=LAYER,design_sha256=digest(LARGE/'design.json'),prior_sha256=digest(PRIOR/'fid_updates.json'),
        state_sha256=old['state_sha256'],train_archive_sha256=digest(TRAIN),holdout_archive_sha256=old['archive_sha256'],
        train_prompt_ids=[p['id'] for p in train['metadata']['prompts']],holdout_prompt_ids=[p['id'] for p in hold['metadata']['prompts']],
        train='8 BF16 QDiff prompts at offset 0, 20 calls per prompt, 13 uniformly sampled tokens across the two CFG branches per call. 2080 rows, equally weighted.',
        holdout='8 separate QDiff prompts at offset 8. 104 terminal rows across prompts; full 8192-token terminal frame from the last of the same 8, including its 13 sampled rows.',
        heldout_packed_sha256=pinned,existing_selection_sha256=signatures,fit_manifest_sha256=digest(PARENT/'fit_manifest.json'),
        fid_gradient_sha256=sha_tensor(g),gradient_source_hashes=hashes,original_up_sha256=sha_tensor(arms['original']),
        parameterization='D is 1152 output channels by 32 logical rank coordinates, added to the original BF16 up in its original Nunchaku basis. '
            'Use the existing down projection and unit native LoRA scales; undo accumulator tile permutation, round hidden to BF16 before the up MMA. No rotations, rebalancing, centering or bias changes.',
        objective='g = sum of 400 saved physical per-prompt VJP contributions to the standalone FID of 400 generated images against 2500 real images. '
            'No extra division by prompt count. Predicted improvement is -sum(g*D), in first-order FID units.',
        local='e=(Ynative-Ybf16)^T H/n, G=H^T H/n, A=G+0.05 tr(G)/32 I. '
            'Divide [2<e,D>+tr(D A D^T)] by 1152 for per-output mean MSE units. '
            'Frozen BF16 targets use F.linear on the unquantized archived X. Quantized residual and original hidden stay fixed per panel.',
        formula='Center C=-e A^-1. Boundary minimizer of <g,D> is C-sqrt(tr(C A C^T)/<g,g A^-1>)*g A^-1. '
            'Rounding to physical BF16 can move the minimizer outside the predicted boundary.',
        candidates='Original, teacher-only C, FID-only descent at the centered ellipsoid radius and matched to ||D*||_A, D*, 0.5 D*, '
            'previous matched plain and shrunken winners, validation-selected small step, large-real shrinkage. Exact native MSE for all.',
        decision='Among zero, full and half physical updates with non-increasing exact training MSE and nonpositive regularized predicted MSE change, '
            'maximize nonnegative predicted FID improvement. Freeze this weight before evaluating the held-out native outputs. Exact ties use listed order. '
            'Compare on both fixed holdouts with no further selection; image FID is not measured here.',
        registration_history=dict(initial_sha256=digest(OUT/'initial_protocol.json'),amendment='Before any new native fit, ensure a zero-update artifact is writable by detaching shared tensor storage.') if (OUT/'initial_protocol.json').exists() else None,
        implementation={p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name('pixart_teacher_error.py'),Path(__file__).with_name('pixart_terminal_up.py'),
            ROOT/'src/blackwell_quant/native.py',ROOT/'src/blackwell_quant/research/deterministic_down.py')})
    marker=OUT/'protocol.json'
    if marker.exists():
        require(read(marker)['design']==spec,'Ellipsoid diagnostic inputs changed')
    else:
        require(not (OUT/'training.json').exists() and not (OUT/'diagnostic.json').exists(),'Register before fitting candidates')
        record(marker,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=spec),immutable=True)
    return train,hold,base_rows,full,arms,g,spec


def packed_panel(name,x,spec,native):
    fitting=name=='fit_all_steps'
    archive=spec['train_archive_sha256'] if fitting else spec['holdout_archive_sha256']
    identity=dict(archive_sha256=archive,state_sha256=spec['state_sha256'],input_sha256=sha_tensor(x),
                  torch_version=str(torch.__version__),native_runtime_sha256=digest(ROOT/'src/blackwell_quant/native.py'))
    path=PACKED/(('ellipsoid_'+name if fitting else name)+'.pt')
    if fitting and not path.exists():
        q,s,h=native.quantize(x.contiguous().cuda())
        save_tensors(path,dict(**identity,qact=q.cpu(),ascales=s.cpu(),hidden=h.cpu()))
    realized=checked_checkpoint(path,identity)
    sha=digest(path)
    require(fitting or sha==spec['heldout_packed_sha256'][name],'Heldout packed tensors changed')
    q,s,h=(realized[k].cuda() for k in ('qact','ascales','hidden'))
    hidden=unpack_hidden(realized['hidden'],analytic_offsets())[:len(x)].bfloat16().double()
    return (q,s,h),hidden,sha


def save_weight(path,base,up):
    tensors=dict(original_up=base,logical_up=up.clone())
    if path.exists():
        stored=load_file(str(path))
        require(set(stored)==set(tensors) and all(torch.equal(v,stored[k]) for k,v in tensors.items()),'Frozen physical artifact changed')
        return
    with NamedTemporaryFile(dir=path.parent,delete=False) as scratch:
        tmp=Path(scratch.name)
    try:
        save_file(tensors,str(tmp))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@torch.no_grad()
def run(data):
    exclusive()
    require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name(),'Requires native RTX 5090')
    train,hold,terminal,full,arms,g,spec=data
    base=arms['original']
    st=load_state(STATE/(LAYER+'.pt'))
    fields=('residual','down','up','smooth','permutation','scales','global_scale')
    params={k:(v.cuda() if isinstance(v,torch.Tensor) else v) for k in fields if (v:=st.get(k)) is not None}
    native=build_native(**params,bias=train['bias'].cuda(),outer='unit').native
    require(torch.equal(pack_up(base).to(native.proj_up),native.proj_up),'Wrong native up at baseline')
    teacher_w,teacher_b=train['weight'].cuda(),train['bias'].cuda()
    def target(x):
        return linear(x.contiguous().cuda(),teacher_w,teacher_b)
    def error(t,packed,w):
        native.proj_up.copy_(pack_up(w))
        out=torch.empty_like(t)
        native.forward_quant(*packed,output=out)
        return (out.float()-t.float()).cpu().double()
    packed,h,pack_hash=packed_panel('fit_all_steps',train['x'],spec,native)
    t=target(train['x'])
    residual=error(t,packed,base)
    n=len(h)
    e=residual.T@h/n
    gram=h.T@h/n
    deltas,A,geometry=solve(e,gram,g)
    physical={k:(base.double()+v).bfloat16().contiguous() for k,v in deltas.items()}
    physical.update(arms)
    fit={}
    for name,w in physical.items():
        effective=w.double()-base.double()
        err=residual if name=='original' else error(t,packed,w)
        unregularized=(2*(e*effective).sum()+energy(effective,gram))/len(base)
        fit[name]=dict(**describe(effective,e,A,g),train_mse=float(err.square().mean()),
            predicted_unregularized_mse_delta=float(unregularized),logical_up_sha256=sha_tensor(w))
    choice=select(fit,fit['original']['train_mse'])
    selected=OUT/'frozen_up.safetensors'
    # Keep the analytic full and half arms available for a future line search, even if the baseline wins the conservative gate.
    for name in ('constrained_full','constrained_half','teacher_center'):
        save_weight(OUT/(name+'.safetensors'),base,physical[name])
    save_weight(selected,base,physical[choice])
    registration=digest(OUT/'protocol.json')
    record(OUT/'training.json',dict(protocol_sha256=registration,packed_input_sha256=pack_hash,rows=n,
        e_sha256=sha_tensor(e),A_sha256=sha_tensor(A),g_sha256=sha_tensor(g),geometry=geometry,
        before_rounding={k:describe(d,e,A,g) for k,d in deltas.items()},physical=fit,selected=choice,
        selected_artifact_sha256=digest(selected)),immutable=True)
    prior=read(PRIOR/'fid_updates.json')['panels']
    panels={}
    for name,x in zip(PANELS,(terminal,full),strict=True):
        pp,_,ph=packed_panel(name,x,spec,native)
        t=target(x)
        table={}
        for role,w in physical.items():
            err=error(t,pp,w)
            mse=float(err.square().mean())
            if role in arms:
                require(abs(mse-prior[name]['weights'][role]['mse'])<1e-9,'Historical native MSE did not reproduce')
            table[role]=dict(mse=mse,relative_l2=float(err.norm()/t.double().cpu().norm()),physical_up_sha256=sha_tensor(w),
                             predicted_training_fid_decrease=fit[role]['predicted_fid_decrease'])
        panels[name]=dict(rows=len(x),packed_input_sha256=ph,weights=table)
    record(OUT/'diagnostic.json',dict(protocol_sha256=registration,training_sha256=digest(OUT/'training.json'),
        selected=choice,selected_up_sha256=sha_tensor(physical[choice]),checkpoint_sha256=digest(selected),panels=panels,
        measured_image_fid=False),immutable=True)
    print('Selected on calibration only',choice,fit[choice],'holdout MSE',{k:v['weights'][choice]['mse'] for k,v in panels.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare',action='store_true')
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(4)
        data=prepare()
        if args.prepare:
            print('Registered',OUT/'protocol.json',flush=True)
        else:
            run(data)
