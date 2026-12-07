"""Fit a physical SANA terminal head directly to image FD against a larger training distribution."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from pixart_fid_cotangent import fid_cotangent
import sana_physical_head_distribution as dist
import sana_physical_head_optimize as matched

cap, geom = matched.cap, matched.geom
read, digest, require, store = matched.read, matched.digest, matched.require, matched.store_result
OUT = dist.SANA / 'anchored_physical_head_v1'
CACHE = cap.ROOT / 'artifacts/calibration/sana_anchored_physical_head_v1'
ARMS = ('stock', 'matched', 'anchored')


def register():
    rows, spec, parent = matched.register()
    diagnostic = dist.OUT/'result.json'
    info = read(diagnostic)
    require(info['n']==len(rows)==120 and all(digest(cap.ROOT/key)==value for key,value in info['source_sha256'].items()),
            'Changed empirical gradient diagnostic or fitting rows')
    files = [OUT/'design.md', diagnostic, dist.HEAD/'stock_features.npz', dist.HEAD/'capture.json',
             dist.HEAD/'protocol.json', dist.HEAD/'selection.json', dist.HEAD/'selection_features.npz',
             dist.HEAD/'candidate_head.safetensors', Path(__file__), Path(matched.__file__), Path(dist.__file__),
             Path(geom.__file__), Path(matched.cpu_features_and_vjp.__code__.co_filename)]
    plan = dict(sources={str(p.resolve().relative_to(cap.ROOT)):digest(p) for p in files},
                background=400, fitted=120, reference=2500, comparison_order=list(ARMS),
                trust_radius=parent['radius']['rms_velocity'], parent_halves=parent['halves'])
    store(OUT/'protocol.json',plan)
    return rows, spec, plan


def per_image_gradient(row, spec, protocol, physical, basis, vae, encoder, feature_grad, cpu_feature):
    state, meta = matched.state_files(row, 'cuda', protocol)
    hidden = matched.head_input(state,meta['hidden_stride'])
    output = torch.nn.functional.linear(hidden, physical['weight'], physical['bias'])
    velocity = geom.guided_head(output).detach().requires_grad_()
    require(torch.equal(output,state['branch_output']) and torch.equal(velocity.detach(),state['velocity']),
            'Native physical stock head changed')
    latent = matched.replay(velocity,state,spec)
    require(torch.equal(latent.detach(),state['stock_latent']), 'Stock terminal latent changed')
    rgb = matched.old.decoded(vae,latent)
    with Image.open(matched.local(row,'stock_png')) as image:
        require(np.array_equal(np.asarray(image),matched.decoded_rgb_uint8(rgb)[0]), 'Different physical stock RGB')
    image_grad, checks = matched.cpu_features_and_vjp(rgb.detach().cpu(), encoder,
            torch.from_numpy(feature_grad[None]), torch.from_numpy(cpu_feature[None]))
    require(checks['cpu_gpu_feature_max_abs']<matched.GUARDS['vjp_vs_cpu_abs'] and
            checks['cpu_gpu_feature_relative_l2']<matched.GUARDS['vjp_vs_cpu_rel'], 'Changed same-device feature forward')
    adjoint, = torch.autograd.grad(rgb,velocity,grad_outputs=image_grad.to(rgb))
    coords = geom.guided_hidden(hidden) @ basis
    grad = adjoint.detach().double().cpu()[0].flatten(1).numpy() @ coords
    return grad, coords.T@coords


def fit(rows,spec,plan):
    audit, stock, _, cpu = matched.bank(rows)
    anchors, real = dist.reference_banks()
    base, cot = fid_cotangent(np.vstack((anchors,stock)),real)
    expected = read(dist.OUT/'result.json')['objectives']['large_real_and_stock']['stock']
    require(abs(base-expected)<1e-7, 'Different 520-image training FD')
    grad = np.ascontiguousarray(cot[-len(rows):],dtype=np.float32)
    cotfile = OUT/'feature_cotangents.npz'
    matched.old.save_bank(cotfile, ids=np.asarray([r['id'] for r in rows]),cot=grad)
    physical = matched.saved_head()
    w = physical['weight'].double().numpy()
    basis = geom.row_basis(w)
    cap.midpoint.prepare_device()
    vae = matched.old.decoder()
    encoder = matched.ImageEvaluator(device='cpu',batch_size=1)
    gpu_head = {k:v.to('cuda') for k,v in physical.items()}
    parts = [np.zeros((32,32)),np.zeros((32,32))]
    cov = np.zeros((32,32))
    binding = digest(OUT/'protocol.json')
    row_hashes = []
    for i,r in enumerate(rows):
        rowpath = OUT/'rows'/(r['filename']+'.json')
        origin = dict(protocol=binding, source_row=digest(matched.marker(r)), prompt=r['id'], seed=r['seed'],
                      cot=matched.old.word_hash(grad[i]), frozen_cpu_feature=matched.old.word_hash(cpu[i]))
        p = CACHE/'derivatives'/(r['filename']+'.safetensors')
        if not rowpath.is_file():
            part, moment = per_image_gradient(r,spec,audit['protocol'],gpu_head,basis,vae,encoder,grad[i],cpu[i])
            require(np.isfinite(part).all() and np.isfinite(moment).all(),'Nonfinite feature adjoint')
            cap._save_tensors(p,dict(gradient=torch.from_numpy(part),sum_xx=torch.from_numpy(moment)))
            store(rowpath,dict(**origin,tensors=digest(p)))
        receipt = read(rowpath)
        require(receipt==dict(**origin,tensors=digest(p)), 'Different gradient input or bytes')
        val = load_file(str(p))
        parts[plan['parent_halves'][i]] += val['gradient'].numpy()
        cov += val['sum_xx'].numpy()
        row_hashes.append(digest(rowpath))
        if (i+1)%20==0:
            print('Anchored image-FD derivatives',i+1,'/',len(rows),flush=True)
    cov /= len(rows)*1024
    # In this coordinate system the parameter is (delta W) B. Map back only after the rank-one solve.
    delta_coords, singular, _ = geom.proposal(sum(parts),np.eye(32),cov,plan['trust_radius'])
    updated = matched.round_bf16(torch.from_numpy(w + delta_coords@basis.T))
    weight_file = OUT/'candidate_head.safetensors'
    if not weight_file.exists():
        cap._save_tensors(weight_file,dict(weight=updated,bias=physical['bias']))
    stored = load_file(str(weight_file))
    require(torch.equal(stored['weight'],updated) and torch.equal(stored['bias'],physical['bias']), 'Different frozen physical head')
    whiten, _ = geom.inverse_root(cov)
    store(OUT/'proposal.json',dict(protocol=binding, candidate_sha256=digest(weight_file),
          cotangent_bank=digest(cotfile), rows=row_hashes, fd=base, changed_words=int((updated!=physical['weight']).sum()),
          spectrum=singular.tolist(), normalized_half_cosine=geom.cosine(parts[0]@whiten,parts[1]@whiten),
          predicted_delta=float(np.vdot(sum(parts),delta_coords)),
          head_words=cap.head.word_ids(stored)))


def select(rows,spec,*,replay):
    audit, stock, reference, _ = matched.bank(rows)
    protocol = digest(OUT/'protocol.json')
    proposal = read(OUT/'proposal.json')
    weight = OUT/'candidate_head.safetensors'
    require(proposal['protocol']==protocol and proposal['candidate_sha256']==digest(weight) and
            proposal['rows']==[digest(OUT/'rows'/(r['filename']+'.json')) for r in rows],'Different fitted head inputs')
    path = OUT/'features.npz'
    with np.load(dist.HEAD/'selection_features.npz',allow_pickle=False) as prior:
        require(prior['ids'].tolist()==[r['id'] for r in rows] and np.array_equal(prior['stock'],stock)
                and np.array_equal(prior['reference'],reference),'Different matched-head comparison')
        existing = prior['candidate']
    files = []
    hw = vae = None
    for r in rows:
        imagepath = CACHE/'images'/(r['filename']+'.png')
        rowpath = OUT/'renders'/(r['filename']+'.json')
        origin = dict(proposal=digest(OUT/'proposal.json'),id=r['id'],seed=r['seed'],stock=digest(matched.marker(r)))
        if not rowpath.exists():
            require(not replay, 'Missing selected image receipt')
            if hw is None:
                cap.midpoint.prepare_device()
                hw = load_file(str(weight),device='cuda')
                vae = matched.old.decoder()
            state, rec = matched.state_files(r,'cuda',audit['protocol'])
            with torch.no_grad():
                latent,_,_ = matched.replay_from_head(state,rec['hidden_stride'],hw,spec)
                rgb = matched.old.decoded(vae,latent)
                imagepath.parent.mkdir(parents=True,exist_ok=True)
                matched.atomic_save_png(Image.fromarray(matched.decoded_rgb_uint8(rgb)[0]),imagepath)
            store(rowpath,dict(**origin,image=digest(imagepath)))
        require(read(rowpath)==dict(**origin,image=digest(imagepath)), 'Changed candidate pixels')
        files.append(imagepath)
    if replay:
        with np.load(path,allow_pickle=False) as f:
            require(f['ids'].tolist()==[r['id'] for r in rows] and np.array_equal(stock,f['stock']) and
                    np.array_equal(existing,f['matched']) and np.array_equal(reference,f['reference']),'Changed scoring inputs')
            new = f['anchored']
    else:
        new, real, _ = cap.score_paths(rows,files)
        require(np.array_equal(real,reference),'Different paired reference features')
        matched.old.save_bank(path,ids=np.array([r['id'] for r in rows]),stock=stock,matched=existing,anchored=new,reference=reference)
    anchors, real = dist.reference_banks()
    scores = {arm:dict(fd520=matched.gaussian_fid(np.vstack((anchors,data)),real),
                       fid120=matched.gaussian_fid(data,reference)) for arm,data in zip(ARMS,(stock,existing,new),strict=True)}
    previous = read(dist.OUT/'result.json')['objectives']
    for arm, field in [('stock','stock'),('matched','candidate')]:
        require(abs(scores[arm]['fd520']-previous['large_real_and_stock'][field])<1e-7
                and abs(scores[arm]['fid120']-previous['matched'][field])<1e-7,'Historical objective did not reproduce')
    winner = min(ARMS,key=lambda arm:scores[arm]['fd520'])
    store(OUT/'selection.json',dict(protocol=protocol,proposal=digest(OUT/'proposal.json'),candidate_sha256=digest(weight),
          features=digest(path), pngs=[digest(p) for p in files],scores=scores,winner=winner,new_training_pngs=len(rows)))
    print(scores,winner,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','fit','select','verify'))
    stage = parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        rows, spec, plan = register()
        if stage=='fit':
            fit(rows,spec,plan)
        elif stage in ('select','verify'):
            if stage=='verify':
                require((OUT/'selection.json').is_file(),'Missing original selection')
            select(rows,spec,replay=stage=='verify')
            if stage=='verify':
                from atomic_metadata import atomic_write_text
                atomic_write_text(OUT/'selection.verified.sha256',digest(OUT/'selection.json')+'  '+str((OUT/'selection.json').relative_to(cap.ROOT))+'\n')
