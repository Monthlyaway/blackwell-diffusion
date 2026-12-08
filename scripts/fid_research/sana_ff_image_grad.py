"""Fit a single physical FF-UP direction to SANA's actual stock image FID120."""
import argparse
import fcntl
import os
from pathlib import Path
import sys
from types import SimpleNamespace

if __name__=='__main__' and sys.argv[1:2]!=['backward']:
    os.environ['CUDA_VISIBLE_DEVICES']=''

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from blackwell_quant.evaluation import ImageEvaluator
import sana_ff_image_cuda_vjp as exact
import sana_ff_image_math as math
import sana_ff_image_physics as physics
import sana_ff_up_isolated as isolated
from sana_ff_up_fid import cap, geometry as geo, probe, read, require, digest, store_result
import sana_ff_up_fid as prior
from sana_public_channel_scale_pack import save_exact

ROOT = cap.ROOT
OUT = ROOT/'results/sana/ff_up_image_gradient_v1'
DATA = ROOT/'artifacts/calibration/sana_ff_up_image_gradient_v1'
DESIGN = '2d5d3d941fc754829d3828c711713a4d8561e8b2fa24ec63401fc269d33f2d57'
SEL = '55604d0618ba46b7f6c71beec194dfe29297b996d242aa2b454d81d4bca9bdde'
GAINS = dict(stock=0.,half=.5,full=1.)


def rel(p):
    return str(p.resolve().relative_to(ROOT))


def register():
    rows = read(cap.OUT/'train120.json')
    spec = read(cap.OUT/'capture_protocol.json')
    plan0 = read(prior.OUT/'protocol.json')
    sel = read(prior.OUT/'selection.json')
    recovered = read(prior.OUT/'isolated_capture120.json')
    require(digest(OUT/'design.md')==DESIGN and digest(prior.OUT/'protocol.json')==isolated.PROTOCOL and
            digest(prior.OUT/'selection.json')==SEL and sel['protocol']==isolated.PROTOCOL and
            all(digest(ROOT/p)==h for p,h in plan0['source'].items()),'Different native FF fit or design')
    require(digest(cap.OUT/'train120.json')==spec['panel_sha256']==recovered['manifest'] and
            len(rows)==len(set(r['id'] for r in rows))==120 and recovered['ordered_ids']==[r['id'] for r in rows]
            and recovered['source']==digest(Path(isolated.__file__)) and recovered['smoke']==digest(prior.OUT/'smoke.json')
            and all(d==0 for group in spec['exclusions'].values() for d in group.values()),
            'Unexpected training cohort, capture implementation or overlap')
    require(sel['features']==digest(prior.OUT/'selection_features.npz') and
            cap.head.stock.release_identity()==plan0['actual_native_release'] and cap.head.fit.cap.repeat.wheel()==plan0['wheel'],
            'Changed native checkpoint, wheel or original FID matrix')
    sources = [Path(__file__),Path(math.__file__),Path(physics.__file__),Path(exact.__file__),Path(prior.__file__),Path(probe.__file__),
               Path(geo.__file__),Path(isolated.__file__),Path(physics.analytic_offsets.__code__.co_filename),
               Path(physics.cpu_features_and_vjp.__code__.co_filename),Path(physics.decoded_rgb_uint8.__code__.co_filename),
               Path(physics.old.decoded.__code__.co_filename),Path(probe.replay.__code__.co_filename),
               Path(__file__).with_name('pixart_fid_cotangent.py'),Path(__file__).with_name('verify_deployment_table.py'),
               ROOT/'src/blackwell_quant/evaluation.py',ROOT/'vendor/nunchaku/src/kernels/zgemm/lora.cuh',
               ROOT/'vendor/deepcompressor/deepcompressor/backend/nunchaku/utils.py']
    plan = dict(design=DESIGN,parent=isolated.PROTOCOL,selection=SEL,manifest=spec['panel_sha256'],
        original_features=sel['features'],original_scores=sel['scores'],isolated=digest(prior.OUT/'isolated_capture120.json'),
        mode=recovered['mode'],native_checkpoint=plan0['actual_native_release'],wheel=plan0['wheel'],key=prior.KEY,
        train_n=120,physical_shape=[geo.PAD,geo.RANK],logical_shape=[geo.N,geo.RANK],gains=GAINS,
        receiver_revision=digest(OUT/'initial_preflight/diagnosis.json'),
        failed_cpu_guard='Preserve abs <1e-3 and rel <2e-4. Route violations to original CUDA batch with strict same-device checks.',
        ridge=1e-4,random_probe_seed=34719,native_cosine_min=.80,adjoint_probe_cosine_min=.75,
        source={rel(p):digest(p) for p in sources},scorer=spec['scorer'])
    cap.freeze(OUT/'protocol.json',plan)
    return rows,spec,plan


def source_bank(rows):
    with np.load(prior.OUT/'selection_features.npz',allow_pickle=False) as f:
        require(f['ids'].tolist()==[r['id'] for r in rows], 'Wrong original FID120 order')
        arrays = f['stock'],f['reference']
    require(all(a.shape==(len(rows),2048) and a.dtype==np.float32 and np.isfinite(a).all() for a in arrays),
            'Invalid FID120 matrix')
    return arrays


def preflight(rows,spec,plan,*,replay=False):
    x,y = source_bank(rows)
    base,cot,checks = math.cotangents(x,y)
    require(abs(base-plan['original_scores']['stock'])<1e-7, 'FID does not reproduce original stock PNG bank')
    rec = read(prior.OUT/'isolated_capture120.json')
    records = isolated.inventory(rows,plan['mode'])
    require(rec['ordered_capture_sha256']==records and rec==isolated.capture_receipt(rows,plan['mode'],records)
            and spec['references_sha256']==[digest(Path(r['reference_image'])) for r in rows],
            'Changed stored FF states, stock images or real references')
    paths = [prior.paths(r)[1] for r in rows]
    pngs = [digest(p) for p in paths]
    require(read(prior.OUT/'selection.json')['pngs']['stock']==pngs,'Captured stock PNGs belong to a different FID matrix')
    archive,receipt = OUT/'stock_preflight.npz',OUT/'preflight.json'
    if receipt.is_file():
        require(archive.is_file() and digest(archive)==read(receipt)['archive'],'Missing or changed signed preflight bank')
        with np.load(archive,allow_pickle=False) as f:
            require(f['ids'].tolist()==rec['ordered_ids'] and np.allclose(cot,f['cotangent'],rtol=1e-10,atol=1e-12),'Wrong FID cotangents')
            cpu,cot = f['cpu_features'],f['cotangent']
    else:
        require(not replay and not receipt.exists(),'Missing signed preflight bank')
        ev = ImageEvaluator(device='cpu',batch_size=1)
        with torch.jit.optimized_execution(False):
            cpu = ev.fid_features(paths)
        prior.opt.save_bank(archive,ids=np.asarray(rec['ordered_ids']),cpu_features=cpu,cotangent=cot)
    diff = cpu.astype(float)-x
    maxima = np.max(np.abs(diff),axis=1)
    rels = np.linalg.norm(diff,axis=1)/np.linalg.norm(x,axis=1)
    require(cpu.dtype==np.float32 and cpu.shape==x.shape and np.isfinite(diff).all()
            and np.isfinite(rels).all(),'Invalid CPU clean preflight features')
    fallback = np.where((maxima>=1e-3)|(rels>=2e-4))[0].tolist()
    evidence = dict(protocol=digest(OUT/'protocol.json'),archive=digest(archive),source=plan['original_features'],
                    stock_fid=base,required_cuda_vjp_indices=fallback,dual_gram_checks=checks,stock_pngs=cap.objhash(pngs),captures=cap.objhash(records),
                    cpu_png_vs_official_max_abs=maxima.tolist(),cpu_png_vs_official_relative_l2=rels.tolist())
    require(not replay or receipt.is_file(),'Missing preflight completion')
    store_result(receipt,evidence)
    return x,cpu,cot


def row_files(row):
    return DATA/'moments'/(row['filename']+'.safetensors'),OUT/'rows'/(row['filename']+'.json')


def origin(row,pre,cot):
    return dict(preflight=pre,source=digest(prior.paths(row)[2]),id=row['id'],seed=row['seed'],
                cotangent=prior.opt.word_hash(cot))


def check_row(row,src):
    moment,marker = row_files(row)
    meta = read(marker)
    require(all(meta[k]==v for k,v in src.items()) and meta['tensors']==digest(moment)
            and meta['tokens']==2048 and meta['rgb_exact'] and meta['ff_vjp_rms']>0,'Changed FF adjoint row')
    values = load_file(str(moment))
    g,c = values['gradient'],values['gram']
    require(set(values)=={'gradient','gram'} and g.shape==(geo.N,geo.RANK) and c.shape==(geo.RANK,geo.RANK)
            and all(v.dtype==torch.float64 and v.isfinite().all() for v in (g,c)) and g.norm()>0
            and torch.equal(c,c.T),'Invalid stored rank geometry')
    return g,c,meta


def pool(rows,cot):
    pre = digest(OUT/'preflight.json')
    g = torch.zeros((geo.N,geo.RANK),dtype=torch.float64)
    gram = torch.zeros((geo.RANK,geo.RANK),dtype=torch.float64)
    metas,hashes = [],[]
    for row,c in zip(rows,cot,strict=True):
        grad,second,m = check_row(row,origin(row,pre,c))
        g += grad
        gram += second
        metas.append(m)
        hashes.append(digest(row_files(row)[1]))
    metrics = physics.direction_checks(metas)
    base,candidate = prior.weights()
    teacher = math.teacher_step()
    require(torch.equal(geo.pack_up(base,teacher),candidate),'Historical continuous radius source does not reproduce original positive endpoint')
    count = sum(m['tokens'] for m in metas)
    direction,stats = math.solve(g,gram,count,teacher)
    grad_info = dict(protocol=digest(OUT/'protocol.json'),preflight=pre,n=len(rows),tokens=count,ordered_rows=hashes,
                     probes=metrics,stock_fid=read(OUT/'preflight.json')['stock_fid'])
    return base,g,gram/count,direction,stats,grad_info


def endpoints(base,direction):
    return {k:base if k=='stock' else geo.pack_up(base,a*direction) for k,a in GAINS.items()}


def audit_responses(rows,weights,weights_cuda,*,run):
    table = {k:v.to('cuda') for k,v in weights.items()}
    signatures = {k:cap.tensor_hash(v) for k,v in weights.items()}
    summaries = {k:[] for k in ('half','full')}
    for i,row in enumerate(rows):
        path,_,marker = prior.paths(row)
        binding = dict(gradients=run,source=digest(marker),id=row['id'],weights=signatures)
        out = OUT/'responses'/(row['filename']+'.json')
        if not out.is_file():
            stock_record = read(marker)
            require(digest(path)==stock_record['state'],'Changed native response state')
            s = load_file(str(path),device='cuda')
            with torch.no_grad():
                f0 = probe.point_output(s,weights_cuda,table['stock'])
                require(cap.tensor_hash(f0)==stock_record['trace']['ff'],'Native proposal audit has wrong stock FF')
                measured = {a:physics.rms(probe.point_output(s,weights_cuda,table[a]).float()-f0.float()) for a in summaries}
            cap.freeze(out,dict(**binding,observed_rms=measured))
        evidence = read(out)
        require(all(evidence[k]==v for k,v in binding.items()),'Unbound native proposal response')
        for a in summaries:
            summaries[a].append(evidence['observed_rms'][a])
        print(f'Native rounded-UP response {i+1}/{len(rows)}',flush=True)
    actual = {k:float(np.sqrt(np.mean(np.square(v)))) for k,v in summaries.items()}
    require(all(np.isfinite(v) and (v>0 or torch.equal(weights[k],weights['stock'])) for k,v in actual.items()),
            'Distinct rounded candidate produced no native FF change')
    cap.freeze(OUT/'response.json',dict(gradients=run,weights=signatures,actual_ff_change_rms=actual,
            rows=[digest(OUT/'responses'/(r['filename']+'.json')) for r in rows]))


def backward(rows,spec,plan):
    official,cpu,cot = preflight(rows,spec,plan,replay=True)
    fallback = set(read(OUT/'preflight.json')['required_cuda_vjp_indices'])
    cap.midpoint.prepare_device()
    original = prior.public_pipeline()
    # The captured last-GEMM state supplies the whole denoiser prefix. Retain only
    # its genuine suffix modules so native block allocations do not crowd the decoder backward.
    tr = original.transformer
    head = SimpleNamespace(norm_out=tr.norm_out,proj_out=tr.proj_out,scale_shift_table=tr.scale_shift_table)
    pipe = SimpleNamespace(transformer=head,vae=original.vae.requires_grad_(False))
    del tr,original
    weights = probe.native_weights()
    zerow = dict(weights,qweight=torch.zeros_like(weights['qweight']))
    base,probes,changes,identity = physics.setup()
    base,identity = base.to('cuda'),identity.to('cuda')
    probes = {k:v.to('cuda') for k,v in probes.items()}
    changes = {k:v.float().to('cuda') for k,v in changes.items()}
    lut = physics.analytic_offsets().to('cuda')
    evaluator = ImageEvaluator(device='cpu',batch_size=1)
    cuda_evaluator = ImageEvaluator(device='cuda',batch_size=8)
    pre = digest(OUT/'preflight.json')
    for i,row in enumerate(rows):
        moment,marker = row_files(row)
        src = origin(row,pre,cot[i])
        if not marker.is_file():
            state_file,_,source = prior.paths(row)
            capture = read(source)
            require(capture['state']==digest(state_file),'Changed native gradient state')
            state = load_file(str(state_file),device='cuda')
            def cuda_vjp(pixels,gradient):
                return exact.image_vjp(rows,official,i,pixels,gradient,cuda_evaluator)
            values,metrics = physics.row_gradient(pipe,state,row,capture,spec,cpu[i],cot[i],evaluator,base,weights,zerow,
                                                  identity,lut,probes,changes,cuda_vjp=cuda_vjp if i in fallback else None)
            cap._save_tensors(moment,values)
            cap.freeze(marker,dict(**src,tensors=digest(moment),**metrics))
            del state,values
        check_row(row,src)
        print(f'Physical FF image VJP {i+1}/{len(rows)}',flush=True)
    base,_,_,direction,_,summary = pool(rows,cot)
    store_result(OUT/'gradients.json',summary)
    audit_responses(rows,endpoints(base,direction),weights,run=digest(OUT/'gradients.json'))


def propose(rows,plan,*,replay=False):
    pre = read(OUT/'preflight.json')
    require(pre['protocol']==digest(OUT/'protocol.json') and pre['archive']==digest(OUT/'stock_preflight.npz'),
            'Unbound image FID gradient')
    with np.load(OUT/'stock_preflight.npz',allow_pickle=False) as f:
        cot = f['cotangent']
    base,g,cov,direction,stats,summary = pool(rows,cot)
    store_result(OUT/'gradients.json',summary)
    native = read(OUT/'response.json')
    weights = endpoints(base,direction)
    hashes = {k:cap.tensor_hash(w) for k,w in weights.items()}
    grad_hash = digest(OUT/'gradients.json')
    require(native['gradients']==grad_hash and native['weights']==hashes
            and native['rows']==[digest(OUT/'responses'/(r['filename']+'.json')) for r in rows],'Different audited weights')
    ms = {k:[] for k in ('half','full')}
    for r in rows:
        resp = read(OUT/'responses'/(r['filename']+'.json'))
        require(resp['source']==digest(prior.paths(r)[2]) and resp['gradients']==grad_hash and resp['weights']==hashes
                and resp['id']==r['id'],'Unbound native response row')
        for k in ms:
            ms[k].append(resp['observed_rms'][k])
    require(all(np.isclose(np.mean(np.square(ms[k])),native['actual_ff_change_rms'][k]**2,rtol=1e-12)
                for k in ms),'Native response RMS changed')
    raw = geo.unpack_up(base)[:geo.N].double()
    files,arms,aliases,rounding = {},[],{},{}
    for k,w in weights.items():
        path = (prior.OUT if k=='stock' else OUT)/(k+'_up.safetensors')
        require(not replay or path.is_file(),'Missing physical endpoint')
        sig = save_exact(path,{prior.KEY:w})
        files[k] = dict(file=rel(path),sha256=sig,words=hashes[k])
        representative = next((a for a in arms if hashes[a]==hashes[k]),k)
        aliases[k] = representative
        if k==representative:
            arms.append(k)
        delta = geo.unpack_up(w)[:geo.N].double()-raw
        error = delta-GAINS[k]*direction
        power = lambda d:float(((d@cov)*d).sum().clamp_min(0).sqrt()/np.sqrt(geo.N))
        rounding[k] = dict(changed_words=int(delta.count_nonzero()),fid_slope=float((g*delta).sum()),
             linear_ff_rms=power(delta),rounding_ff_rms=power(error),rounding_weight_norm=float(error.norm()),
             actual_native_ff_rms=0. if k=='stock' else native['actual_ff_change_rms'][k])
    proposal = dict(protocol=digest(OUT/'protocol.json'),preflight=digest(OUT/'preflight.json'),gradients=grad_hash,
                    response=digest(OUT/'response.json'),weights=files,arms=arms,aliases=aliases,gains=GAINS,
                    geometry=stats,rounding=rounding)
    require(not replay or (OUT/'proposal.json').is_file(),'Missing frozen proposal')
    store_result(OUT/'proposal.json',proposal)
    return read(OUT/'proposal.json')


def verify_proposal():
    rows,_,plan = register()
    return propose(rows,plan,replay=True)


def run(stage):
    torch.set_num_threads(4)
    rows,spec,plan = register()
    if stage=='preflight':
        preflight(rows,spec,plan)
    elif stage=='backward':
        backward(rows,spec,plan)
    elif stage=='propose':
        propose(rows,plan)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('register','preflight','backward','propose'))
    args = p.parse_args()
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(args.stage)
