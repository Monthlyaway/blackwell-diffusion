"""Fit SANA's 32 terminal gains directly to the matched MJHQ image FID and render each proposed step."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import tempfile
import time

import numpy as np
from PIL import Image
import torch

from blackwell_quant.evaluation import ImageEvaluator
from pixart_clean_vjp import decoded_rgb_uint8
from pixart_fid_cotangent import fid_cotangent
from pixart_poll_winner import store_result
from pixart_terminal_cpu_scorer import cpu_features_and_vjp
from sana_terminal_blend_register import ROOT, read, require, sha
import sana_terminal_image_response as source
from single_image_io import atomic_save_png
from verify_deployment_table import gaussian_fid

OUT = ROOT/'results/sana/mjhq_channel_gradient_v1'
RADII = (.25,.5)


def proposals(gradients):
    rows = np.asarray(gradients,dtype=np.float64)
    require(rows.ndim==2 and rows.shape[0]>=2 and rows.shape[1]==32 and np.isfinite(rows).all(),
            'Expected finite prompt-by-channel image gradients')
    n = len(rows)
    center = rows.mean(axis=0)
    contrasts = rows-rows.mean(axis=1,keepdims=True)
    noise = float(contrasts.var(axis=0,ddof=1).sum()/n)
    cross = float(contrasts.mean(axis=0)@contrasts.mean(axis=0)-noise)
    strength = max(0.,cross)
    weight = strength/(strength+noise) if strength+noise>0 else 0.
    fields = {'uniform':np.full(32,center.mean()), 'shrunk':center.mean()+weight*(center-center.mean()), 'raw':center}
    arms = {'stock':[0.]*32}
    roles = {'stock':'stock'}
    for kind, slope in fields.items():
        for radius in RADII:
            key = kind+'_'+str(radius)
            vector = (-radius*np.sign(slope)).tolist()
            match = next((name for name,stored in arms.items() if stored==vector),None)
            if match is None:
                arms[key] = vector
            roles[key] = key if match is None else match
    return dict(arms=arms, roles=roles, contrast_cross_prompt_dot=cross, contrast_dispersion=noise, shrinkage=weight)


def bind(cap):
    rows, _ = cap.register()
    ids = [r['id'] for r in rows]
    require(len(set(ids))==len(rows)==120, 'Expected 120 distinct training prompts')
    from collections import Counter
    require(sorted(Counter(r['category'] for r in rows).values())==[12]*10, 'Expected twelve prompts per category')
    files = [OUT/'capture_protocol.json', OUT/'train120.json', Path(__file__), Path(cap.__file__),
             Path(source.__file__), Path(fid_cotangent.__code__.co_filename), Path(cpu_features_and_vjp.__code__.co_filename),
             Path(decoded_rgb_uint8.__code__.co_filename), Path(gaussian_fid.__code__.co_filename),
             ROOT/'results/sana/terminal_channel_fid_v1/gradient_agreement.json']
    plan = dict(n=120, purpose='Optimize the full 2048-dimensional empirical image FID of 120 matched MJHQ prompts and reference images. All 120 rows contribute to each gradient and candidate FID, with a shared physically measured native prefix for each prompt.',
                capture_protocol_sha256=sha(OUT/'capture_protocol.json'), source_sha256={str(p.resolve().relative_to(ROOT)):sha(p) for p in files},
                proposal='Differentiate at stock with the exact sample-FID cotangent, the clean RGB straight-through derivative and the DC-AE input adjoint. Sum physical per-prompt contributions on all 32 channels. Use the sign of the uniform, positive-part shrunk and unshrunk channel gradient at radii 0.25 and 0.5. Remove bit-identical proposals. The shrinkage uses the cross-prompt dot product of channel-centered gradients relative to their dispersion. This is a heuristic conditional on this one joint image bank.',
                decision='Choose the lowest actual fitting image FID among stock and distinct rendered candidates. Exact ties retain stock first, then uniform, shrunk, raw, then smaller radius within a family. Fit images or terminal-prefix replay never supply ordinary held-out FID or latency.',
                deployment='Use the original prefix through update 19 and v20 + a[c]*(v19-v20) at the terminal call. No extra denoiser pass. Gains are shared across prompts.',
                limitations='RGB byte rounding and the clean resize adjoint use a straight-through approximation. Use original byte-exact RGB for each differentiated forward and check CPU Inception features against the registered GPU features. Distinct physical proposals are scored on the real forward. Original scalar QDiff controls and search400 stock population were previously studied.')
    store_result(OUT/'optimizer_protocol.json',plan)
    return rows


def word_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def stock_bank(rows):
    receipt = read(OUT/'stock_fid.json')
    path = OUT/'stock_features.npz'
    require(receipt['features_sha256']==sha(path) and receipt['capture_sha256']==sha(OUT/'capture.json')
            and receipt['n']==len(rows), 'Unbound stock score')
    with np.load(path,allow_pickle=False) as src:
        x,real = src['generated'],src['reference']
        require(src['ids'].tolist()==[r['id'] for r in rows] and x.shape==real.shape==(len(rows),2048)
                and x.dtype==real.dtype==np.float32, 'Different row order or feature format')
    require(abs(gaussian_fid(x,real)-receipt['fid'])<1e-7,'Stock FID does not reproduce')
    return x,real


def decoder():
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 5090' and torch.cuda.get_device_capability()==(12,0)
            and torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32,
            'Different production backend or generation TF32 settings')
    return source.AutoencoderDC.from_pretrained(source.VAE,variant='bf16',torch_dtype=torch.bfloat16,
                                                local_files_only=True).eval().requires_grad_(False).to('cuda')


def decoded(model,latent):
    return model.decode(latent.to(model.dtype)/model.config.scaling_factor,return_dict=False)[0]


def fit_gradient(cap, rows):
    x,y = stock_bank(rows)
    base,cot = fid_cotangent(x,y)
    require(abs(base-read(OUT/'stock_fid.json')['fid'])<1e-7, 'Wrong gradient origin')
    model = decoder()
    inception = ImageEvaluator(device='cpu',batch_size=1)
    folder = OUT/'gradients'
    folder.mkdir(exist_ok=True)
    origins = dict(protocol=sha(OUT/'optimizer_protocol.json'),stock=sha(OUT/'stock_fid.json'))
    gradients, markers = [], []
    for i,row in enumerate(rows):
        path = folder/(row['filename']+'.json')
        expected = dict(**origins,id=row['id'],seed=row['seed'],feature=word_hash(x[i]),cotangent=word_hash(cot[i]),
                        stock_png_sha256=sha(cap.stock_png(row)))
        if not path.exists():
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            state = cap.load_state(row,device='cuda')
            gains = torch.zeros(32,device='cuda',dtype=torch.float32,requires_grad=True)
            latent = cap.replay_latent(state,gains)
            pixels = decoded(model,latent)
            with Image.open(cap.stock_png(row)) as im:
                require(im.mode=='RGB' and np.array_equal(decoded_rgb_uint8(pixels)[0],np.asarray(im)),
                        'Decoder diverged from the captured native RGB')
            pixel_grad, agreement = cpu_features_and_vjp(pixels.detach().cpu(),inception,
                                                         torch.from_numpy(cot[i:i+1]).float(),torch.from_numpy(x[i:i+1]))
            g, = torch.autograd.grad(pixels,gains,grad_outputs=pixel_grad.to(pixels))
            vector = g.detach().double().cpu().numpy()
            require(np.isfinite(vector).all() and np.linalg.norm(vector)>0,'Degenerate terminal update VJP')
            store_result(path,dict(**expected,gradient=vector.tolist(),cpu_to_gpu_inception=agreement,
                                   seconds=time.monotonic()-start,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()))
            del pixels, latent, state, pixel_grad, g
        record = read(path)
        require(all(record[k]==v for k,v in expected.items()),'Stale prompt contribution')
        gradients.append(record['gradient'])
        markers.append(sha(path))
        if (i+1)%20==0:
            print('image FD gradient',i+1,'/',len(rows),flush=True)
    directions = proposals(gradients)
    store_result(OUT/'proposals.json',dict(**origins,base=base,ordered_gradient_sha256=markers,
                                          per_prompt=gradients,**directions))


def save_bank(path, **data):
    if path.exists():
        with np.load(path,allow_pickle=False) as stored:
            require(set(stored.files)==set(data) and all(np.array_equal(stored[k],v) for k,v in data.items()),
                    'Changed score bank')
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        tmp = Path(stream.name)
        try:
            np.savez_compressed(stream,**data)
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


@torch.no_grad()
def select(cap, rows, verify_only):
    spec = read(OUT/'proposals.json')
    require(spec['protocol']==sha(OUT/'optimizer_protocol.json') and spec['stock']==sha(OUT/'stock_fid.json')
            and spec['ordered_gradient_sha256']==[sha(OUT/'gradients'/(r['filename']+'.json')) for r in rows],
            'Different gradient calibration')
    records = [read(OUT/'gradients'/(r['filename']+'.json'))['gradient'] for r in rows]
    regen = proposals(records)
    require(np.array_equal(records,spec['per_prompt']) and all(spec[k]==v for k,v in regen.items()), 'Changed direction or radius')
    stock, real = stock_bank(rows)
    ids = np.array([r['id'] for r in rows])
    scores = {'stock':gaussian_fid(stock,real)}
    origins = {'stock':sha(OUT/'stock_features.npz')}
    model = None
    processor = source.PixArtImageProcessor(vae_scale_factor=32)
    for arm, values in regen['arms'].items():
        if arm=='stock':
            continue
        directory = OUT/'search'/arm
        path = directory/'features.npz'
        if not path.exists():
            require(not verify_only,'Missing physical candidate score')
            if model is None:
                model = decoder()
            directory.mkdir(parents=True,exist_ok=True)
            gains = torch.tensor(values,device='cuda',dtype=torch.float32)
            pngs = []
            for row in rows:
                png = directory/(row['filename']+'.png')
                marker = png.with_suffix('.json')
                origin = dict(id=row['id'],proposals=sha(OUT/'proposals.json'),arm=arm)
                if not marker.exists():
                    state = cap.load_state(row,device='cuda')
                    rgb = decoded(model,cap.replay_latent(state,gains))
                    atomic_save_png(processor.postprocess(rgb,output_type='pil')[0],png)
                    store_result(marker,dict(**origin,sha256=sha(png)))
                require(read(marker)==dict(**origin,sha256=sha(png)),'Stale rendered candidate')
                pngs.append(png)
            feats, refs, measured = cap.score_paths(rows,pngs)
            require(np.array_equal(refs,real) and abs(gaussian_fid(feats,refs)-measured)<1e-7,'Different references or FID')
            save_bank(path,ids=ids,features=feats,hashes=np.array([sha(p) for p in pngs]))
        expected_hashes = []
        for row in rows:
            png = directory/(row['filename']+'.png')
            image_sha = sha(png)
            require(read(png.with_suffix('.json'))==dict(id=row['id'],proposals=sha(OUT/'proposals.json'),arm=arm,sha256=image_sha),
                    'Candidate PNG does not belong to this row and proposal')
            expected_hashes.append(image_sha)
        with np.load(path,allow_pickle=False) as data:
            require(np.array_equal(data['ids'],ids) and data['features'].shape==real.shape
                    and data['features'].dtype==np.float32 and data['hashes'].tolist()==expected_hashes, 'Incomplete candidate bank')
            scores[arm] = gaussian_fid(data['features'],real)
        origins[arm] = sha(path)
    best = min(scores,key=scores.get)
    record = dict(protocol_sha256=sha(OUT/'optimizer_protocol.json'),proposals_sha256=sha(OUT/'proposals.json'),
                  stock_sha256=sha(OUT/'stock_fid.json'),count=len(rows),scores=scores,selected=best,
                  gains=regen['arms'][best],roles=regen['roles'],feature_sha256=origins,
                  native_prefix_count=len(rows),candidate_decodes=len(rows)*(len(scores)-1))
    require(not verify_only or (OUT/'selection.json').exists(),'Missing frozen selection')
    store_result(OUT/'selection.json',record)
    if verify_only:
        from atomic_metadata import atomic_write_text
        path = OUT/'selection.json'
        atomic_write_text(OUT/'selection.verified.sha256',sha(path)+'  '+str(path.relative_to(ROOT))+'\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','gradient','select','verify'))
    stage = cli.parse_args().stage
    import sana_mjhq_channel_capture as cap
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.optimizer.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        rows = bind(cap)
        if stage=='gradient':
            fit_gradient(cap,rows)
        if stage in ('select','verify'):
            select(cap,rows,stage=='verify')
