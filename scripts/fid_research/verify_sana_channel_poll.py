"""Reproduce the black-box channel poll with separately implemented gains and covariance FD."""
from copy import deepcopy
import inspect
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.linalg import hadamard
import torch

from pixart_poll_winner import store_result
from sana_budget_fid_math import FixedReference
import sana_terminal_channel_poll as study
from verify_sana_terminal_channel_fid import array_hash, control_receipts, native_state, scalar_feature_key

OUT, ROOT, CACHE = study.OUT, study.ROOT, study.CACHE
read, require, sha = study.read, study.require, study.sha


def validate(scores,recorded):
    require(set(scores) == set(recorded), 'Different score keys')
    errors = [abs(v-recorded[k]) for k,v in scores.items()]
    require(np.isfinite(errors).all() and max(errors) < 1e-7, 'Recomputed FD differs')
    return max(errors)


def basis(protocol):
    perm = np.random.Generator(np.random.PCG64(protocol['seed'])).permutation(32)
    h = hadamard(32)[[1,2,4,8]][:,perm]
    require(protocol['directions'] == h.tolist() and protocol['permutation'] == perm.tolist()
            and protocol['walsh_masks'] == [1,2,4,8] and protocol['poll_radius'] == .25
            and protocol['proposal_radii'] == [.25,.5], 'Different Walsh control')
    return h


def independently_fit(h, scores):
    slopes = np.array([2*(scores[f'h{j}_plus']-scores[f'h{j}_minus']) for j in range(len(h))])
    g = h.T @ np.linalg.solve(h @ h.T, slopes)
    return slopes, g, {'proposal_quarter':-.25*np.sign(g),'proposal_half':-.5*np.sign(g)}


def decoded_feature(row,state,gain,entry,split,run,arm,scorer,decoder=None):
    x,scheduler,vel = state
    gain32 = np.array(gain,dtype=np.float32)
    flow = vel[1]+torch.from_numpy(gain32).view(32,1,1)*(vel[0]-vel[1])
    z = deepcopy(scheduler).step(flow[None],scheduler.timesteps[-1],x,return_dict=False)[0][0]
    torch.testing.assert_close(z,x[0]-float(scheduler.sigmas[-2])*flow,atol=2e-6,rtol=1e-6)
    require((entry['id'],entry['seed']) == (row['id'],row['seed']), 'Image order differs')
    if arm in ('stock','scalar'):
        path = ROOT/entry['image']
        require(entry['latent'] == array_hash(z.numpy()) and entry['flow'] == array_hash(flow.numpy())
                and entry['generation'] == run and entry['coefficient'] == gain32[0], 'Stale scalar image')
    else:
        path = CACHE/split/run/arm/(row['filename']+'.png')
        require(read(path.with_suffix('.json')) == entry and str(path.relative_to(ROOT)) == entry['file']
                and entry['binding'] == sha(OUT/'binding.json') and entry['gain_sha256'] == array_hash(gain32)
                and entry['latent_sha256'] == array_hash(z.numpy()) and (entry['arm'],entry['run']) == (arm,run),
                'Stale result cache')
    require(sha(path) == entry['png_sha256'], 'PNG hash mismatch')
    with Image.open(path) as im:
        require(im.format == 'PNG' and im.mode == 'RGB' and im.size == (1024,1024), 'Wrong generated image')
        if decoder is not None:
            replay = decoder.decode(z)
            require(replay.mode == 'RGB' and replay.size == im.size and replay.tobytes() == im.tobytes(),
                    'Independent DC-AE suffix rerender differs')
    v = scorer.fid_features([path])[0]
    require(v.shape == (2048,) and v.dtype == np.float32 and array_hash(v) == entry['feature_sha256'], 'Feature mismatch')
    return v


def panel(archive,record,gains,split,run,design,reference,anchor,scorer,decoder):
    rows = study.scalar.load_split(design,split)
    states = [native_state(i,row,fields,run) for i,row,fields in rows]
    key_prefix = '' if split == 'fit' else run+'_'
    scores = {}
    require(set(gains) == set(record['images']), 'Wrong scored arms')
    with np.load(archive,allow_pickle=False) as bank, np.load(study.scalar.OUT/'features.npz',allow_pickle=False) as original:
        require(bank['ids'].tolist() == [row['id'] for _,row,_ in rows], 'Wrong image-feature ID order')
        for arm,gain in gains.items():
            entries = record['images'][arm]
            require(len(entries) == len(rows) == 8, 'Wrong split size')
            # Re-decode one prechosen fit poll image and the last challenger image in each heldout draw.
            checks = (0,) if split == 'fit' and arm == 'h0_plus' else (
                (7,) if split == 'heldout' and arm in ('proposal_quarter','proposal_half') else ())
            vectors = np.stack([decoded_feature(row,state,gain,entry,split,run,arm,scorer,decoder if j in checks else None)
                    for j,((_,row,_),state,entry) in enumerate(zip(rows,states,entries,strict=True))])
            require(np.array_equal(vectors,bank[key_prefix+arm]), 'Feature archive mismatch')
            if arm in ('stock','scalar'):
                require(control_receipts(split,run,arm) == entries
                        and np.array_equal(vectors,original[scalar_feature_key(split,run,arm)]), 'Control differs')
            scores[arm] = reference.bind(np.vstack((anchor,vectors))).fid(np.arange(len(anchor)+len(rows)))
    return scores


def verify():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and torch.get_num_threads() == 3,'Expected three CPU threads')
    design,_ = study.bind()
    p = read(OUT/'protocol.json')
    source = read(OUT/'binding.json')
    fit,poll,result = [read(OUT/n) for n in ('fit.json','poll.json','result.json')]
    require(source['protocol_sha256'] == sha(OUT/'protocol.json') and fit['binding'] == poll['binding'] == sha(OUT/'binding.json')
            and fit['poll_sha256'] == sha(OUT/'poll.json') and result['fit_sha256'] == sha(OUT/'fit.json')
            and all(r['features_sha256'] == sha(OUT/name) for r,name in [
              (fit,'fit_features.npz'),(poll,'poll_features.npz'),(result,'heldout_features.npz')]), 'Broken stage lineage')
    anchor,real = study.scalar.reference_banks()
    require(anchor.shape == (400,2048) and real.shape == (2500,2048), 'Wrong FD context')
    reference = FixedReference(real)
    h = basis(p)
    scorer = study.source.ImageEvaluator(device='cpu',batch_size=1)
    decoder = study.scalar.render.Renderer()
    probe = {f'h{j}_{name}':mult*v for j,v in enumerate(h) for name,mult in [('minus',-.25),('plus',.25)]}
    def score(name,record,gains,split='fit',run='native'):
        return panel(OUT/(name+'_features.npz'),record,gains,split,run,design,reference,anchor,scorer,decoder)
    polls = score('poll',poll,probe)
    errors = {'poll':validate(polls,poll['scores'])}
    # Source FIT uses full double precision cross-factor SVD; reconstructed slopes can differ in their tail digits.
    slopes,gradient,steps = independently_fit(h,polls)
    np.testing.assert_allclose(slopes,poll['slopes'],rtol=0,atol=1e-7)
    np.testing.assert_allclose(gradient,poll['projected_gradient'],rtol=0,atol=1e-7)
    require(all(np.array_equal(v,poll['proposals'][a]) for a,v in steps.items()), 'Box steps changed on independent replay')
    fixed = {'stock':np.zeros(32),'scalar':np.full(32,-.5)}
    fits = score('fit',fit,fixed|steps)
    errors['fit'] = validate(fits,fit['scores'])
    best = min(steps,key=fits.__getitem__)
    chosen = min(('stock','scalar',best),key=fits.__getitem__)
    require(best == fit['challenger'] == result['challenger'] and chosen == fit['selected'] == result['fit_selected']
            and fit['gain'] == steps[best].tolist() and fit['fit_ids'] == p['fit_ids'] and result['heldout_ids'] == p['heldout_ids'],
            'Fit decision differs')
    for run,record in result['runs'].items():
        held = score('heldout',record,fixed|{best:steps[best]},'heldout',run)
        errors[run] = validate(held,record['scores'])
        changes = dict(challenger_minus_stock=held[best]-held['stock'],challenger_minus_scalar=held[best]-held['scalar'],
                       selected_minus_stock=held[chosen]-held['stock'])
        errors[run+'_changes'] = validate(changes,{k:record[k] for k in changes})
    require(set(result['runs']) == {'native','native_repeat'}, 'Missing heldout realization')
    code = [Path(__file__),Path(inspect.getfile(FixedReference)),Path(inspect.getfile(native_state))]
    store_result(OUT/'verification.json',dict(result=sha(OUT/'result.json'),fit=sha(OUT/'fit.json'),poll=sha(OUT/'poll.json'),
                 verifier_sources={str(x.resolve().relative_to(ROOT)):sha(x) for x in code},selected=chosen,challenger=best,
                 exact_rgb_rerenders=[p['fit_ids'][0]+'/h0_plus/native',p['heldout_ids'][-1]+'/'+best+'/native',
                     p['heldout_ids'][-1]+'/'+best+'/native_repeat'],total_reextracted_pngs=8*(len(probe)+len(fixed)+len(steps)+2*(len(fixed)+1)),max_absolute_errors=errors))


if __name__ == '__main__':
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        verify()
