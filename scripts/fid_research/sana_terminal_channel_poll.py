"""Use true decoded image FD in a prescribed four-dimensional terminal channel poll."""
import argparse
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import inspect
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from pixart_poll_winner import store_result
import sana_terminal_channel_fid as channel
from sana_terminal_blend_register import ROOT, SOURCE, read, require, sha
from search_fid_features import fid_terms
from single_image_io import atomic_save_png

scalar, source = channel.scalar, channel.source
OUT = scalar.OUT.parent / 'terminal_channel_poll_fid_v1'
CACHE = ROOT / 'artifacts/calibration/sana_terminal_channel_poll_fid_v1'
RADIUS = 0.25
RADII = (0.25, 0.5)
LABELS = ('proposal_quarter', 'proposal_half')
POLL = tuple(f'h{i}_{sign}' for i in range(4) for sign in ('minus', 'plus'))


def signed_basis(permutation, masks):
    if sorted(permutation) != list(range(32)) or len(masks) != 4:
        raise ValueError('Expected a permutation of 32 channels and four Walsh rows')
    h = np.asarray([[1 - 2 * ((mask & j).bit_count() % 2) for j in permutation] for mask in masks], np.int64)
    require(np.array_equal(h @ h.T, 32*np.eye(4)) and np.all(h.sum(1) == 0), 'Expected balanced orthogonal rows')
    return h


def proposal(h, endpoints):
    require(set(endpoints) == set(POLL), 'Incomplete two-sided FD observations')
    slopes = np.asarray([(endpoints[f'h{i}_plus']-endpoints[f'h{i}_minus'])/(2*RADIUS) for i in range(4)])
    g = h.T @ slopes/32
    np.testing.assert_allclose(h @ g, slopes, atol=1e-12, rtol=1e-12)
    return slopes, g, {key: -r*np.sign(g) for key,r in zip(LABELS,RADII,strict=True)}


def choose(scores):
    require(set(scores) == {'stock','scalar',*LABELS} and all(np.isfinite(list(scores.values()))), 'Incomplete fit')
    challenger = min(LABELS, key=scores.__getitem__)
    return challenger, min(('stock','scalar',challenger),key=scores.__getitem__)


def bind():
    plan = read(OUT/'protocol.json')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and torch.get_num_threads() == 3, 'Expected three-thread CPU execution')
    require(all(sha(ROOT/p) == d for p,d in plan['sources'].items()), 'Different scalar experiment or feature controls')
    design = scalar.bind()
    require(design['fit'] == plan['fit_ids'] and design['heldout'] == plan['heldout_ids']
            and len(set(design['fit']+design['heldout'])) == 16 and read(scalar.OUT/'fit.json')['image_coefficient'] == -.5,
            'Different parent rows or scalar baseline')
    perm = np.random.Generator(np.random.PCG64(plan['seed'])).permutation(32).tolist()
    h = signed_basis(perm, plan['walsh_masks'])
    require(perm == plan['permutation'] and h.tolist() == plan['directions'] and plan['poll_radius'] == RADIUS
            and tuple(plan['proposal_radii']) == RADII, 'Changed registered search')
    files = [Path(__file__),Path(scalar.__file__),Path(scalar.render.__file__),Path(source.__file__),
             Path(fid_terms.__code__.co_filename),Path(atomic_save_png.__code__.co_filename)]
    shared = [channel.decoder_model,channel.native_state,channel.updated,channel.decode]
    bound = dict(protocol_sha256=sha(OUT/'protocol.json'), sources={str(p.resolve().relative_to(ROOT)):sha(p) for p in files},
                 forward_functions={fn.__name__:sha256(inspect.getsource(fn).encode()).hexdigest() for fn in shared})
    store_result(OUT/'binding.json',bound)
    return design, h


def persist_features(name, values):
    path = OUT/(name+'_features.npz')
    if path.exists():
        with np.load(path,allow_pickle=False) as old:
            require(set(old.files) == set(values) and all(np.array_equal(old[k],v) for k,v in values.items()),
                    'Different feature archive')
    else:
        with tempfile.NamedTemporaryFile(dir=OUT,delete=False) as f:
            tmp = Path(f.name)
            try:
                np.savez_compressed(f, **values)
                f.close()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    return sha(path)


def extract(evaluator, path):
    with Image.open(path) as im:
        require(im.mode == 'RGB' and im.size == (1024,1024), 'Different decoded image')
    vector = evaluator.fid_features([path])[0]
    require(vector.dtype == np.float32 and vector.shape == (2048,) and np.isfinite(vector).all(), 'Invalid Inception features')
    return vector


def word_hash(value):
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def controls(split, run, rows, evaluator):
    if split == 'fit':
        prior = read(scalar.OUT/'fit.json')['fit']
        aliases = {'stock':'stock','scalar':'grid_-0.5'}
    else:
        prior = read(scalar.OUT/'result.json')['image'][run]
        aliases = {'stock':'stock','scalar':'image_fd'}
    banks, receipts = {}, {}
    with np.load(scalar.OUT/'features.npz', allow_pickle=False) as matrix:
        ids = [r['id'] for _,r,_ in rows]
        require(matrix[split+'_ids'].tolist() == ids, 'Different control prompt order')
        for label, key in aliases.items():
            old = prior['rows'][key]
            bank = matrix[split+'_'+run+'_'+key]
            require([r['id'] for r in old] == ids, 'Different control image order')
            for i,rec in enumerate(old):
                path = ROOT/rec['image']
                require(rec['generation'] == run and rec['coefficient'] == (0. if label == 'stock' else -.5)
                        and sha(path) == rec['png_sha256'] and word_hash(bank[i]) == rec['feature_sha256'],
                        'Different control identity')
                require(np.array_equal(extract(evaluator,path),bank[i]), 'Control differs on feature re-extraction')
            banks[label], receipts[label] = bank, old
    return banks, receipts


@torch.inference_mode()
def panel(split, run, rows, states, coefs, model, processor, evaluator):
    banks, records = {}, {}
    binding = sha(OUT/'binding.json')
    for arm, coef in coefs.items():
        features, items = [], []
        for (index, row, data),state in zip(rows,states,strict=True):
            z = channel.updated(state, coef)
            path = CACHE/split/run/arm/(row['filename']+'.png')
            marker = path.with_suffix('.json')
            origin = dict(id=row['id'],seed=row['seed'],binding=binding,run=run,arm=arm,
                          gain_sha256=word_hash(np.asarray(coef,dtype=np.float32)),index=index,
                          latent_sha256=source.tensor_sha(z[0]),file=str(path.relative_to(ROOT)))
            if marker.exists():
                rec = read(marker)
                require(all(rec[k] == v for k,v in origin.items()) and sha(path) == rec['png_sha256'],
                        'Changed cached decoded image')
                feature = extract(evaluator,path)
                require(word_hash(feature) == rec['feature_sha256'], 'Changed cached features')
            else:
                path.parent.mkdir(parents=True,exist_ok=True)
                start = perf_counter()
                pixels = channel.decode(model,z)
                image = processor.postprocess(pixels,output_type='pil')[0]
                seconds_decode = perf_counter()-start
                start = perf_counter()
                atomic_save_png(image,path)
                seconds_png = perf_counter()-start
                start = perf_counter()
                feature = extract(evaluator,path)
                seconds_features = perf_counter()-start
                rec = dict(**origin,png_sha256=sha(path),feature_sha256=word_hash(feature),
                           decode_to_pil_seconds=seconds_decode,save_png_seconds=seconds_png,features_seconds=seconds_features)
                store_result(marker,rec)
            items.append(rec)
            features.append(feature)
        banks[arm],records[arm] = np.stack(features),items
        print(split,run,arm,len(items),'images verified',flush=True)
    return banks,records


def score(anchor, real, banks):
    return {arm:fid_terms(np.concatenate([anchor,bank]),real)['fid'] for arm,bank in banks.items()}


def open_split(design,split,run):
    rows = scalar.load_split(design,split)
    states = [channel.native_state(i,r,d,run) for i,r,d in rows]
    return rows, states


def fit(design,h,anchor,real,resources):
    model,processor,evaluator = resources
    rows,states = open_split(design,'fit','native')
    base, control_records = controls('fit','native',rows,evaluator)
    polled = {f'h{i}_{name}':sign*RADIUS*vec for i,vec in enumerate(h) for name,sign in [('minus',-1),('plus',1)]}
    banks,records = panel('fit','native',rows,states,polled,model,processor,evaluator)
    polls = score(anchor,real,banks)
    slopes,g,candidates = proposal(h,polls)
    poll_archive = persist_features('poll',banks | dict(ids=np.asarray(design['fit'])))
    store_result(OUT/'poll.json',dict(binding=sha(OUT/'binding.json'),scores=polls,images=records,
                 features_sha256=poll_archive,slopes=slopes.tolist(),projected_gradient=g.tolist(),
                 proposals={k:v.tolist() for k,v in candidates.items()}))
    moves,move_records = panel('fit','native',rows,states,candidates,model,processor,evaluator)
    candidates_and_controls = base|moves
    scores = score(anchor,real,candidates_and_controls)
    challenger,chosen = choose(scores)
    archive = persist_features('fit',candidates_and_controls | dict(ids=np.asarray(design['fit'])))
    store_result(OUT/'fit.json',dict(binding=sha(OUT/'binding.json'),poll_sha256=sha(OUT/'poll.json'),
                 features_sha256=archive,scores=scores,images=control_records|move_records,challenger=challenger,
                 selected=chosen,gain=candidates[challenger].tolist(),fit_ids=design['fit']))
    (OUT/'fit.json').chmod(0o644)


def holdout(design,h,anchor,real,resources):
    fit_record = read(OUT/'fit.json')
    poll = read(OUT/'poll.json')
    challenger,chosen = choose(fit_record['scores'])
    _,_,moves = proposal(h,poll['scores'])
    require(sha(OUT/'fit_features.npz') == fit_record['features_sha256'] and fit_record['poll_sha256'] == sha(OUT/'poll.json')
            and poll['features_sha256'] == sha(OUT/'poll_features.npz') and fit_record['binding'] == sha(OUT/'binding.json')
            and fit_record['challenger'] == challenger and fit_record['selected'] == chosen
            and fit_record['gain'] == moves[challenger].tolist(), 'Different frozen training choice')
    model,processor,evaluator = resources
    arrays = dict(ids=np.asarray(design['heldout']))
    results = {}
    for run in ('native','native_repeat'):
        rows,states = open_split(design,'heldout',run)
        base, control_records = controls('heldout',run,rows,evaluator)
        new, records = panel('heldout',run,rows,states,{challenger:moves[challenger]},model,processor,evaluator)
        banks = base|new
        scores = score(anchor,real,banks)
        arrays.update({run+'_'+k:v for k,v in banks.items()})
        results[run] = dict(scores=scores,challenger_minus_stock=scores[challenger]-scores['stock'],
                            challenger_minus_scalar=scores[challenger]-scores['scalar'],
                            selected_minus_stock=scores[chosen]-scores['stock'],images=control_records|records)
    archive = persist_features('heldout',arrays)
    store_result(OUT/'result.json',dict(fit_sha256=sha(OUT/'fit.json'),features_sha256=archive,
                 fit_selected=chosen,challenger=challenger,heldout_ids=design['heldout'],runs=results))


def execute(stage):
    design,h = bind()
    if stage == 'prepare':
        return
    anchor,real = scalar.reference_banks()
    require(anchor.shape == (400,2048) and real.shape == (2500,2048), 'Wrong training reference or fixed anchor')
    model=channel.decoder_model()
    processor=source.PixArtImageProcessor(vae_scale_factor=32)
    evaluator=source.ImageEvaluator(device='cpu',batch_size=1)
    if stage in ('fit','run'):
        fit(design,h,anchor,real,(model,processor,evaluator))
    if stage in ('heldout','run'):
        holdout(design,h,anchor,real,(model,processor,evaluator))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','fit','heldout','run'))
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with (OUT/'.lock').open('a') as handle, torch.inference_mode():
        fcntl.flock(handle,fcntl.LOCK_EX)
        began=perf_counter()
        start=datetime.now(timezone.utc).isoformat()
        execute(args.stage)
        if args.stage != 'prepare':
            name = OUT/('clock_'+args.stage+'.json')
            if not name.exists():
                store_result(name,dict(stage=args.stage,started_utc=start,finished_utc=datetime.now(timezone.utc).isoformat(),
                             elapsed_seconds=perf_counter()-began,binding=sha(OUT/'binding.json')))
