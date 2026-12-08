"""Score physically rounded FF-UP proposals on the exact stock FID-gradient images."""
import argparse
from collections import Counter
import fcntl
import inspect
from pathlib import Path
import os
import sys

if __name__ == '__main__' and sys.argv[1:2] in (['register'], ['verify120'], ['verify400']):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch

from compare_flux_supervisors import read_feature
from pixart_last_step_paired2000 import groups
from scipy.stats import t
from search_fid_features import cache_features
from verify_deployment_table import gaussian_fid
import sana_ff_up_confirm as old_confirm
import sana_ff_up_isolated as isolated
import sana_ff_up_fid as prior

ROOT, cap, require, digest, read = prior.ROOT, prior.cap, prior.require, prior.digest, prior.read
OUT = ROOT/'results/sana/ff_up_image_gradient_v1'
LOCAL = ROOT/'artifacts/calibration/sana_ff_up_image_gradient_v1'
FIT_ARMS = ('stock', 'teacher', 'half', 'full')
ORDINARY = ('stock', 'teacher', 'gradient')
PARENT_SELECTION = '55604d0618ba46b7f6c71beec194dfe29297b996d242aa2b454d81d4bca9bdde'
HOLDOUT = '9c9ce13c11640b33de34f52c88f96a4d28e7f7a683ed8edf3e845bcce5803fba'


def rel(path):
    return str(path.resolve().relative_to(ROOT))


def freeze(path, data, *, replay=False, numbers=False):
    require(not replay or path.is_file(), f'Missing sealed evidence at {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    if numbers:
        prior.store_result(path, data)
    else:
        cap.freeze(path, data)
    return read(path)


def register(*, replay=False):
    if not (OUT/'eval_protocol.json').is_file():
        require(not any((OUT/name).exists() for name in ('response.json','proposal.json','half_up.safetensors',
                'full_up.safetensors','fit120','selection.json','ordinary')), 'Register before new physical outcomes')
    rows = read(cap.OUT/'train120.json')
    spec = read(cap.OUT/'capture_protocol.json')
    geo = prior.OUT/'geometry.json'
    selection = read(prior.OUT/'selection.json')
    original = read(prior.OUT/'protocol.json')
    hold = read(cap.OUT/'holdout_protocol.json')
    env = read(cap.PARENT)
    require(digest(geo) == 'e5ef2ed7f8a6fc9eeb230aa2b691ddc11e2a6c65ba03c1a58df0f14eb9042f60'
            and digest(prior.OUT/'protocol.json') == selection['protocol'] == isolated.PROTOCOL
            and digest(prior.OUT/'selection.json') == PARENT_SELECTION and selection['winner'] == 'negative'
            and selection['features'] == digest(prior.OUT/'selection_features.npz')
            and digest(cap.OUT/'holdout_protocol.json') == HOLDOUT, 'Changed training source or ordinary cohort')
    require(digest(cap.OUT/'train120.json') == spec['panel_sha256'] == hold['train120_sha256']
            and len(rows) == 120
            and sorted(Counter(r['category'] for r in rows).values()) == [12]*10
            and hold['confirm']['manifest_sha256'] == digest(cap.midpoint.CONFIRM), 'Changed panel')
    require(original['actual_native_release'] == spec['stock_transformer'] == env['stock_transformer']
            and original['wheel'] == spec['wheel'] == env['wheel']
            and spec['scorer'] == cap.baseline.study.policy() == hold['scorer'], 'Different native runtime or scorer')
    sources = [Path(__file__), Path(__file__).with_name('sana_ff_image_eval_ordinary.py'),
               Path(prior.probe.__file__), Path(prior.__file__), Path(old_confirm.__file__),
               Path(cap.generate_one.__code__.co_filename), Path(inspect.unwrap(cap.score_precision).__code__.co_filename),
               Path(gaussian_fid.__code__.co_filename), Path(groups.__code__.co_filename),
               Path(cache_features.__code__.co_filename), Path(read_feature.__code__.co_filename)]
    return freeze(OUT/'eval_protocol.json', dict(
        training_parent=isolated.PROTOCOL, teacher_selection=PARENT_SELECTION, geometry=digest(geo),
        gradient_protocol=digest(OUT/'protocol.json'), stock_preflight=digest(OUT/'preflight.json'),
        original_features=selection['features'], teacher_file=selection['selected'], train_manifest=spec['panel_sha256'],
        ordinary_protocol=HOLDOUT, ordinary_manifest=hold['confirm']['manifest_sha256'],
        ordinary_references=hold['confirm']['references_sha256'], native_release=spec['stock_transformer'],
        source={rel(p):digest(p) for p in sources}, wheel=spec['wheel'], scorer=spec['scorer'],
        geometry_key=prior.KEY, settings=env['settings'], generation_tf32=env['tf32'], arms=list(FIT_ARMS),
        select='Minimum true image FID120, tied order stock, previous teacher-negative, half, full. '
               'Only a physically distinct half/full strictly better than both controls opens ordinary confirmation.',
        fit_sensitivity='Omit each of ten MJHQ categories in turn, twelve real and twelve generated images per omission.',
        ordinary='Previously inspected cohort, disjoint from 120. Fresh ordinary 20-step runs for each arm. '
                 'Release runs all calls on stock. Both alternates run 19 calls on stock and one on the second native '
                 'module preloaded with that arm. One resident public handle and one independent alternate throughout.',
        clock='Two separate matched blocks, teacher vs gradient and stock vs gradient. Alternate arm order within '
              'each shared prompt across 3 warmups plus 10 measured runs. Alternate installation and synchronization '
              'precede timing. Clocks have no hooks, debug, or memory sampler; memory peak unmeasured.',
        comparisons=['gradient_minus_teacher', 'gradient_minus_stock'],
        advance='Both ordinary FID400 differences strictly below zero and matched median gradient/stock latency <=1.05.',
        uncertainty='Ten category-balanced groups as in the original ordinary cohort. Delete matching real and '
                    'generated rows together. Report paired t9 jackknife intervals, conditional on realized trajectories.',
    ), replay=replay)


def weight_record(path):
    bundle = load_file(str(path), device='cpu')
    require(set(bundle) == {prior.KEY}, 'Unexpected physical overlay keys')
    up = bundle[prior.KEY]
    require(up.shape == (2304, 32) and up.dtype == torch.bfloat16 and torch.isfinite(up).all(),
            'Unexpected physical overlay layout')
    return dict(file=rel(path), sha256=digest(path), words=cap.tensor_hash(up))


def physical_aliases(weights):
    aliases, seen = {}, {}
    for arm in FIT_ARMS:
        aliases[arm] = seen.setdefault(weights[arm]['words'], arm)
    return aliases


def inputs():
    import sana_ff_image_grad as grad
    require(all((OUT/name).is_file() for name in ('protocol.json','preflight.json','gradients.json',
                'response.json','proposal.json')), 'Missing complete physically audited proposal')
    proposal = grad.verify_proposal()
    rows = read(cap.OUT/'train120.json')
    spec = read(cap.OUT/'capture_protocol.json')
    plan = read(OUT/'protocol.json')
    require(plan['key'] == prior.KEY, 'Wrong UP')
    # Authenticate the actual source PNGs, their image cotangents and packed states on CPU.
    grad.preflight(rows, spec, plan, replay=True)
    winner, up = old_confirm.selected_weight()
    weights = {a:weight_record(ROOT/proposal['weights'][a]['file']) for a in ('stock','half','full')}
    require(all(weights[a] == proposal['weights'][a] for a in weights), 'Changed fitted BF16 words')
    weights['teacher'] = weight_record(prior.OUT/'selected_up.safetensors')
    require(winner == 'negative' and weights['teacher']['words'] == cap.tensor_hash(up)
            and weights['teacher']['sha256'] == read(OUT/'eval_protocol.json')['teacher_file'], 'Wrong teacher control')
    native = read(cap.PARENT)
    assets = {k:v for k,v in native['bf16_and_shared_assets'].items() if '/transformer/' not in k}
    require(assets and all(digest(ROOT/p)==v for p,v in assets.items()) and
            all(digest(ROOT/p)==v for p,v in spec['code'].items()), 'Changed scorer, generation code, VAE or scheduler')
    return rows, spec, weights, physical_aliases(weights)


def train_rows(rows, weights, aliases, *, render=False):
    sel = read(prior.OUT/'selection.json')
    isolated_rows = read(prior.OUT/'isolated_capture120.json')['ordered_capture_sha256']
    new = [a for a in ('half','full') if aliases[a] == a]
    files = {a:[] for a in FIT_ARMS}
    records = {a:[] for a in new}
    source = dict(protocol=digest(OUT/'eval_protocol.json'), proposal=digest(OUT/'proposal.json'))
    pipe = None
    spec = read(cap.OUT/'capture_protocol.json')
    mode = read(prior.OUT/'smoke.json')['mode']
    for i,row in enumerate(rows):
        state, stock, stock_rec = prior.paths(row)
        require(digest(stock_rec)==isolated_rows[i], 'Different frozen native prefix')
        teacher = prior.LOCAL/'negative'/(row['filename']+'.png')
        teacher_rec = read(prior.OUT/'negative'/(row['filename']+'.json'))
        require(sel['pngs']['stock'][i]==digest(stock) and sel['pngs']['negative'][i]==digest(teacher)==teacher_rec['png']
                and (teacher_rec['id'],teacher_rec['protocol'],teacher_rec['weight'],teacher_rec['stock'])
                    ==(row['id'],isolated.PROTOCOL,weights['teacher']['words'],isolated_rows[i]),
                'Teacher or stock image does not originate on this prefix')
        files['stock'].append(stock)
        files['teacher'].append(teacher)
        for arm in ('half','full'):
            if aliases[arm] != arm:
                files[arm].append(files[aliases[arm]][i])
                continue
            marker = OUT/'fit120/rows'/arm/(row['filename']+'.json')
            png = LOCAL/'fit120'/arm/(row['filename']+'.png')
            info = dict(**source,id=row['id'],seed=row['seed'],capture=isolated_rows[i],weight=weights[arm]['words'])
            if not marker.is_file():
                require(render, 'Missing physical fit PNG or receipt')
                if pipe is None:
                    cap.midpoint.prepare_device()
                    pipe = prior.public_pipeline()
                    kernel = prior.probe.native_weights()
                    ups = {a:load_file(str(ROOT/weights[a]['file']),device='cuda')[prior.KEY] for a in new}
                require(digest(state)==read(stock_rec)['state'], 'Changed serialized GEMM input')
                s = load_file(str(state),device='cuda')
                with torch.inference_mode():
                    ff,_,_,z,image = prior.probe.suffix(pipe,s,kernel,ups[arm],mode,spec)
                png.parent.mkdir(parents=True, exist_ok=True)
                cap.atomic_save_png(image,png)
                freeze(marker,dict(**info,ff=cap.tensor_hash(ff),latent=cap.tensor_hash(z),rgb=cap.rgb_hash(image),png=digest(png)))
            record = read(marker)
            with Image.open(png) as image:
                require(all(record[k]==v for k,v in info.items()) and record['png']==digest(png)
                        and image.mode=='RGB' and image.size==(1024,1024) and image.format=='PNG'
                        and record['rgb']==cap.rgb_hash(image), 'Changed native endpoint receipt or pixels')
            files[arm].append(png)
            records[arm].append(digest(marker))
    freeze(OUT/'fit120/generated.json',dict(**source, aliases=aliases,n=len(rows),weights=weights,rows=records,
           image_sha256={a:[digest(p) for p in ps] for a,ps in files.items()}),replay=not render)
    return files


def bank(rows, paths, arm, run, location, scorer, *, extract):
    path = location/(arm+'.npz')
    metadata = dict(run=run, arm=arm)
    if not path.is_file():
        require(extract, 'Missing physically extracted image feature bank')
        cap.midpoint.prepare_device()
        with cap.score_precision():
            cache_features(path,cap.ImageEvaluator(device='cuda',batch_size=8),rows,paths,scorer,metadata)
    sha = digest(path)
    array,_ = read_feature(path,rows,sha,dict(scorer,**metadata,image_hashes=[digest(p) for p in paths]))
    require(array.shape==(len(rows),2048) and array.dtype==np.float32 and np.isfinite(array).all(), 'Invalid FID bank')
    return array,sha


def scores_and_deletions(arrays, reference, labels):
    require(len(set(labels))==10 and len(reference)==len(labels) and
            all(a.shape==reference.shape for a in arrays.values()), 'Invalid paired FID groups')
    score = lambda idx: {k:gaussian_fid(v[idx],reference[idx]) for k,v in arrays.items()}
    return score(slice(None)), [score(labels!=g) for g in sorted(set(labels))]


def contrast(scores, deleted, left, right):
    delta = scores[left]-scores[right]
    draws = [d[left]-d[right] for d in deleted]
    error = float(np.sqrt(.9*np.square(draws-np.mean(draws)).sum()))
    margin = float(t.ppf(.975,9))*error
    return dict(delta=delta,deleted=draws,se=error,t95=[delta-margin,delta+margin])


def choose(scores, aliases):
    require(set(scores)==set(aliases)==set(FIT_ARMS) and np.isfinite(list(scores.values())).all()
            and all(scores[a]==scores[aliases[a]] for a in FIT_ARMS), 'Unmatched physical aliases or FIDs')
    winner = min(FIT_ARMS, key=scores.__getitem__)
    return winner, winner in ('half','full') and aliases[winner]==winner


def select(rows, weights, aliases, *, extract=False):
    files = train_rows(rows,weights,aliases)
    source = prior.OUT/'selection_features.npz'
    original = read(prior.OUT/'selection.json')
    require(original['features']==digest(source), 'Changed original fitting features')
    with np.load(source,allow_pickle=False) as f:
        require(f['ids'].tolist()==[r['id'] for r in rows], 'Changed fitting order')
        arrays = dict(stock=f['stock'], teacher=f['negative'])
        real = f['reference']
    hashes = {}
    run = digest(OUT/'fit120/generated.json')
    for arm in ('half','full'):
        if aliases[arm]==arm:
            arrays[arm],hashes[arm] = bank(rows,files[arm],arm,run,OUT/'fit120/features',
                                          read(OUT/'eval_protocol.json')['scorer'],extract=extract)
        else:
            arrays[arm] = arrays[aliases[arm]]
    labels = np.array([r['category'] for r in rows])
    scores,deleted = scores_and_deletions(arrays,real,labels)
    require(abs(scores['stock']-original['scores']['stock'])<1e-7 and
            abs(scores['teacher']-original['scores']['negative'])<1e-7, 'Old image FID120 failed verification')
    winner,advance = choose(scores,aliases)
    return freeze(OUT/'selection.json',dict(protocol=digest(OUT/'eval_protocol.json'),proposal=digest(OUT/'proposal.json'),
        rendered=run,source_features=digest(source),new_features=hashes,weights=weights,aliases=aliases,
        scores=scores,winner=winner,advance=advance,held_out_categories=sorted(set(labels)),deleted_scores=deleted,
        new_training_pngs=len(hashes)*len(rows)),replay=not extract,numbers=True)


def run(stage):
    torch.set_num_threads(4)
    register(replay=stage!='register')
    if stage=='register':
        return
    rows,spec,weights,aliases = inputs()
    if stage=='render120':
        train_rows(rows,weights,aliases,render=True)
        return
    selection = select(rows,weights,aliases,extract=stage=='select120')
    if stage=='verify120':
        freeze(OUT/'fit120/verified.json',dict(selection=digest(OUT/'selection.json'),
               proposal=digest(OUT/'proposal.json'),rendered=selection['rendered'],n=120,winner=selection['winner']))
    if stage in ('select120','verify120'):
        return
    import sana_ff_image_eval_ordinary as ordinary
    ordinary.run(stage,selection,spec)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','render120','select120','verify120','quality400','clock400','score400','verify400'))
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(args.stage)
