"""Fit PixArt's terminal rank32 with data-estimated shrinkage of the physical FID400 gradient."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import ROOT, load_pipeline, replace_layers
from pixart_fullpanel_fit import OUT as PARENT, prepare as fullpanel
from pixart_last_step_fit import LAYER, STATE, read, sha_tensor
from pixart_scale_fit import checked_prefixes
from pixart_terminal_gradient import checked_checkpoint, digest, load_tensors, record, save_tensors
from pixart_terminal_up import canonical_up, replay_up
from pixart_up_fit import FRACTIONS, RIDGE
from search_fid_features import fid_terms

OUT = ROOT/'results/pixart/fullpanel_shrunk_fid400_v1'


def direction(grads, second_moment, target_rms):
    n = len(grads)
    if n < 2 or not torch.isfinite(grads).all() or not torch.isfinite(second_moment).all():
        raise ValueError('Need finite gradients and second moment')
    eigen, basis = torch.linalg.eigh(second_moment)
    ridge = RIDGE * eigen.mean()
    if eigen[0] < -1.e-8*eigen[-1] or ridge <= 0:
        raise ValueError('Expected a nondegenerate activation second moment')
    projected = grads @ basis
    summed = projected.sum(0)
    total = summed.square().sum(0)
    dispersion = (projected-projected.mean(0)).square().sum((0,1))*n/(n-1)
    keep = (1-dispersion/total.clamp_min(torch.finfo(total.dtype).tiny)).clamp(0,1)
    raw = -(summed * (keep/(eigen+ridge))) @ basis.T
    output_rms = (((raw @ second_moment)*raw).sum()/raw.shape[0]).sqrt()
    if output_rms > 0:
        raw = raw*(target_rms/output_rms)
    return raw, dict(activation_eigenvalues=eigen.tolist(),gradient_sum_squared=total.tolist(),
        dispersion_estimate=dispersion.tolist(),shrinkage=keep.tolist(),retained=int(keep.count_nonzero()),
        pooled_dispersion_over_total=float(dispersion.sum()/total.sum()),
        largest_activation_pc_fraction_of_gradient_energy=float(total[-1]/total.sum()),
        ridge=float(ridge),effective_output_rms=float((((raw@second_moment)*raw).sum()/raw.shape[0]).sqrt()))


def prepare():
    rows, train, rank, real = fullpanel()
    parent = digest(PARENT/'design.json')
    old = read(PARENT/'design.json')['design']
    state = load_tensors(STATE/(LAYER+'.pt'))
    original = state['up'].bfloat16()
    if sha_tensor(original) != old['original_up_sha256']:
        raise ValueError('Parent logical weights changed')
    grads, moments, signatures = [], [], []
    filenames = [r['filename']+'.pt' for r in (rows[i] for i in train)]
    for i, filename in zip(train,filenames,strict=True):
        source = PARENT/'gradients'/filename
        data = checked_checkpoint(source,dict(id=rows[i]['id'],run=parent,original_up_sha256=sha_tensor(original)))
        gradients = data['gradient']
        if gradients.shape != original.shape or data['second_moment'].shape != (32,32):
            raise ValueError('Unexpected VJP shape')
        grads.append(gradients)
        moments.append(data['second_moment'])
        signatures.append(digest(source))
    vectors = torch.stack(grads).flatten(1).double()
    gram = vectors@vectors.T
    diagnosis = read(PARENT/'gradient_diagnostics.json')
    if diagnosis['design_sha256']!=parent or not torch.allclose(gram,gram.T):
        raise ValueError('Wrong parent gradients')
    # The source hash uses a hardware/thread-dependent BLAS reduction.
    # Check the recorded sum norm numerically and bind every gradient file by SHA instead.
    if not np.isclose(float(vectors.sum(0).norm()),diagnosis['statistics']['gradient_sum_norm'],rtol=1.e-10):
        raise ValueError('Source gradient total differs')
    rms = diagnosis['statistics']['equivalent_output_rms']
    update, stats = direction(vectors.reshape(-1,*original.shape),torch.stack(moments).double().mean(0),rms)
    plan = dict(parent_sha256=parent, source_diagnostics_sha256=digest(PARENT/'gradient_diagnostics.json'),
                gradient_sha256=signatures,settings=old['settings'],fractions=list(FRACTIONS),
                method='Project the per-prompt contributions to the full FID400 gradient along the 32 '
                       'activation eigenvectors. In each column shrink by positive part of one minus estimated '
                       'sum variance / squared norm of sum, then use original ridge inverse and output RMS.',
                assumption='Full-panel FID cotangents couple the rows. Column dispersion is a heuristic penalty.',
                rule='Pick minimum actual FID400 among the same five BF16 fractions as the parent. '
                     'Freeze before FID160. Compare with parent winner on the same prefixes. '
                     'Report candidate and original; 160 is developmental. Lower FID160 than original advances.',
                source={p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name('pixart_scale_fit.py'),
                      Path(__file__).with_name('pixart_terminal_up.py'))})
    registered = OUT/'design.json'
    if registered.exists():
        if read(registered)['design']!=plan:
            raise ValueError('Source of registered shrinkage study changed')
    else:
        if (OUT/'features').exists() or (OUT/'fit_selection.json').exists():
            raise ValueError('Expected registration before measuring candidate images')
        record(registered,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=plan),immutable=True)
    # Thread-count drift in LAPACK last bits does not change BF16, but the physical candidates must match.
    weights = [(original.double()+f*update).bfloat16().contiguous() for f in FRACTIONS]
    weights_id = [sha_tensor(w) for w in weights]
    report = OUT/'direction.json'
    if report.exists():
        if read(report)['physical_candidate_sha256']!=weights_id:
            raise ValueError('Physical steps changed')
    else:
        record(report,dict(design_sha256=digest(registered),physical_candidate_sha256=weights_id,statistics=stats),immutable=True)
    return rows,train,rank,real,original,weights


def fit(prepared):
    rows,train,rank,real,original,weights = prepared
    exclusive()
    pipe = load_pipeline('pixart')
    replace_layers(pipe.transformer,STATE,'native')
    pipe.transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    if not torch.equal(canonical_up(pipe),original):
        raise ValueError('Installed up differs from the registered original')
    ev = ImageEvaluator(device='cuda',batch_size=1)
    run = digest(OUT/'design.json')
    parent = digest(PARENT/'design.json')
    entries = checked_prefixes(rows,train,parent)

    @torch.no_grad()
    def features(weight,indices):
        if torch.equal(weight,original):
            return np.stack([entries[i][2] for i in indices])
        output = []
        wid = sha_tensor(weight)
        for i in indices:
            path, signature, _ = entries[i]
            cache = OUT/'features'/wid/path.name
            needed = dict(run=run,id=rows[i]['id'],weight=wid,capture_sha256=signature)
            if not cache.exists():
                _, feature = replay_up(pipe,load_tensors(path),weight,ev)
                save_tensors(cache,{**needed,'feature':torch.from_numpy(feature).reshape(2048)})
            output.append(checked_checkpoint(cache,needed)['feature'].numpy())
        return np.stack(output)

    trials = []
    for f,w in zip(FRACTIONS,weights,strict=True):
        score = fid_terms(features(w,train),real[train])['fid']
        trials.append(dict(fraction=f,fid=score,weight=sha_tensor(w)))
        print('SHRUNK FID400',trials[-1],flush=True)
    winner = min(range(len(trials)),key=lambda i: trials[i]['fid'])
    chosen = weights[winner]
    path = OUT/'frozen_up.safetensors'
    if not path.exists():
        tmp = path.with_suffix('.tmp')
        save_file({'original_up':original.clone(),'logical_up':chosen.clone()},str(tmp))
        tmp.replace(path)
    saved = load_file(str(path))
    if not torch.equal(saved['original_up'],original) or not torch.equal(saved['logical_up'],chosen):
        raise ValueError('Frozen shrinkage checkpoint changed')
    lock = dict(design_sha256=run,training=trials,fit_winner_index=winner,fraction=FRACTIONS[winner],
                checkpoint_sha256=digest(path))
    record(OUT/'fit_selection.json',lock,immutable=True)
    entries.update(checked_prefixes(rows,rank,parent))
    b = fid_terms(features(original,rank),real[rank])['fid']
    score = fid_terms(features(chosen,rank),real[rank])['fid']
    comparison = read(PARENT/'selection.json')
    if abs(comparison['rerank_baseline_fid']-b)>1.e-7:
        raise ValueError('Rerank original differs')
    record(OUT/'selection.json',dict(**lock,rerank_baseline_fid=b,rerank_fid=score,rerank_delta=score-b,
            versus_unshrunk_winner=score-comparison['rerank_fid'],run_independent=bool(score<b-1.e-6)),immutable=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    study=prepare()
    if not args.prepare:
        fit(study)
