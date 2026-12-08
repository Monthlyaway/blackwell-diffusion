"""Replay frozen T5 gain decisions on verified ordinary FLUX unit and challenger PNG features."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from flux_context_gain import (DIRS, DONOR, OUT, PANELS, ROOT, TRAIN, array_hash, check_fold, comparison,
                               dev_bank, digest, gather, policy, read, read_weights, require, save, schnell_bank)
from sana_budget_fid_math import FixedReference
from verify_deployment_table import gaussian_fid


def mask_for_winner(winner, adaptive):
    require(winner in ('unit','challenger','adaptive'), 'Unrecognized fit')
    if winner == 'adaptive':
        return adaptive
    return np.full(len(adaptive),winner == 'challenger',dtype=bool)


def certify(selection):
    p = OUT/'protocol.json'
    require(selection['protocol_sha256'] == digest(p), 'Changed protocol')
    for f,sha in read(p)['sources'].items():
        require(digest(ROOT/f) == sha, 'Changed fit input at '+f)


def route(model):
    selection = read(OUT/'selection.json')
    certify(selection)
    params = selection['models'][model]
    rows = read(PANELS[model])
    ids = [r['id'] for r in rows]
    training = read(TRAIN)
    for key in ('id','prompt','reference_image'):
        require(len({r[key] for r in rows}) == len(rows) and
                {r[key] for r in rows}.isdisjoint({r[key] for r in training}), 'Overlapping panel or duplicate '+key)
    w,b,info = read_weights(model,full=False)
    require(info == params['checkpoint'], 'Deployment context tensor or model mismatch')
    mean,h,clip,proof = gather(model,rows,w,b,info)
    err,cost = check_fold(mean,h,params['fit']['model'],params['folded'])
    adaptive = cost<0
    selected = mask_for_winner(params['fit']['winner'],adaptive)
    old = read(DONOR[model]/'selection.json')
    clip_mask = policy.predict((old['local'] if model == 'schnell' else old)['model'],clip)
    result = dict(selection=digest(OUT/'selection.json'), manifest=digest(PANELS[model]),
                  implementation=digest(Path(__file__)),conditions=proof,ids=ids,maximum_fold_error=err,
                  predicted_cost=cost.tolist(),adaptive=adaptive.tolist(),selected=selected.tolist(),
                  clip_adaptive=clip_mask.tolist(),winner=params['fit']['winner'])
    if model == 'schnell':
        wd,bd,devinfo = read_weights('dev', full=False)
        require(devinfo == selection['models']['dev']['checkpoint'], 'Different dev checkpoint projection')
        md,hd,cd,pd = gather('dev',rows,wd,bd,devinfo)
        result['paired_dev_conditions'] = pd
        result['cross_model'] = {k:comparison(a,b) for k,a,b in zip(('mean_t5','projected_t5','pooled_clip'),
                                   (md,hd,cd),(mean,h,clip),strict=True)}
    save(OUT/f'routes_{model}.json', result)
    return result


def paired_panels(arms,reference,seed):
    """Score every arm once per deletion. The two centered covariance factors also permit direct SVD checks."""
    n = len(reference)
    groups = np.random.default_rng(seed).permutation(n).reshape(8,-1)
    keep = [np.ones(n,dtype=bool)]+[~np.isin(np.arange(n),omit) for omit in groups]
    panels = []
    for mask in keep:
        rows = np.arange(int(mask.sum()))
        ref = FixedReference(reference[mask])
        panels.append({arm:ref.bind(features[mask]).fid(rows) for arm,features in arms.items()})
    full = panels[0]
    independent = {a:gaussian_fid(x,reference) for a,x in arms.items()}
    err = max(abs(full[a]-independent[a]) for a in full)
    require(err < 1e-7, 'Gram and SVD FID differ')
    comparisons = {}
    for a in ('adaptive','selected'):
        for b in arms:
            if b in ('adaptive','selected'):
                continue
            delta = full[a]-full[b]
            draws = np.array([panel[a]-panel[b] for panel in panels[1:]])
            se = draws.std(ddof=1)*(len(groups)-1)/np.sqrt(len(groups))
            radius = se*t.ppf(.975,len(groups)-1)
            comparisons[a+'_minus_'+b] = dict(delta=delta, deleted=draws.tolist(), se=float(se),
                                              approximate_t95=[float(delta-radius),float(delta+radius)])
    return dict(n=n, scores=full, paired=comparisons, groups=groups.tolist(),seed=seed,
                max_gram_vs_svd_error=err)


def evaluate(model):
    routes = route(model)
    old = DONOR[model]
    donor = read(old/'outcome.json')
    require(donor['selection'] == digest(old/'selection.json'), 'Different donor selection')
    if model == 'schnell':
        require(read(old/'verification.json')['outcome'] == digest(old/'outcome.json'), 'Unverified schnell donor')
        ids,bank = schnell_bank('holdout',donor['sources'],len(routes['ids']))
    else:
        ids,bank = dev_bank('holdout',donor['sources'])
    require(routes['ids'] == ids,'Holdout source IDs mismatch')
    from_disk = read(old/'holdout_sources.json')
    rows = read(PANELS[model])
    unique_images = set()
    for row,proof in zip(rows,from_disk['rows'],strict=True):
        require(proof['seed'] == row['seed'] and (ROOT/proof['images']['reference']['image']).resolve() ==
                Path(row['reference_image']).resolve(), 'Holdout seed or JPEG differs')
        for arm,item in proof['images'].items():
            p = ROOT/item['image']
            require(digest(p) == item['image_sha256'] and p not in unique_images and
                    p.suffix == ('.jpg' if arm=='reference' else '.png'), 'Invalid physical image at '+str(p))
            unique_images.add(p)
    require(routes['conditions']['pooled_sha256'] == array_hash(bank['pooled_clip']),
            'Archived CLIP vectors differ from source cache')
    arms = {k:bank[k] for k in ('unit','challenger','official') if k in bank}
    counts = {}
    for name in ('adaptive','selected','clip_adaptive'):
        mask = np.asarray(routes[name],dtype=bool)
        arms[name] = np.where(mask[:,None],bank['challenger'],bank['unit'])
        counts[name] = int(mask.sum())
    res = paired_panels(arms,bank['reference'],20261206 if model=='schnell' else 20261208)
    signed = donor['scores'] if model=='schnell' else donor['scores']['matched_real128']
    for arm in ('unit','challenger','clip_adaptive'):
        source = ('local_adaptive' if model=='schnell' else 'adaptive') if arm=='clip_adaptive' else arm
        require(abs(res['scores'][arm]-signed[source]) < 1e-7,'Previous independent score differs at '+arm)
    if 'official' in arms:
        require(abs(res['scores']['official']-signed['official']) < 1e-7,'Previous official score differs')
    res.update(selection=digest(OUT/'selection.json'), routes=digest(OUT/f'routes_{model}.json'),
               donor_outcome=digest(old/'outcome.json'),donor_sources=donor['sources'], physical_images=len(unique_images),
               counts=counts,winner=routes['winner'], new_images=0,
               conditional_latency=None)
    save(OUT/f'outcome_{model}.json',res)
    print(json.dumps({k:res[k] for k in ('scores','counts','paired')},indent=2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('evaluate-schnell','routes-dev','evaluate-dev'))
    stage = cli.parse_args().stage
    if stage == 'routes-dev':
        route('dev')
    else:
        evaluate(stage.split('-')[1])
