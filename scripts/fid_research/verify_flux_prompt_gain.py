"""Reproduce exported FLUX prompt-policy FIDs from the compact CPU archives and source hashes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from flux_prompt_response import folds, predict
from verify_deployment_table import gaussian_fid

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/flux_dev/prompt_gain_fid_v1'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(test, error):
    if not test:
        raise ValueError(error)


def open_bank(split, expected):
    proof = OUT/(split+'_sources.json')
    require(digest(proof) == expected, 'Changed source receipt')
    source = read(proof)
    path = ROOT/source['archive']
    require(digest(path) == source['archive_sha256'], 'Changed compact features')
    with np.load(path, allow_pickle=False) as data:
        bank = {k:data[k] for k in data.files}
    ids = bank.pop('ids').tolist()
    require(ids == [r['id'] for r in source['rows']] and len(set(ids)) == len(ids) == 128,
            'Wrong source order or population')
    require(set(bank) == {'unit','challenger','reference','pooled_clip'}, 'Missing native arm or prompt condition')
    for i,row in enumerate(source['rows']):
        for arm,matrix in bank.items():
            sha = row['embedding_sha256'] if arm == 'pooled_clip' else row['images'][arm]['feature_sha256']
            require(hashlib.sha256(matrix[i].tobytes()).hexdigest() == sha, 'Row feature hash changed at '+row['id'])
    return ids, bank


def prior():
    reg = read(OUT/'protocol.json')['plan']
    fit = read(OUT/'selection.json')
    require(fit['protocol'] == digest(OUT/'protocol.json'), 'Changed registered fit')
    real = ROOT/'results/fid_protocol/real_fit2500/features.npz'
    require(digest(real) == reg['real2500'], 'Wrong large real reference')
    with np.load(real,allow_pickle=False) as archive:
        return fit, archive['features']


def cross_fit_check(fit, large):
    ids,bank = open_bank('train',fit['sources'])
    assignment = np.asarray(fit['folds'])
    require(np.array_equal(assignment,folds(ids)), 'Different cross-fitting fold assignments')
    mask = np.asarray(fit['oof_predicted_cost']) < 0
    ordered = np.where(mask[:,None],bank['challenger'],bank['unit'])
    scores = {arm:gaussian_fid(x,large) for arm,x in [('unit',bank['unit']),('challenger',bank['challenger']),('adaptive',ordered)]}
    errors = [abs(v-fit['oof_scores'][k]) for k,v in scores.items()]
    require(max(errors) < 1e-7 and min(scores,key=scores.get)==fit['winner'] and int(mask.sum())==fit['oof_challenger_count'],
            'Scored out-of-fold route or winner differs')
    # Independently counterfactually substitute one prompt from each fold in both full endpoint banks.
    for g in sorted(set(assignment)):
        i = np.flatnonzero(assignment == g)[0]
        for a,b,record,sign in [('unit','challenger','forward_delta',1),('challenger','unit','reverse_delta',-1)]:
            x = bank[a].copy()
            x[i] = bank[b][i]
            delta = sign*(gaussian_fid(x,large) - scores[a])
            errors.append(abs(delta-fit[record][i]))
    require(max(errors)<1e-7, 'Physical replacement FID differs from sample-Gram solution')
    return dict(rows=len(ids), oof_challenger=int(mask.sum()), winner=fit['winner'], scores=scores,
                replacements_checked=8, maximum_error=max(errors))


def holdout_check(fit, large):
    end = read(OUT/'outcome.json')
    ids,bank = open_bank('holdout',end['sources'])
    require(end['routes'] == digest(OUT/'holdout_routes.json') and end['selection'] == digest(OUT/'selection.json'),
            'Changed frozen routes or fit')
    receipt = read(OUT/'holdout_routes.json')
    adaptive = predict(fit['model'],bank['pooled_clip'])
    mask = adaptive if fit['winner']=='adaptive' else np.full(len(ids), fit['winner']=='challenger', dtype=bool)
    require(receipt['ids']==ids and receipt['adaptive_challenger']==adaptive.tolist()
            and receipt['selected_challenger']==mask.tolist(), 'Routing from pooled text differs')
    arms = dict(unit=bank['unit'], challenger=bank['challenger'],
                adaptive=np.where(adaptive[:,None],bank['challenger'],bank['unit']),
                selected=np.where(mask[:,None],bank['challenger'],bank['unit']))
    errors = []
    for name,reference in [('matched_real128',bank['reference']),('fixed_real2500',large)]:
        actual = {k:gaussian_fid(x,reference) for k,x in arms.items()}
        errors.extend(abs(v-end['scores'][name][k]) for k,v in actual.items())
    require(max(errors)<1e-7,'Independent held-out FID differs')
    return dict(rows=len(ids), selected_challenger=int(mask.sum()), winner=fit['winner'], maximum_error=max(errors))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('split',choices=('train','holdout'))
    stage = cli.parse_args().split
    fit,real = prior()
    result = cross_fit_check(fit,real) if stage=='train' else holdout_check(fit,real)
    print(json.dumps(result,indent=2,allow_nan=False))
