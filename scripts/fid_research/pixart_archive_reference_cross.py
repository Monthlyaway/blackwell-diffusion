"""Cross the PixArt FID32 screen and holdout image populations, using only distributed features."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from statistics import median

import numpy as np

from verify_deployment_table import ROOT, gaussian_fid


PARENT = ROOT / 'results/pixart/archive_screen_fid_v1'
FOLLOWUP = PARENT / 'followup96'
OUT = FOLLOWUP / 'reference_cross.json'
PICK, REWARD, BASE = 'i3_reference_mixed_selected', 'i2_discrete_ff_out', 'svd_iter_r32'
ARMS = (PICK, REWARD, BASE)


def read(path):
    return json.loads(path.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def checked(path, expected):
    with path.open('rb') as stream:
        check(hashlib.file_digest(stream, 'sha256').hexdigest() == expected, f'Changed bytes at {path}')
    return path


def ordered_bank(path, rows):
    with np.load(path, allow_pickle=False) as data:
        check(data['ids'].tolist() == [r['id'] for r in rows], f'Changed ordering at {path}')
        return data['features']


def panel(x, real):
    mean = (x.mean(axis=0, dtype=np.float64) - real.mean(axis=0, dtype=np.float64))
    mean_term = float(mean @ mean)
    fid = gaussian_fid(x, real)
    return dict(fid=fid, mean=mean_term, covariance=fid-mean_term)


def partition(rows):
    order = sorted(range(len(rows)), key=lambda i: (rows[i]['category'], rows[i]['id']))
    return [np.array(sorted(order[i::3])) for i in range(3)]


def analyze():
    completed = read(FOLLOWUP / 'completion.json')
    scores = read(checked(FOLLOWUP / 'result.json', completed['result_sha256']))
    clock = read(checked(FOLLOWUP / 'latency.json', scores['latency_sha256']))
    protocol = read(PARENT / 'protocol.json')
    spec = read(checked(FOLLOWUP / 'protocol.json', completed['run']))
    extraction = read(PARENT / 'extraction.json')
    screen, holdout = protocol['screen_rows'], protocol['validation_rows']
    check(len(screen) == 32 and len(holdout) == 96 and len({r['id'] for r in screen+holdout}) == 128,
          'Unexpected screen/holdout populations')
    checked(PARENT / 'protocol.json', spec['parent_sha256']['protocol'])
    check(all(median(r['seconds'] for r in clock['samples'][arm]) == scores['median_seconds'][arm]
                  for arm in ARMS), 'Timing or source population changed')
    old, new = {}, {}
    for arm in ('reference', *ARMS):
        src = extraction['reference'] if arm == 'reference' else extraction['arms'][arm]
        old[arm] = ordered_bank(checked(ROOT / src['feature'], src['feature_sha256']), screen)
    with np.load(checked(PARENT / 'validation96.npz', scores['donor_npz_sha256']), allow_pickle=False) as donor:
        check(donor['ids'].tolist() == [r['id'] for r in holdout], 'Unaligned donor')
        for arm in ('reference', REWARD, BASE):
            new[arm] = donor[arm]
    new[PICK] = ordered_bank(checked(FOLLOWUP / 'features' / (PICK+'.npz'), scores['feature_sha256']), holdout)
    for bank, n in ((old,32), (new,96)):
        check(all(v.shape == (n,2048) and v.dtype == np.float32 and np.isfinite(v).all() for v in bank.values()),
              'Expected finite float32 Clean-Inception features')
    groups = partition(holdout)
    banks = {'screen32': old}
    for i, ix in enumerate(groups):
        banks[f'hold32_{i+1}'] = {a: v[ix] for a,v in new.items()}
    banks['hold96'] = new
    cells = {g:{r:{a:panel(generated[a], reference['reference']) for a in ARMS}
                for r, reference in banks.items()} for g, generated in banks.items()}
    screen_scores = read(checked(PARENT/'selection.json', spec['parent_sha256']['selection']))['measured']
    for a in ARMS:
        check(abs(cells['screen32']['screen32'][a]['fid']-screen_scores[a]['fid32']) < 1e-7 and
              abs(cells['hold96']['hold96'][a]['fid']-scores['scores'][a]) < 1e-7,
              'Matched diagonal differs from published FID')

    # Compare the change of either operand alone at equal N. Average the two possible swap orders
    # to allocate the interaction symmetrically. Keep matched-prompt and crossed-prompt cells visible.
    def delta(g, r, control):
        return cells[g][r][PICK]['fid'] - cells[g][r][control]['fid']

    swaps = {}
    for control in (BASE, REWARD):
        detail = []
        for i in range(1,4):
            s, h = 'screen32', f'hold32_{i}'
            ss, hs, sh, hh = (delta(g,r,control) for g,r in ((s,s),(h,s),(s,h),(h,h)))
            generated = ((hs-ss)+(hh-sh))/2
            reference = ((sh-ss)+(hh-hs))/2
            check(abs(generated+reference-(hh-ss)) < 1e-9, 'Swap attribution failed to close')
            detail.append(dict(fold=i, screen=ss, holdout=hh, generated_swap=generated,
                               reference_swap=reference, interaction=hh-hs-sh+ss))
        swaps[control] = dict(folds=detail, average={k:float(np.mean([r[k] for r in detail]))
                               for k in ('screen','holdout','generated_swap','reference_swap','interaction')})
    return dict(methods=list(ARMS), result_sha256=completed['result_sha256'],
                hold32_ids=[[holdout[i]['id'] for i in ix] for ix in groups],
                cells=cells, equal_n_paired_swaps=swaps,
                interpretation='Rows are generated populations, columns are real populations. Matched 32-image '
                               'holdout folds are disjoint. Off-diagonal cells intentionally break prompt matching. '
                               'The symmetric swaps describe observed datasets conditional on selecting the FID32 '
                               'winner. They are not population effects or uncertainty intervals.')


if __name__ == '__main__':
    result = analyze()
    with NamedTemporaryFile('w', dir=OUT.parent, delete=False) as pending:
        json.dump(result, pending, indent=2, allow_nan=False)
        pending.write('\n')
    Path(pending.name).replace(OUT)
    print(json.dumps({k:v['average'] for k,v in result['equal_n_paired_swaps'].items()}, indent=2))
