"""Estimate native-run repeat noise and best-of-five FID200 optimism on the actual K/V search."""
from pathlib import Path

import numpy as np
from scipy.linalg import svdvals

from paired_fid_sensitivity import feature_data
from pixart_fid_kid_panel400 import orders
from pixart_last_step_fit import read
from pixart_last_step_paired2000 import objhash
from pixart_terminal_gradient import record
from search_fid_features import ROOT, digest, fid_terms


PIX = ROOT / 'results/pixart'
STUDY = PIX / 'masked_kv_fid_v1'
OLD = PIX / 'fid_bias_v2'
OUT = PIX / 'masked_kv_fid200_noise'


class FixedPanel:
    """Score a row-wise selection from multiple actual trajectories against the same real rows."""
    def __init__(self, banks, real):
        self.n = len(real)
        real = np.array(real, dtype=np.float64)
        flat = np.array(banks, dtype=np.float64).reshape(-1, real.shape[1])
        if self.n < 2 or any(x.shape != real.shape for x in banks):
            raise ValueError('All arms must match the reference panel shape')
        self.ix = np.arange(self.n)
        self.xx = flat @ flat.T
        self.xr = flat @ real.T
        self.r_mean_sq = np.square(real.mean(0)).sum()
        self.r_trace = np.square(real-real.mean(0)).sum() / (self.n-1)

    def fid(self, labels):
        idx = np.asarray(labels) * self.n + self.ix
        xy = self.xr[idx]
        xx = self.xx[np.ix_(idx, idx)]
        m2 = xx.mean()
        x_trace = (xx.trace() - self.n*m2) / (self.n-1)
        mterm = m2 - 2*xy.mean() + self.r_mean_sq
        centered = xy - xy.mean(0) - xy.mean(1, keepdims=True) + xy.mean()
        root = svdvals(centered, check_finite=False).sum() / (self.n-1)
        return float(mterm + x_trace + self.r_trace - 2*root)


def load_inputs(plan):
    if any(digest(ROOT/k) != h for k,h in plan['source'].items()):
        raise ValueError('A registered input changed')
    arms = plan['arms']
    n = plan['n']
    rows = read(STUDY/'search200.json')
    study = read(STUDY/'protocol.json')
    receipt = read(STUDY/'selection.json')
    execution = read(STUDY/'search/execution.json')
    old_gen = OLD/'confirm/bias_+0.0000'
    old_rows = read(old_gen/'manifest.json')
    old_cfg = read(old_gen/'config.json')
    historical = read(OLD/'design.json')
    sig = digest(STUDY/'search/execution.json')
    if (rows != old_rows[:n] or len(rows) != n or len(old_rows) != 400
            or old_cfg['strength'] != 0 or old_cfg['design_sha256'] != digest(OLD/'design.json')
            or historical['source_sha256'] != study['source_config_sha256']
            or execution['native_config_sha256'] != study['source_config_sha256']
            or execution['arms'] != arms or receipt['aliases'] != {a:a for a in arms}
            or receipt['run'] != sig or receipt['n'] != n):
        raise ValueError('Expected a registered matched five-arm search and old native zero')
    schedule = orders(rows, arms, 'masked-kv/search')
    if receipt['order_sha256'] != objhash(schedule):
        raise ValueError('Unrecognized search schedule')
    hashes = []
    receipts = []
    for r in rows:
        path = STUDY/'search/rows'/(r['filename']+'.json')
        row = read(path)
        if row['order'] != schedule[r['id']] or row['id'] != r['id'] or row['seed'] != r['seed'] or row['run'] != sig:
            raise ValueError('Unrecognized realized search slot')
        hashes.append(digest(path))
        receipts.append(row)
    if objhash(hashes) != receipt['ordered_receipts_sha256']:
        raise ValueError('Realized search receipt chain failed')

    def bank(path, baseline_rows, policy, extra, hashes):
        ids, x, source = feature_data(path)
        if (ids.tolist() != [r['id'] for r in baseline_rows] or x.shape != (len(ids), 2048)
                or any(source[k] != v for k,v in {**policy, **extra}.items())
                or source['image_hashes'] != hashes):
            raise ValueError(f'Feature identity failed for {path}')
        return x

    banks = {}
    real_hashes = [digest(Path(r['reference_image'])) for r in old_rows]
    for a in ['reference', *arms]:
        path = STUDY/'search/features'/(a+'.npz')
        if digest(path) != receipt['feature_sha256'][a]:
            raise ValueError(f'Frozen feature hash differs for {a}')
        image_hashes = real_hashes[:n] if a=='reference' else [v['images'][a] for v in receipts]
        banks[a] = bank(path, rows, study['scorer'], dict(source=a, run=sig,
                        ordered_receipts_sha256=receipt['ordered_receipts_sha256']), image_hashes)
    old_hashes = [digest(old_gen/'images'/(r['filename']+'.png')) for r in old_rows]
    old = bank(old_gen/'features.npz', old_rows, study['scorer'], dict(source='pixart native',
               config_sha256=digest(old_gen/'config.json')), old_hashes)
    ref_old = bank(OLD/'confirm/real.npz', old_rows, study['scorer'], {}, real_hashes)
    old_fid400 = read(OLD/'confirmation.json')['scores']['0.0']['fid']
    if abs(fid_terms(old, ref_old)['fid']-old_fid400)>1e-7:
        raise ValueError('Previously measured zero FID400 differs')
    # Both caches bind the very same JPEG bytes and scorer settings. Report the
    # small extraction drift separately; score all arms against the current bank.
    diff = ref_old[:n].astype(np.float64)-banks['reference']
    reference_repeat = dict(max_abs=float(np.abs(diff).max()), differing_elements=int(np.count_nonzero(diff)),
                            old_zero_fid_change_with_old_vs_current_reference=(
                                fid_terms(old[:n],ref_old[:n])['fid']-fid_terms(old[:n],banks['reference'])['fid']))
    new_hashes = [v['images']['svd32'] for v in receipts]
    return rows, banks, old[:n], receipt, schedule, sum(a==b for a,b in zip(old_hashes[:n],new_hashes,strict=True)), reference_repeat


def slot_arrays(rows, arms, schedule):
    """Index which arm was (or will be) evaluated in each row and generation slot."""
    out = np.array([[arms.index(k) for k in schedule[r['id']]] for r in rows])
    if not (np.sort(out,axis=1) == np.arange(len(arms))).all():
        raise ValueError('Incomplete physical arms')
    return out


def run():
    plan = read(OUT/'design.json')
    rows, banks, old, receipt, schedule, png_equal, reference_repeat = load_inputs(plan)
    arms, seed, n = plan['arms'], plan['seed'], plan['n']
    real = banks.pop('reference')
    pool = [banks[a] for a in arms]+[old]
    score = FixedPanel(pool, real)
    direct = [fid_terms(x, real)['fid'] for x in pool]
    constants = [score.fid(np.full(n,j)) for j in range(len(pool))]
    if (not np.allclose(constants,direct,atol=1e-7,rtol=0) or
            not np.allclose(direct[:-1], [receipt['scores'][a]['fid'] for a in arms],atol=1e-7,rtol=0)):
        raise ArithmeticError('Optimized selector failed its independent full FID check')
    distances = {}
    for a in arms:
        distances[a] = {}
        for name,base in [('current_zero',banks['svd32']),('old_zero',old)]:
            d = np.linalg.norm(banks[a].astype(np.float64)-base,axis=1)
            distances[a][name] = dict(median_l2=float(np.median(d)),rms_l2=float(np.sqrt(np.mean(d*d))))

    # Preserve the physical trajectory in each observed ordinal slot. Change the
    # slot-to-label assignment using the same class of balanced schedules.
    original = slot_arrays(rows, arms, schedule)
    def reassign(positions):
        return np.take_along_axis(original, np.argsort(positions,axis=1),axis=1)
    if not np.all(reassign(original) == np.arange(len(arms))):
        raise ArithmeticError('Realized order must reproduce every observed candidate')
    rng = np.random.default_rng(seed)
    null = []
    for trial in range(plan['reassign_draws']):
        shuffled = orders(rows, arms, f'masked-kv/noise/{seed}/{trial}')
        assigned = reassign(slot_arrays(rows, arms, shuffled))
        scores = [score.fid(ix) for ix in assigned.T]
        if trial == 0:
            direct_shuffle = [fid_terms(np.stack([pool[v][i] for i,v in enumerate(ix)]),real)['fid'] for ix in assigned.T]
            if not np.allclose(scores,direct_shuffle,atol=1e-7,rtol=0):
                raise ArithmeticError('Relabeled FID differs from scoring selected images directly')
        null.append(scores[0]-min(scores))
    actual = direct[0]-min(direct[:-1])
    null = np.array(null)
    p = float((1+np.count_nonzero(null>=actual-1e-9))/(1+len(null)))
    swaps = []
    old_id = len(arms)
    for _ in range(plan['swap_draws']):
        which = rng.integers(2,size=n)*old_id
        swaps.append(score.fid(which)-score.fid(old_id-which))
    # Swapping the two group labels leaves their zero-parameter law unchanged.
    symmetric = np.r_[swaps, -np.array(swaps)]
    result = dict(source_sha256=digest(Path(__file__)),design_sha256=digest(OUT/'design.json'),
                  selection_sha256=digest(STUDY/'selection.json'),n=n,winner=receipt['selected'],
                  observed={**dict(zip(arms,direct[:-1],strict=True)), 'old_svd32':direct[-1]},
                  repeat=dict(current_minus_old=direct[0]-direct[-1], same_png_count=png_equal, reference_repeat=reference_repeat,
                              draws=len(swaps),symmetric_null_rms=float(np.sqrt(np.mean(symmetric*symmetric))),
                              symmetric_null_central95=np.quantile(symmetric,[.025,.975]).tolist()),
                  feature_displacement=distances,
                  best_of_five=dict(observed_advantage=actual,draws=len(null),conditional_mean=float(null.mean()),
                                    conditional_median=float(np.median(null)),conditional_p95=float(np.quantile(null,.95)),
                                    one_sided_add_one_tail=p),
                  limitations=plan['scope'], distances_definition='Per-prompt Euclidean distance between actual clean Inception features.',
                  per_draw=dict(best_advantage=null.tolist(), same_weight_swap_delta=swaps))
    record(OUT/'noise.json',result,immutable=True)
    print({k:result[k] for k in ('winner','observed','repeat','best_of_five')},flush=True)


if __name__=='__main__':
    run()
