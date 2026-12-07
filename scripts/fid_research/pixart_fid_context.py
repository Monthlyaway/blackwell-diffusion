"""Vary the companion generated images and real images independently in a PixArt FID gradient."""
from pathlib import Path

import numpy as np

from pixart_fid_cotangent import fid_cotangent
from pixart_fullpanel_fit import OUT as FIT, prepare
from pixart_last_step_fit import read
from pixart_shrunk_fid import OUT as SHRUNK
from pixart_terminal_gradient import checked_checkpoint, digest, record
from search_fid_features import fid_terms

OUT = FIT.parent / 'fid_context_gradient'
SEED = 20261207 + 1193


def load_training():
    rows, train, rerank, real = prepare()
    design = digest(FIT / 'design.json')
    freeze = read(SHRUNK / 'fit_selection.json')
    weight = freeze['training'][freeze['fit_winner_index']]['weight']
    generated, updated = [], []
    for i in train:
        row = rows[i]
        name = row['filename']
        base = checked_checkpoint(FIT / 'capture' / (name + '.baseline.pt'), dict(run=design, id=row['id']))
        if not base['exact_pipeline_PIL'] or not base['clean_features_checked_against_PNG']:
            raise ValueError('Unaudited baseline feature')
        changed = checked_checkpoint(SHRUNK / 'features' / weight / (name + '.pt'),
            dict(run=freeze['design_sha256'], id=row['id'], weight=weight, capture_sha256=base['capture_sha256']))
        generated.append(base['feature'].numpy().reshape(-1))
        updated.append(changed['feature'].numpy().reshape(-1))
    base, step = np.stack(generated), np.stack(updated)
    for x, j in [(base, 0), (step, freeze['fit_winner_index'])]:
        if abs(fid_terms(x, real[train])['fid'] - freeze['training'][j]['fid']) > 1.e-7:
            raise ValueError('Training endpoints differ from the registered selection')
    pool = np.setdiff1d(np.arange(len(rows)), train + rerank)
    return base, step - base, np.array([rows[i]['category'] for i in train]), real[pool], np.array([rows[i]['category'] for i in pool])


def ordered_by_category(categories, rng):
    return np.stack([rng.permutation(np.flatnonzero(categories == c)) for c in sorted(set(categories))])


def agreement(left, right, displacement):
    def cos(x, y):
        denominator = np.linalg.norm(x) * np.linalg.norm(y)
        if denominator == 0:
            raise ValueError('Undefined feature-gradient cosine')
        return float((x * y).sum() / denominator)

    a, b = ((g * displacement).sum(axis=1) for g in (left, right))
    return dict(cosine=cos(left, right), endpoint_slope_cosine=cos(a, b),
                row_slope_sign_agreement=float(np.mean(np.sign(a) == np.sign(b))),
                relative_rms_squared=float(2 * np.square(left-right).sum() /
                                           (np.square(left).sum() + np.square(right).sum())))


def run():
    base, change, labels, reference, real_labels = load_training()
    rng = np.random.default_rng(SEED)
    trials = []
    # The four cells share the same query rows. Both instances of each context
    # are disjoint, with an equal count per MJHQ category. No validation rows.
    for rep in range(24):
        gen_order = ordered_by_category(labels, rng)
        ref_order = ordered_by_category(real_labels, rng)
        query = gen_order[:, :2].ravel()
        for ng, nr in [(80, 80), (160, 80), (80, 160), (160, 160)]:
            q, companions, refs = 2, (ng - len(query)) // 10, nr // 10
            fixed = []
            for a in range(2):
                more = gen_order[:, q + a*companions:q + (a+1)*companions].ravel()
                indices = np.concatenate([query, more])
                for b in range(2):
                    targets = ref_order[:, b*refs:(b+1)*refs].ravel()
                    _, grad = fid_cotangent(base[indices], reference[targets])
                    # Match per-image weight across different generated sample counts.
                    fixed.append(ng * grad[:len(query)])
            pairs = dict(real_only=[(0, 1), (2, 3)], generated_only=[(0, 2), (1, 3)],
                         both=[(0, 3), (1, 2)])
            for role, edges in pairs.items():
                values = [agreement(fixed[i], fixed[j], change[query]) for i, j in edges]
                trials.append(dict(repetition=rep, ng=ng, nr=nr, varied=role,
                                   **{k:np.mean([v[k] for v in values]) for k in values[0]}))
    summary = []
    for ng, nr, role in sorted({(r['ng'], r['nr'], r['varied']) for r in trials}):
        subset = [r for r in trials if (r['ng'], r['nr'], r['varied']) == (ng, nr, role)]
        stats = {k:np.quantile([r[k] for r in subset], [.1,.5,.9]).tolist()
                 for k in ('cosine', 'endpoint_slope_cosine', 'row_slope_sign_agreement', 'relative_rms_squared')}
        summary.append(dict(ng=ng, nr=nr, varied=role, p10_p50_p90=stats))
    record(OUT / 'study.json', dict(seed=SEED, source_sha256=digest(Path(__file__)),
        fit_sha256=digest(FIT / 'design.json'), candidate_fit_sha256=digest(SHRUNK / 'fit_selection.json'),
        scope='20 fixed query images for each two-by-two comparison. The 400 baseline and updated feature pairs '
              'come from the FID fit set; the 440 real reference rows exclude fit400 and development160. '
              'Gradients are clean-FID derivatives in Inception feature coordinates. Endpoint slopes project onto '
              'observed finite feature displacements of the existing shrinkage winner, fitted on these same rows. '
              'Quantiles describe overlapping resamples, not independent uncertainty intervals.',
        summary=summary, trials=trials), immutable=True)


if __name__ == '__main__':
    run()
