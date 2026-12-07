"""Score the frozen reconstruction-constrained PixArt up matrix on identical native prefixes."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from scipy.stats import t
import torch

from benchmark_frozen_runs import exclusive
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import load_pipeline, replace_layers
from cubic_kid import CubicKID
from pixart_large_real_fit import CACHE, OUT as LARGE, PARENT, REAL, STATE, prepare, real_bank
from pixart_large_real_kid_fit import OUT as KID_FIT
from pixart_last_step_fit import read, sha_tensor
from pixart_reconstruction_ellipsoid import OUT as LOCAL
from pixart_scale_fit import checked_prefixes
from pixart_terminal_gradient import checked_checkpoint, digest, load_tensors, record, save_tensors
from pixart_terminal_up import canonical_up, replay_up
from search_fid_features import fid_terms

OUT = LOCAL / 'image_replay'
GROUPS = 8
SEED = 20261207


def frozen():
    protocol = read(LOCAL / 'protocol.json')['design']
    train = read(LOCAL / 'training.json')
    diag = read(LOCAL / 'diagnostic.json')
    weight_file = LOCAL / 'frozen_up.safetensors'
    weights = load_file(str(weight_file))
    original, weight = weights['original_up'], weights['logical_up']
    original_id, chosen_id = sha_tensor(original), sha_tensor(weight)
    if (train['selected'] != diag['selected'] or diag['selected'] != 'constrained_half'
            or diag['protocol_sha256'] != train['protocol_sha256'] or diag['protocol_sha256'] != digest(LOCAL / 'protocol.json')
            or diag['training_sha256'] != digest(LOCAL / 'training.json')
            or diag['checkpoint_sha256'] != train['selected_artifact_sha256'] or diag['checkpoint_sha256'] != digest(weight_file)
            or chosen_id != diag['selected_up_sha256'] or chosen_id != train['physical'][diag['selected']]['logical_up_sha256']
            or original_id != protocol['original_up_sha256'] or original_id != read(PARENT / 'design.json')['design']['original_up_sha256']
            or any(w.shape != (1152, 32) or w.dtype != torch.bfloat16 or not torch.isfinite(w).all() for w in weights.values())):
        raise ValueError('Inconsistent frozen local candidate or original native up matrix')
    design = dict(local_diagnostic_sha256=digest(LOCAL / 'diagnostic.json'), local_training_sha256=diag['training_sha256'],
                  checkpoint_sha256=diag['checkpoint_sha256'], original_up_sha256=original_id, chosen_up_sha256=chosen_id,
                  fullpanel_sha256=digest(PARENT / 'design.json'), fit_manifest_sha256=digest(PARENT / 'fit_manifest.json'),
                  dev_manifest_sha256=digest(PARENT / 'rerank_manifest.json'), reference_sha256=digest(CACHE),
                  prior_baselines_sha256={d.name:digest(d / 'selection.json') for d in (LARGE, KID_FIT)},
                  decision='Use the single BF16 up matrix frozen by the native reconstruction diagnostic. No fit on replayed images.',
                  scores='Exact sample FID and unscaled unbiased cubic KID using all pairs, for 400 fit and 160 development '
                         'prefixes against their matched real images and against the same 2500-real training bank. '
                         'Development is shared with previous studies. These are terminal image replays and carry no deployment timing.',
                  uncertainty='For each development score report constrained minus original SVD32. Eight paired equal delete groups '
                              'from numpy default_rng(20261207).permutation(160). Delete the generated pairs and matched reference '
                              'together. Keep all fixed training references for the large-bank scores. Approximate t(7) intervals.',
                  implementation={p.name:digest(p) for p in (Path(__file__), Path(__file__).with_name('cubic_kid.py'),
                      Path(__file__).with_name('pixart_terminal_up.py'), Path(__file__).with_name('pixart_scale_fit.py'),
                      Path(__file__).parent.parent / 'search_fid_features.py')})
    record(OUT / 'design.json', design, immutable=True)
    return original, weight


def scores(candidate, original, reference, kernel):
    a = dict(fid=fid_terms(candidate, reference)['fid'], kid=kernel.score(candidate))
    b = dict(fid=fid_terms(original, reference)['fid'], kid=kernel.score(original))
    return {m:dict(constrained=a[m], svd32=b[m], delta=a[m] - b[m]) for m in a}


def score_panel(candidate, original, matched, large, *, dev=False):
    if (candidate.shape != original.shape or candidate.shape != matched.shape or candidate.ndim != 2
            or large.ndim != 2 or large.shape[1] != candidate.shape[1]
            or not all(np.isfinite(v).all() for v in (candidate, original, matched, large))):
        raise ValueError('Mismatched or nonfinite feature banks')
    n = len(candidate)
    large_kid = CubicKID(large)
    out = dict(count=n, matched=scores(candidate, original, matched, CubicKID(matched)),
               fixed_real=scores(candidate, original, large, large_kid))
    if dev:
        omitted = np.random.default_rng(SEED).permutation(n).reshape(GROUPS, -1)
        deleted = []
        for group in omitted:
            keep = np.ones(n, dtype=bool)
            keep[group] = False
            x, b, r = candidate[keep], original[keep], matched[keep]
            deleted.append(dict(matched=scores(x, b, r, CubicKID(r)), fixed_real=scores(x, b, large, large_kid)))
        for ref in ('matched', 'fixed_real'):
            for metric in ('fid', 'kid'):
                values = np.array([row[ref][metric]['delta'] for row in deleted])
                se = float(np.sqrt((GROUPS-1)/GROUPS * ((values-values.mean())**2).sum()))
                center = out[ref][metric]['delta']
                radius = float(t.ppf(.975, GROUPS-1)*se)
                out[ref][metric].update(delete_group_deltas=values.tolist(), delete_group_se=se,
                                        approximate_t95=[center-radius, center+radius])
        out['omitted_indices'] = omitted.tolist()
    return out


@torch.no_grad()
def run(original, chosen):
    rows, train, dev, real, real_rows = prepare()
    entries = checked_prefixes(rows, train + dev, digest(PARENT / 'design.json'))
    target = real_bank(real_rows)
    exclusive()
    torch.set_num_threads(4)
    pipe = load_pipeline('pixart')
    replace_layers(pipe.transformer, STATE, 'native')
    pipe.transformer.eval()
    pipe.vae.eval()
    if not torch.equal(canonical_up(pipe), original):
        raise ValueError('Deployed SVD32 up differs from the physical control')
    evaluator = ImageEvaluator(device='cuda', batch_size=1)
    study, wid = digest(OUT / 'design.json'), sha_tensor(chosen)
    out = dict(design_sha256=study)
    for name, indices in [('fit', train), ('development', dev)]:
        generated = []
        for j, i in enumerate(indices):
            path, signature, _ = entries[i]
            keys = dict(run=study, id=rows[i]['id'], capture_sha256=signature, weight=wid)
            cache = OUT / 'features' / path.name
            if not cache.exists():
                _, vector = replay_up(pipe, load_tensors(path), chosen, evaluator)
                save_tensors(cache, {**keys, 'feature':torch.from_numpy(vector)})
            generated.append(checked_checkpoint(cache, keys)['feature'].numpy())
            if (j+1) % 50 == 0:
                print('Constraint replay', name, j+1, '/', len(indices), flush=True)
        candidate = np.stack(generated)
        baseline = np.stack([entries[i][2] for i in indices])
        panel = score_panel(candidate, baseline, real[indices], target, dev=name=='development')
        panel['features_sha256'] = {k:sha_tensor(torch.from_numpy(v)) for k,v in [('constrained', candidate), ('svd32', baseline)]}
        out[name] = panel
    prior, kid = read(LARGE / 'selection.json'), read(KID_FIT / 'selection.json')
    fit_rows = prior['training'][0]
    checks = [('fit', 'matched','fid',fit_rows['descriptive_matched_fid400']), ('fit','fixed_real','fid',fit_rows['fid']),
              ('fit','fixed_real','kid',kid['training'][0]['kid']), ('development','matched','fid',prior['rerank_baseline_fid']),
              ('development','matched','kid',kid['rerank_kid']['original']['matched']),
              ('development','fixed_real','kid',kid['rerank_kid']['original']['fixed_real'])]
    for split, reference, metric, expected in checks:
        if abs(out[split][reference][metric]['svd32']-expected) > (1e-7 if metric=='fid' else 1e-10):
            raise ValueError('Replayed SVD32 panel differs from the previous physical baseline')
    record(OUT / 'scores.json', out, immutable=True)
    print('Constraint replay development', out['development']['matched']['fid'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true', help='Validate the frozen physical weights and register scoring on CPU')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / '.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        weights = frozen()
        if not args.prepare:
            run(*weights)
