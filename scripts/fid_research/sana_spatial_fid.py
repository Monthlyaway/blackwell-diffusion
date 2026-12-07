"""Measure which spatial differences between two SANA checkpoints change the empirical image FID."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.fft import dctn, idctn
from scipy.stats import t
import torch
from cleanfid.resize import build_resizer

from atomic_metadata import atomic_write_text
from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator, _rgb
from compare_flux_supervisors import read_feature
from pixart_last_step_paired2000 import groups, objhash
from search_fid_features import ROOT, digest, fid_terms

SANA = ROOT / 'results/sana'
MASKED = SANA / 'masked_kv_fid_transfer_v1'
OUT = SANA / 'spatial_fid_v1'
CUTOFF = 1 / 8  # cycles per pixel after the 299 x 299 clean resize
ARMS = ('local', 'low', 'high', 'image_fid')
RECEIPTS = {
    MASKED / 'design.json': '6fea24cae625207f1f9c658fcab841b573cf7ad4dd362f0e97a5b14f50583cd9',
    MASKED / 'selection.json': '9920f4f84af34732a95b3e60ae801179f655f89102ab863faed0a38ff0703cf7',
    SANA / 'local_vs_image_fid_v1/selection.json': '2e319f8962103513d1f2bede36d3abcb66c9fd9a9e45eb9d8215de3c30d80968',
    SANA / 'joint_objectives_scope400_v1/confirmation.json': '79648dd41aa54a845c1689c8c25712aaea193429e1f9e0b81e8676d6716c3fc0',
}


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def read(file):
    return json.loads(file.read_text())


def inputs(panel):
    for file, expected in RECEIPTS.items():
        verify(digest(file) == expected, f'Changed source {file}')
    plan, train, chosen, joint = map(read, RECEIPTS)
    manifest = MASKED / plan['row_files'][panel]
    verify(digest(manifest) == plan['manifests'][panel], 'Changed prompt manifest')
    rows = read(manifest)
    roles = {'local': 'k2_v2', 'image_fid': 'k4_v0'}
    verify((chosen['roles']['local'], chosen['roles']['adaptive']) == tuple(roles.values()),
           'Wrong physical candidates')
    if panel == 'search':
        source = train['reports']['probes']
        folder = MASKED / 'probes128/features'
        paths = {role: folder / (arm + '.npz') for role, arm in roles.items()}
        paths['reference'] = folder / 'reference.npz'
        hashes = {role: source['feature_sha256'][file.stem] for role, file in paths.items()}
        scores = {role: source['scores'][arm]['fid'] for role, arm in roles.items()}
    else:
        refs = joint['reference_sources']
        proofs = {role: joint['sources'][key] for role, key in [('local', 'local_mse'), ('image_fid', 'image_fid')]}
        paths = {role: ROOT / proof['feature'] for role, proof in proofs.items()}
        paths['reference'] = paths['image_fid'].with_name('reference.npz')
        hashes = {role: proof['sha256'] for role, proof in proofs.items()}
        hashes['reference'] = refs[str(paths['reference'].relative_to(ROOT))]
        scores = {role: joint['scores'][key]['fid'] for role, key in [('local', 'local_mse'), ('image_fid', 'image_fid')]}
    images, features, policy = {}, {}, {}
    for role, file in paths.items():
        folder = file.parent.parent
        actual = file.stem
        execution = folder / 'execution.json'
        if role == 'reference':
            files = [Path(row['reference_image']) for row in rows]
        else:
            verify(actual == roles[role] and read(execution)['physical'][actual] ==
                   chosen['physical']['local' if role == 'local' else 'adaptive'], 'Checkpoint mismatch')
            files = [folder / 'images' / actual / (row['filename'] + '.png') for row in rows]
        images[role] = files
        features[role], provenance = read_feature(file, rows, hashes[role], dict(
            source=actual, run=digest(execution), mode='clean', tf32=False,
            image_hashes=[digest(p) for p in files], weights=digest(DEFAULT_ASSETS / 'inception-2015-12-05.pt')))
        policy[role] = provenance['extractor_sha256']
    verify(len(set(policy.values())) == 1 and len(rows) == (128 if panel == 'search' else 400),
           'Mixed feature policies or incomplete cohort')
    for role in roles:
        verify(abs(fid_terms(features[role], features['reference'])['fid'] - scores[role]) < 1e-7,
               'Archived FID does not reproduce')
    return rows, images, features, scores, dict(manifest=digest(manifest), files=hashes)


def split_delta(a, b):
    """Use the orthonormal type-II DCT's reflecting boundary condition in both image axes."""
    h, w, _ = a.shape
    delta = b.astype(np.float32) - a
    f2 = (np.arange(h)[:, None] / (2 * h)) ** 2 + (np.arange(w)[None, :] / (2 * w)) ** 2
    coeff = dctn(delta, axes=(0, 1), norm='ortho')
    coeff[f2 > CUTOFF ** 2] = 0
    low = idctn(coeff, axes=(0, 1), norm='ortho')
    high = delta - low
    energy = [float(np.mean(p * p, dtype=np.float64)) for p in (delta, low, high)]
    verify(abs(energy[0] - sum(energy[1:])) < 2e-6 * max(1., energy[0]), 'Non-orthogonal frequency components')
    raw_low, raw_high = a + low, a + high
    clipped = [float(np.mean((x < 0) | (x > 255))) for x in (raw_low, raw_high)]
    return raw_low.clip(0, 255), raw_high.clip(0, 255), [*energy, *clipped]


def measure(rows, files, binding, panel):
    destination = OUT / (panel + '.npz')
    key = objhash(dict(inputs=binding, code=digest(Path(__file__)), cutoff=CUTOFF,
                       torch=torch.__version__, features='float32 CPU TorchScript', batch=8))
    if destination.exists():
        with np.load(destination, allow_pickle=False) as f:
            verify(f['key'].item() == key and f['ids'].tolist() == [r['id'] for r in rows], 'Changed CPU feature inputs')
            return {a: f[a] for a in (*ARMS, 'reference')}, f['diagnostics']
    evaluator = ImageEvaluator(device='cpu', batch_size=8)
    model = evaluator._inception()
    resize = build_resizer('clean')
    collected = {role: [] for role in (*ARMS, 'reference')}
    diagnostics = []
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            chunk = {role: [] for role in collected}
            for i in range(start, min(start + 8, len(rows))):
                a, b, r = [resize(np.asarray(_rgb(files[k][i]))) for k in ('local', 'image_fid', 'reference')]
                low, high, evidence = split_delta(a, b)
                diagnostics.append(evidence)
                for k, x in zip(chunk, (a, low, high, b, r), strict=True):
                    chunk[k].append(torch.from_numpy(x).permute(2, 0, 1))
            for k, batch in chunk.items():
                collected[k].append(model(torch.stack(batch)).cpu().numpy())
    banks = {k: np.concatenate(v) for k, v in collected.items()}
    diagnostics = np.array(diagnostics)
    verify(all(x.shape == (len(rows), 2048) and x.dtype == np.float32 and np.isfinite(x).all()
               for x in banks.values()), 'Invalid Inception features')
    with NamedTemporaryFile(dir=OUT, delete=False) as f:
        path = Path(f.name)
        try:
            np.savez(f, key=key, ids=[r['id'] for r in rows], diagnostics=diagnostics, **banks)
            f.close()
            path.replace(destination)
        finally:
            path.unlink(missing_ok=True)
    return banks, diagnostics


def effects(f):
    low_first, high_first = f['low'] - f['local'], f['high'] - f['local']
    low_last, high_last = f['image_fid'] - f['high'], f['image_fid'] - f['low']
    low, high = (low_first + low_last) / 2, (high_first + high_last) / 2
    delta = f['image_fid'] - f['local']
    verify(np.isclose(low + high, delta, rtol=0., atol=2e-12), 'Attributions do not sum to the endpoint FID difference')
    return dict(low_first=low_first, low_last=low_last, high_first=high_first, high_last=high_last,
                low_symmetric=low, high_symmetric=high, interaction=low_last-low_first, delta=delta)


def analyze(panel):
    rows, files, source, scores, binding = inputs(panel)
    banks, diagnostics = measure(rows, files, binding, panel)
    fids = {a: fid_terms(banks[a], banks['reference'])['fid'] for a in ARMS}
    feature_error = {a: float(np.max(np.abs(banks[a] - source[a]))) for a in source}
    verify(all(abs(fids[a] - scores[a]) < .01 for a in scores) and max(feature_error.values()) < .01,
           'CPU re-extraction differs materially from the bound GPU realization')
    effect = effects(fids)
    intervals = {}
    if panel == 'confirm':
        labels = groups(rows)
        verify(objhash(labels.tolist()) == read(next(reversed(RECEIPTS)))['group_assignments_sha256'],
               'Wrong paired omission groups')
        omitted = [effects({a: fid_terms(banks[a][labels != j], banks['reference'][labels != j])['fid']
                            for a in ARMS}) for j in range(10)]
        for name, value in effect.items():
            spread = float(t.ppf(.975, 9) * 3 * np.std([v[name] for v in omitted]))
            intervals[name] = [value - spread, value + spread]
    return dict(n=len(rows), archived_gpu_fid=scores, cpu_fid=fids, effect=effect, paired_sensitivity=intervals,
                max_abs_cpu_vs_archive=feature_error, cpu_feature_sha256=digest(OUT / (panel + '.npz')),
                inputs=binding, low_fraction_of_pooled_squared_difference=float(diagnostics[:, 1].sum() / diagnostics[:, 0].sum()),
                clipped_channel_fraction=dict(low=float(diagnostics[:, 3].mean()), high=float(diagnostics[:, 4].mean())))


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    design = dict(source={str(k.relative_to(ROOT)): v for k, v in RECEIPTS.items()},
                  cutoff_cycles_per_clean_resized_pixel=CUTOFF, width=299, height=299,
                  arms=list(ARMS), starting_image='local MSE winner, half K/V', target='FID128 winner, K only',
                  analysis='Post hoc. Compute the low component of the actual clean-resized RGB difference by orthonormal radial DCT projection. Add it or its complement to the local image, clip to 0..255 then extract CPU clean Inception. No additional pixel rounding. Symmetric contribution averages the two switch orders. No weight changes, native final images, or deployment timing for hybrids.')
    atomic_write_text(OUT / 'design.json', json.dumps(design, indent=2) + '\n')
    result = {p: analyze(p) for p in ('search', 'confirm')}
    atomic_write_text(OUT / 'result.json', json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
