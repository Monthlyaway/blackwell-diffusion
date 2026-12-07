"""Trace the half-minus-zero image FID through fixed real-image PCA subspaces."""
import argparse
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from atomic_metadata import atomic_write_text
from audit_next_round_data import lexical
from compare_flux_supervisors import read_feature
import fid_procrustes_bands as spectral
from pixart_last_step_paired2000 import objhash
from pixart_poll_winner import store_result
from sana_repeated_fid_register import ROOT, read, sha

SANA = ROOT / 'results/sana'
DEV = SANA / 'exact_bias_fid_v1'
FINAL = SANA / 'exact_bias_final5000_v1'
OUT = SANA / 'exact_bias_spectral_fid_v1'
TRAIN = ROOT / 'results/fid_protocol/real_fit2500'
MANIFESTS = {
    'basis': TRAIN / 'manifest.json',
    'search': SANA / 'public_bias_fid_v1/search80.json',
    'confirm': SANA / 'masked_kv_fid_transfer_v1/confirm400.json',
    'final': ROOT / 'results/fid_protocol/final5000.json',
}
EDGES = (0, 32, 128, 512, 2048)
ARMS = ('zero', 'half')
TERMS = ('mean_squared_distance', 'covariance_distance', 'fid')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified(root, marker, source):
    path = root / source
    require((root / marker).read_text().split() == [sha(path), str(path.relative_to(ROOT))],
            f'Changed verified receipt {path}')
    return sha(path)


def untouched():
    for name in ('execution.json', 'ordinary', 'confirmation.json', 'completion.json'):
        require(not (FINAL / name).exists(), 'Register while both final rebuilt deployments are still untouched')


def protocol():
    target = read(FINAL / 'protocol.json')
    dev = read(DEV / 'design.json')
    binding = read(DEV / 'binding.json')
    manifests = {k:sha(v) for k,v in MANIFESTS.items()}
    plan = read(TRAIN / 'protocol.json')
    require({k:manifests[k] for k in ('search','confirm')} == dev['manifest_sha256']
            and manifests['final'] == target['manifest_sha256'] == plan['excluded']['final5000']['manifest_sha256']
            and manifests['basis'] == plan['manifest_sha256'], 'Changed fitting or evaluation panel')
    for a in ARMS:
        require(binding['physical'][a] == target['physical'][a], 'Different rebuilt bias parameters')
    inputs = dict(
        manifests_sha256=manifests, fit_reference_receipt=sha(TRAIN / 'real_fit2500.json'),
        development_selection=verified(DEV,'selection.verified.sha256','selection.json'),
        development_completion=verified(DEV,'completion.verified.sha256','completion.json'),
        final_protocol=sha(FINAL / 'protocol.json'), edges=list(EDGES),
        scope='Half minus zero on the same rebuilt native SANA backend. All existing development FIDs are known.',
        fit='Column eigenspaces of the sample covariance of the separate 2500 MJHQ fitting images, in descending variance order. Use these same four subspaces at every sample size.',
        measurements='Align centered Gaussian factors once in all 2048 dimensions by orthogonal Procrustes, then attribute the optimal cost and mean displacement to the four bands. Check the sum against the ordinary image FID for each arm.',
        predictions='Compare zero change, the ordinary signed FID400 contrast, and the sum of those FID400 band contrasts with the same strict sign in FID80 and FID400. Choose half for a negative scalar, zero otherwise.',
        evaluation='At verified FID5000, report error, sign, and regret for each frozen decision and report change per band. Only one deployment contrast. The forecasts do not change the underlying experiment.',
        source_sha256={p.name:sha(p) for p in (Path(__file__), Path(spectral.__file__))},
    )
    path = OUT / 'protocol.json'
    if path.exists():
        require(read(path)['design'] == inputs, 'Changed spectral forecast or its inputs')
    else:
        untouched()
        OUT.mkdir(parents=True, exist_ok=True)
        data = dict(utc=datetime.now(timezone.utc).isoformat(), design=inputs)
        atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False)+'\n')
    return inputs


def basis_and_rows():
    rows = {k:read(path) for k,path in MANIFESTS.items()}
    require({k:len(v) for k,v in rows.items()} == dict(basis=2500,search=80,confirm=400,final=5000),
            'Incorrect cohort size')
    for key, convert in [('id',str), ('filename',str), ('prompt',lexical)]:
        keys = {k:{convert(r[key]) for r in rs} for k,rs in rows.items()}
        require(all(len(keys[k]) == len(rs) for k,rs in rows.items())
                and all(keys[a].isdisjoint(keys[b]) for a,b in combinations(keys,2)), f'Overlapping {key}')
    rec, plan = read(TRAIN / 'real_fit2500.json'), read(TRAIN / 'protocol.json')
    require(rec['source']['protocol_sha256'] == sha(TRAIN / 'protocol.json'), 'Changed real reference registration')
    data, meta = read_feature(TRAIN / 'features.npz', rows['basis'], rec['sha256'], {**rec['source'], **plan['scoring']})
    scorer = read(DEV / 'design.json')['scorer']
    require(meta['weights_sha256'] == scorer['weights'] and meta['evaluation_source_sha256'] == scorer['extractor_sha256'],
            'PCA and image FID use different Inception features')
    basis = spectral.fit_real_basis(data)
    centered = data.astype(np.float64) - data.mean(axis=0, dtype=np.float64)
    variance = np.square(centered @ basis).sum(axis=0)
    shares = [float(variance[a:b].sum()/variance.sum()) for a,b in zip(EDGES[:-1],EDGES[1:],strict=True)]
    return basis, shares, rows


def panel(stage, basis, rows):
    final = stage == 'final'
    root = FINAL if final else DEV
    source = 'selection.json' if stage == 'search' else 'confirmation.json'
    result = read(root / source)
    ordinary = result['ordinary']
    if stage != 'search':
        require(read(root / 'completion.json')['confirmation_sha256'] == sha(root / source), 'Changed quality receipt')
    if final:
        verified(FINAL, 'verified.sha256', 'completion.json')
        spec = read(FINAL / 'protocol.json')
        folder = FINAL / 'ordinary'
        execution = FINAL / 'execution.json'
    else:
        spec = read(DEV / 'design.json')
        folder = DEV / ('search80' if stage == 'search' else 'confirm400')
        execution = folder / 'execution.json'
    run = read(execution)
    physical = read(FINAL / 'protocol.json')['physical']
    order = spec['ordered_rows_sha256'] if final else spec['ordered_rows_sha256'][stage]
    require(ordinary['n'] == len(rows) and objhash(rows) == order and sha(execution) == ordinary['run']
            and all(run['physical'][a] == physical[a] for a in ARMS), 'Inconsistent native deployment or image run')
    scorer = spec['scorer']
    banks = {}
    for arm in ('reference', *ARMS):
        x, meta = read_feature(folder / 'features' / (arm+'.npz'), rows,
                               ordinary['feature_sha256'][arm],
                               dict(**scorer, run=ordinary['run'], source=arm,
                                    ordered_receipts_sha256=ordinary['ordered_receipts_sha256']))
        require(x.dtype == np.float32 and x.shape == (len(rows),2048)
                and len(meta['image_hashes']) == len(rows), 'Changed feature population')
        banks[arm] = x
    terms = {a:spectral.band_terms(banks[a], banks['reference'], basis, EDGES) for a in ARMS}
    for a, bands in terms.items():
        for key in TERMS:
            require(abs(sum(v[key] for v in bands)-ordinary['scores'][a][key]) < 1e-7,
                    f'Band sum disagrees with measured {stage}/{a}/{key}')
    delta = [{key:hi[key]-lo[key] for key in TERMS}
             for hi,lo in zip(terms['half'],terms['zero'],strict=True)]
    return dict(n=len(rows), feature_sha256=ordinary['feature_sha256'], source_sha256=sha(root/source),
                arms=terms, half_minus_zero=delta)


def predictions(search, confirm):
    a, b = (np.asarray([r['fid'] for r in panel]) for panel in (search,confirm))
    require(a.shape == b.shape == (len(EDGES)-1,) and np.isfinite([a,b]).all(), 'Invalid paired bands')
    agree = (a*b) > 0
    return dict(kept=agree.tolist(), deltas=dict(zero=0., ordinary=float(b.sum()), concordant=float(b[agree].sum())))


def run(stage):
    protocol()
    path = OUT / 'forecast.json'
    if stage == 'fit' and not path.is_file():
        untouched()
    basis, shares, rows = basis_and_rows()
    if stage == 'fit':
        panels = {name:panel(name,basis,rows[name]) for name in ('search','confirm')}
        pred = predictions(*(v['half_minus_zero'] for v in panels.values()))
        store_result(path, dict(protocol_sha256=sha(OUT/'protocol.json'), basis_variance_shares=shares,
                                panels=panels, **pred))
    else:
        forecast = read(path)
        require(forecast['protocol_sha256'] == sha(OUT/'protocol.json'), 'Different sealed forecast')
        outcome = panel('final',basis,rows['final'])
        observed = sum(v['fid'] for v in outcome['half_minus_zero'])
        contrast = read(FINAL/'confirmation.json')['statistics']['contrasts']['half_minus_zero']
        require(abs(observed-contrast['delta']) < 1e-7, 'FIDs disagree with paired final result')
        decisions = {k:dict(predicted=v, absolute_error=abs(v-observed), sign_match=bool(np.sign(v)==np.sign(observed)),
                            selected='half' if v<0 else 'zero', regret=(observed if v<0 else 0)-min(observed,0))
                     for k,v in forecast['deltas'].items()}
        store_result(OUT/'outcome.json', dict(forecast_sha256=sha(path), final=outcome, actual=observed,
                                              paired_t95=contrast['approximate_t95'], decisions=decisions))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('fit','compare'))
    run(parser.parse_args().stage)
