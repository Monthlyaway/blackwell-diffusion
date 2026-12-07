"""Choose a native gain using a paired local Gaussian objective on the original five search renders."""
from pathlib import Path

import numpy as np

from benchmark_paired_objectives import PairedKID
from compare_flux_supervisors import ANCHORS, BASE, DATA, POINTS, SEARCH, read, row_hash
from gain_real_reference import inputs
from local_bures_kernel import LocalBuresKernel
import sana_radius_supervisor as sana
from search_fid_features import ROOT, digest
from search_flux_gains import save
from selector_rank_audit import load_manifest, source


OUT = ROOT / 'results/reports/local_bures'


def choose(model, anchor_baseline, anchor_real, proof):
    features, real, raw_scores, signatures = inputs(model)
    old_file = ROOT / 'results' / model / 'radius_supervisor_v1/selection.json'
    old = {tuple(s['gains']): s for s in read(old_file)['scores']}
    if (set(features) != set(POINTS) or len(real) != 128 or anchor_real.shape != (1499, 2048)
            or anchor_baseline.shape != anchor_real.shape):
        raise ValueError('Unexpected anchor geometry or query arms')
    ix = np.arange(len(real))
    baseline = features[BASE]
    basis = LocalBuresKernel(anchor_real, rank=64)
    curves = []
    for gains in POINTS:
        x = features[gains]
        kid = PairedKID(x.astype(np.float64), baseline.astype(np.float64), anchor_baseline, anchor_real)(ix)
        if abs(old[gains]['anchored_KID_U'] - kid) > 1e-10 or abs(raw_scores[gains] - old[gains]['query_FID']) > 1e-6:
            raise ValueError('The previous paired selector does not reproduce on these anchors or query images')
        score = basis.paired(x, baseline, anchor_baseline, anchor_real)(ix)
        curves.append(dict(gains=list(gains), local_bures_delta=score, query_fid=raw_scores[gains], paired_kid_delta=kid))
    if curves[0]['local_bures_delta'] != 0:
        raise ValueError('Nonzero delta for original physical weights')
    return dict(model=model, curves=curves, chosen=min(curves, key=lambda s: s['local_bures_delta'])['gains'],
                real_top64_variance_fraction=basis.explained_variance_fraction, anchor=proof, query=signatures,
                prior_selection_sha256=digest(old_file), historical_audit_sha256=digest(OUT / (model + '.json')))


def main():
    query = load_manifest(SEARCH)
    (bs, rs), sp = sana.anchors(query, read(sana.SOURCE / 'source.json')['feature_policy'])
    protocol = read(sana.ANCHOR_PROTOCOL)
    history = load_manifest(DATA / 'test5000.json')
    indices = protocol['anchor_indices']
    bf, sha = source(ANCHORS[0], history)
    if (sha != protocol['anchor_sources'][ANCHORS[0]]['sha256']
            or protocol['anchor_sources']['mjhq']['sha256'] != sp['caches']['mjhq']['sha256']
            or row_hash([history[i]['id'] for i in indices]) != sp['ids_sha256']):
        raise ValueError('Historical anchors disagree across models')
    fp = dict(sha256=sha, real_sha256=sp['caches']['mjhq']['sha256'],
              protocol_sha256=digest(sana.ANCHOR_PROTOCOL), ids_sha256=sp['ids_sha256'])
    result = [choose('flux', bf[indices].astype(np.float64), rs, fp), choose('sana', bs, rs, sp)]
    save(OUT / 'gain_selection.json', dict(results=result, query_sha256=digest(SEARCH), math_sha256=digest(Path(__file__).with_name('local_bures_kernel.py')),
         selector_sha256=digest(Path(__file__)), rule='Choose lowest local Bures paired score among the first five physical gain pairs, '
         'retaining the first on ties. The 128 generated rows and all anchors reproduce the previous query FID and paired KID. '
         'The historical selector audit and several FID256 results predate this analysis. New FID2000 scores are pending.'), immutable=True)
    for item in result:
        print(item['model'], item['chosen'], [(s['gains'], s['local_bures_delta']) for s in item['curves']], flush=True)


if __name__ == '__main__':
    main()
