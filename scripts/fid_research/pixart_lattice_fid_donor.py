"""Read-only certification of the five archived ordinary-arithmetic PixArt FID200 queries."""
from pathlib import Path

import numpy as np

import pixart_kv_fid_search as kv
from pixart_rank32_atomic_lattice import ROOT, read, require, sha

PINS = {
    'protocol.json': '8172278c37ee451e8a1cf665d0e4e1308db70f364ce7455fefdf3ffbbf2e8db5',
    'implementation.json': '8aea86eecddb3f0696f6a53d510a501d1a9105c468cd0458e3d8185510a36337',
    'search/execution.json': '13be07a3853f738b8c4eca33005e2770786a29fa02ceeb16be905bfac6bb8497',
    'selection.json': '7b24f68388442f4e8cc4ccbee2ca66e1868125214ac5bf8b60b3874d4a8981b9',
    'completion.json': '375a1afcc7a3c6f2e12d4032d3dd3efc7406a6c175c890a41135bc19ae6130b5',
}
CACHE = ROOT / 'artifacts/embeddings/pixart'


def compare(actual, expected):
    """Allow roundoff only for recomputed floating values, keeping identities exact."""
    if isinstance(actual, dict):
        require(isinstance(expected, dict) and actual.keys() == expected.keys(), 'Different result fields')
        for k,v in actual.items():
            compare(v, expected[k])
    elif isinstance(actual, list):
        require(isinstance(expected, list) and len(actual) == len(expected), 'Different result lengths')
        for a,b in zip(actual, expected, strict=True):
            compare(a,b)
    elif isinstance(actual, float):
        require(isinstance(expected, float) and np.isfinite(actual) and np.isclose(actual, expected, rtol=1e-12, atol=1e-8),
                f'FID or paired statistic changed: {actual} vs {expected}')
    else:
        require(type(actual) is type(expected) and actual == expected, 'Changed result identity')


def embeddings(rows):
    return kv.objhash([sha(CACHE / (kv.encoder_cache_key(row)+'.pt')) for row in rows])


def certify():
    donor = kv.OUT
    require(all(sha(donor/k) == v for k,v in PINS.items()), 'Archived ordinary search receipt changed')
    protocol = read(donor/'protocol.json')
    impl = read(donor/'implementation.json')
    ex = read(donor/'search/execution.json')
    choice = read(donor/'selection.json')
    cfg = read(kv.CONFIG)
    path = donor/'search200.json'
    rows = read(path)
    order = list(kv.POINTS)
    require(ex['stage'] == 'search' and ex['arms'] == order and ex['aliases'] == {a:a for a in order}
            and ex['packed_weights'] == choice['physical_sha256'] and len(set(ex['packed_weights'].values())) == 5
            and ex['gpu'] == 'NVIDIA GeForce RTX 5090' and ex['matmul_tf32'] is False and ex['cudnn_tf32'] is True
            and len(rows) == len({r['id'] for r in rows}) == 200
            and sha(path) == ex['manifest_sha256'] == protocol['search_manifest_sha256']
            and embeddings(rows) == ex['embeddings_sha256'] and kv.policy() == protocol['scorer']
            and ex['archive_sha256'] == protocol['archive_sha256']
            and kv.objhash([sha(Path(r['reference_image'])) for r in rows]) == ex['reference_sha256']
            == protocol['search_reference_ordered_sha256'], 'Unmatched donor settings or physical inputs')
    require(all(sha(ROOT/k) == v for k,v in impl['sources'].items())
            and all(sha(ROOT/'artifacts/models/pixart'/k) == v for k,v in impl['model_files'].items())
            and cfg['encoder_provenance'] == kv.embedding_provenance('pixart')
            and sha(kv.CONFIG) == ex['native_config_sha256'] and cfg['state_fingerprint'] == kv.state_fingerprint(kv.STATE),
            'Deployed checkpoint, calibration or scorer implementation changed')
    # No regeneration: the legacy reader verifies PNG checksums, paired row/arm order,
    # reference pixels, every feature file, and the exact scorer/input provenance.
    banks, replay = kv.measure(donor/'search', rows, order, ex_run := PINS['search/execution.json'], protocol['scorer'])
    require(replay['run'] == ex_run, 'Unexpected ordinary search run')
    compare(kv.choice(replay, ex['aliases'], ex['packed_weights']), choice)
    require(choice['selected'] == choice['winner'] == 'half_keys_values', 'Historical winner changed')
    evidence = dict(donor=str(donor.relative_to(ROOT)), files=PINS, search_manifest_sha256=sha(path),
                    n=200, original_selection=choice, embeddings_sha256=ex['embeddings_sha256'],
                    references_sha256=ex['reference_sha256'], scorer=protocol['scorer'], settings=protocol['settings'],
                    model_files=impl['model_files'], archive_sha256=ex['archive_sha256'],
                    native_config_sha256=ex['native_config_sha256'], state_fingerprint=cfg['state_fingerprint'])
    return rows, banks['reference'], evidence
