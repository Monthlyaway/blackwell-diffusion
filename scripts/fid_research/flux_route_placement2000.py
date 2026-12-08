"""Test within-category placement of a frozen gain policy on ordinary FLUX.1-schnell PNGs."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
from inspect import getsource
from pathlib import Path

import numpy as np

import flux_policy_rb_explore_confirm as policy
import flux_route_placement as placement
from flux_lite_qkv_protocol import seal
from pixart_poll_winner import store_result
from verify_flux_prompt_gain import digest, read, require


ROOT = policy.ROOT
OUT = ROOT / 'results/flux/expected_fid_placement2000_v1'
PANEL = policy.prior.PANEL
PROTOCOL = OUT / 'protocol.json'
OUTCOME = OUT / 'result.json'
DRAWS = 127
SEED = 202612082000


def rel(path):
    return str(path.resolve().relative_to(ROOT))


def register():
    origin = policy.OUT / policy.REG
    selection = policy.OUT / 'selection.json'
    parent = read(origin)
    params = read(selection)
    rows = read(PANEL)
    ids = [r['id'] for r in rows]
    categories = Counter(r['category'] for r in rows)
    require(len(ids) == len(set(ids)) == parent['n'] == 2000 and sorted(categories.values()) == [200] * 10
            and read(ROOT / 'results/fid_protocol/protocol.json')['panels']['verification2000']['sha256'] == digest(PANEL)
            and parent['development'][rel(selection)] == digest(selection)
            and parent['source_sha256'][rel(PANEL)] == digest(PANEL)
            and params['folded'] == parent['folded'] and params['checkpoint'] == parent['checkpoint'],
            'Changed confirmation manifest or frozen expected-FID policy')
    for path, expected in {**parent['development'], **parent['source_sha256']}.items():
        require(digest(ROOT / path) == expected, 'Changed parent experiment source: ' + path)
    if not PROTOCOL.exists():
        for folder in (policy.donor.SHARED, policy.donor.OUT):
            require(not (folder / 'confirmation.json').exists()
                    and not any(folder.glob('*/verification2000/*/fid.json')),
                    'Registration requires that the two donor studies have published no FID2000')
        require(not (policy.OUT / policy.RESULT).exists() and not OUTCOME.exists(),
                'Placement comparison already measured')
    stamp = read(PROTOCOL)['registered_utc'] if PROTOCOL.exists() else datetime.now(timezone.utc).isoformat()
    files = [OUT / 'design.md', Path(__file__), origin, selection, PANEL,
             ROOT / 'results/fid_protocol/protocol.json',
             Path(placement.FixedReference.__init__.__code__.co_filename),
             Path(placement.gaussian_fid.__code__.co_filename)]
    algorithm = sha256((getsource(placement.evaluate_placement) + getsource(placement.summarize)).encode()).hexdigest()
    seal(PROTOCOL, dict(registered_utc=stamp, draws=DRAWS, seed=SEED, sample_size=2000,
                        images='Matched MJHQ2000 JPEGs and one ordinary native gain-endpoint PNG per prompt',
                        estimand='Frozen RB mask FID minus mean same-high-count within-category reallocation FID',
                        numpy=np.__version__, category_sizes=dict(sorted(categories.items())),
                        placement_source=rel(Path(placement.__file__)), placement_functions_sha256=algorithm,
                        inputs={rel(p): digest(p) for p in files}))
    return rows, params


def evaluate():
    require(PROTOCOL.is_file(), 'Register placement before evaluating the native endpoints')
    rows, params = register()
    route_path = policy.OUT / policy.ROUTES
    confirm_path = policy.OUT / policy.RESULT
    source_receipts = [f / 'confirmation.json' for f in (policy.donor.SHARED, policy.donor.OUT)]
    require(all(p.is_file() for p in [route_path, confirm_path, *source_receipts]),
            'Wait for both sealed endpoint studies and the completed expected-FID route comparison')
    confirmed = read(confirm_path)
    routes = read(route_path)
    ids = [r['id'] for r in rows]
    require(routes['ids'] == ids and routes['panel'] == digest(PANEL)
            and confirmed['eligible'] is True and confirmed['scored_rows'] == len(rows)
            and routes['protocol'] == confirmed['protocol'] == digest(policy.OUT / policy.REG)
            and confirmed['routes'] == digest(route_path)
            and confirmed['source_receipts'] == {rel(p): digest(p) for p in source_receipts},
            'Mismatch in registered prompt order, route, or endpoint confirmation')
    high = policy.routes(params, rows, verify=True)['rb']
    require(high.dtype == bool and high.shape == (len(rows),) and high.tolist() == routes['masks']['rb']
            and int(high.sum()) == confirmed['high_counts']['rb'], 'Unmatched observed gain decisions')
    banks, sources = policy.prior.archive.physical_banks(rows)
    hashes = policy.prior.controls.source_control_checks(rows, banks, sources)
    chosen = [hashes['challenger' if flag else 'unit'][i] for i, flag in enumerate(high)]
    chosen_sha = sha256(''.join(chosen).encode()).hexdigest()
    require(chosen_sha == confirmed['selected_png_sha256'] and sources == confirmed['sources'],
            'Recomputed native PNGs or selected route bank changed')
    categories = [r['category'] for r in rows]
    values = placement.evaluate_placement(banks['unit'], banks['challenger'], banks['reference'],
                                          {'rb': high}, categories, DRAWS, SEED)
    observed = values['roles']['rb']['observed']
    require(abs(observed - confirmed['statistics']['scores']['rb']) < 1e-7,
            'Placement calculation disagrees with the original ordinary-image FID')
    store_result(OUTCOME, dict(protocol=digest(PROTOCOL), confirmation=digest(confirm_path),
                               routes=digest(route_path), ordered_selected_png_sha256=chosen_sha,
                               sources=sources, native_source_receipts=confirmed['source_receipts'],
                               n=len(rows), high_count=int(high.sum()), new_generated_images=0,
                               deployment_latency=None, statistics=values))
    print('Observed FID2000', observed, 'minus mean permuted FID',
          values['roles']['rb']['observed_minus_mean'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('register', 'evaluate'))
    stage = cli.parse_args().stage
    with (OUT / 'design.md').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if stage == 'register':
            register()
        else:
            evaluate()
