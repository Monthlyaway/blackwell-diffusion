"""Test placement of the frozen schnell FID policy on matched historical schnell and dev images."""
import argparse
from pathlib import Path

import numpy as np

import flux_dev_prompt_gain_confirm256 as dev
import flux_policy_rb_fit as fit
import flux_route_placement as placement
import flux_schnell_dev_transfer as transfer
from flux_lite_qkv_protocol import seal
from verify_flux_prompt_gain import digest, read, require

ROOT = transfer.ROOT
OUT = ROOT / 'results/reports/flux_route_placement256_v1'
SRC = transfer.schnell.OUT
PANEL = fit.ctx.PANELS['schnell']
ROLES = ('schnell_expected', 'dev_expected')


def register():
    paths = [OUT / 'design.md', Path(__file__).resolve(), Path(placement.__file__),
             Path(placement.FixedReference.__init__.__code__.co_filename),
             Path(placement.shuffle_summary.__code__.co_filename), Path(placement.gaussian_fid.__code__.co_filename),
             Path(fit.__file__), Path(dev.__file__), Path(transfer.__file__), PANEL,
             transfer.OUT / 'result.json', SRC / 'selection.json', SRC / 'development256.json',
             fit.DONOR / 'holdout_sources.json', dev.policy.SOURCE / 'design.json']
    plan = dict(draws=255, seed=20261208256, inputs={str(p.relative_to(ROOT)): digest(p) for p in paths},
                reference='256 matched MJHQ images', within_category=True, joint_permutation=True)
    seal(OUT / 'protocol.json', plan)
    return plan


def measure(plan):
    rows = read(PANEL)
    ids = [r['id'] for r in rows]
    cats = [r['category'] for r in rows]
    source = read(SRC / 'development256.json')
    target = read(transfer.OUT / 'result.json')
    source_ids, fast, _ = fit.originals('holdout')
    require(source_ids == ids == source['ids'] == target['ids'] and len(set(ids)) == 256 and len(set(cats)) == 10
            and target['inputs'][str((SRC / 'development256.json').relative_to(ROOT))] == digest(SRC / 'development256.json')
            and source['selection'] == digest(SRC / 'selection.json')
            and source['source'] == digest(fit.DONOR / 'holdout_sources.json'), 'Different historical FLUX routes or images')
    masks = {k: np.array(target['masks'][k]) for k in ROLES}
    require(masks[ROLES[0]].tolist() == source['rb_high'] and rows == read(dev.MANIFEST), 'Unpaired decisions')
    slow, proof, slow_reference = dev.controls(read(dev.policy.SOURCE / 'design.json'), read(fit.ctx.TRAIN), rows)
    require(proof == target['native_feature_archives'], 'Changed native dev endpoint archive')
    # The archives can use different feature extractions. Each keeps its original matched JPEG features.
    kwargs = dict(categories=cats, draws=plan['draws'], seed=plan['seed'])
    fast_comparison = placement.evaluate_placement(fast['unit'], fast['challenger'], fast['reference'],
                                                  {ROLES[0]: masks[ROLES[0]]}, **kwargs)
    slow_comparison = placement.evaluate_placement(slow['unit'], slow['challenger'], slow_reference,
                                                  masks, pairs=[(ROLES[1], ROLES[0])], **kwargs)
    require(fast_comparison['permutation_sha256'] == slow_comparison['permutation_sha256'],
            'Different within-category permutations across models')
    require(abs(fast_comparison['roles'][ROLES[0]]['observed'] - source['scores']['rb']) < 1e-7
            and all(abs(slow_comparison['roles'][k]['observed'] - target['results']['matched256']['scores'][k]) < 1e-7
                    for k in ROLES), 'Placement changes original measured FID')
    result = dict(protocol=digest(OUT / 'protocol.json'), ids=ids, high_counts={k: int(v.sum()) for k, v in masks.items()},
                  n=256, new_generations=0, schnell=fast_comparison, dev=slow_comparison)
    seal(OUT / 'results.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register', 'measure'))
    args = parser.parse_args()
    plan = register()
    if args.stage == 'measure':
        measure(plan)
