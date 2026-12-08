"""Condition the exploratory expected-FID policy's MJHQ2000 confirmation on its measured FID256."""
import argparse
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
from pathlib import Path

import numpy as np

import flux_policy_rb_confirm as prior
import flux_policy_rb_fit as fit
from flux_lite_qkv_protocol import seal
from flux_prompt_response import predict, response
from pixart_poll_winner import store_result
from search_fid_features import fid_terms
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import digest, read, require


ROOT = prior.ROOT
OUT = ROOT/'results/flux/policy_expected_fid_exploratory_v1'
REG = 'confirm2000_protocol.json'
ROUTES = 'routes2000.json'
RESULT = 'confirmation2000.json'
ctx, donor = prior.previous, prior.archive.donor


def qualifies(n, high_count, scores):
    return 0 < high_count < n and scores['rb'] < scores['unit'] and scores['rb'] < scores['high']


def development():
    protocol, selection, report = (OUT/name for name in ('protocol.json','selection.json','development256.json'))
    params, dev = read(selection), read(report)
    hashes = {prior.rel(p):digest(p) for p in (protocol,selection,report)}
    require(params['protocol'] == dev['protocol'] == hashes[prior.rel(protocol)]
            and dev['selection'] == hashes[prior.rel(selection)], 'Development report is from another fit')
    registered = read(protocol)['sources']
    for field, path in [('source',fit.DONOR/'holdout_sources.json'),('text',ctx.OUT/'portable_schnell_holdout.json')]:
        require(dev[field] == registered[prior.rel(path)] == digest(path), 'Different development images or conditions')

    # Recompute the decision from the measured PNG features and counterpart real JPEGs.
    ids, bank, mean = fit.originals('holdout')
    require(dev['n'] == len(ids) == 256 and ids == dev['ids'] == [r['id'] for r in read(ctx.PANELS['schnell'])]
            and set(ids).isdisjoint(params['ids']),
            'Different development panel')
    high, _ = prior.hard(mean,params['folded'])
    require(high.tolist() == dev['rb_high'] and int(high.sum()) == dev['high_counts']['rb'], 'Different development hard routes')
    old = read(ctx.OUT/'routes_schnell.json')
    require(old['ids'] == ids and old['selection'] == digest(prior.T5), 'Different previous T5 or CLIP routes')
    measured = {name:bank[key] for name,key in [('unit','unit'),('high','challenger'),('official','official')]}
    masks = dict(rb=high,t5=old['adaptive'],clip=old['clip_adaptive'])
    for name, mask in masks.items():
        mask = np.asarray(mask)
        require(mask.shape == (256,) and mask.dtype == np.bool_, 'Invalid development route')
        measured[name] = np.where(mask[:,None],bank['challenger'],bank['unit'])
    scores = {k:fid_terms(x,bank['reference'])['fid'] for k,x in measured.items()}
    require(set(scores) == set(dev['scores']) and all(abs(scores[k]-dev['scores'][k]) < 1e-7 for k in scores),
            'Measured image FID256 does not reproduce development scores')
    eligible = qualifies(len(ids),int(high.sum()),scores)
    require(dev['eligible_2000'] is eligible, 'Unreproducible development eligibility')
    return params, hashes, eligible


def freeze(stage):
    params, training, eligible = development()
    if not eligible:
        require(not (OUT/REG).exists() and not (OUT/ROUTES).exists(), 'Ineligible rule registered for confirmation')
        seal(OUT/RESULT,dict(development=training,eligible=False,scored_rows=0,timing_eligible=False,
                             reason='Historical FID256 requires both endpoints in the route and strict gains over both static endpoints.'))
        return None

    reg = OUT/REG
    if stage != 'freeze2000':
        require(reg.is_file(), 'Freeze successful development decision before confirmation')
    if not reg.exists():
        require(not any((root/'confirmation.json').exists() for root in (donor.SHARED,donor.OUT)),
                'Cannot register a comparison after donor results are published')
    panel = read(prior.PANEL)
    require(len(panel) == len(set(r['id'] for r in panel)) == 2000, 'Different confirmation sample')
    # The original immutable evaluation manifest signed the category balance and disjoint input paths.
    prior_protocol = prior.OUT/prior.REG
    require(read(prior_protocol)['sources'][prior.rel(prior.PANEL)] == digest(prior.PANEL),
            'Different previously checked confirmation population')
    paths = [Path(__file__),Path(fit.__file__),prior_protocol,*prior.sources()]
    stamp = read(reg)['registered_utc'] if reg.exists() else datetime.now(timezone.utc).isoformat()
    seal(reg,dict(registered_utc=stamp,development=training,source_sha256={prior.rel(p):digest(p) for p in paths},
                  n=len(panel),folded=params['folded'],checkpoint=params['checkpoint'],
                  rule='Use FF gain 1.0625 iff FP64 all-token T5 mean dot frozen head plus intercept > 0, otherwise unit.',
                  design='The historical development256 qualified the fitted policy. Score one mixture of archived ordinary '
                         'native endpoint PNG features against 2000 matching real JPEGs. The RB-minus-unit, high, T5, '
                         'CLIP and official contrasts share ten delete groups (PCG64 seed 20261207, paired real/generated, '
                         't95). Only a strictly lower realized image FID than unit, high and T5 qualifies for later timing.'))
    return params, panel


def routes(params, rows, *, verify):
    if verify:
        require((OUT/ROUTES).is_file(), 'All text-only confirmation routes must be frozen first')
    expected = read(ctx.design_path('schnell'))['source']['official']['encoder_provenance']
    require(read(ROOT/'artifacts/embeddings/flux/provenance.json') == expected,'Different text encoder')
    w,b,source = ctx.read_weights('schnell',full=False)
    old = read(prior.T5)['models']['schnell']
    require(params['checkpoint'] == source == old['checkpoint'] and source['source'] == expected['sha256'],
            'Checkpoint or its text projection changed')
    mean, projected, pooled, proof = ctx.gather('schnell',rows,w,b,source)
    high, logit = prior.hard(mean,params['folded'])
    original_logit = response(projected,params['projected'])
    require(np.allclose(original_logit,logit,rtol=0,atol=1e-8) and np.array_equal(original_logit>0,high),
            'Portable folded deployment differs from projected rule')
    _, cost = ctx.check_fold(mean,projected,old['fit']['model'],old['folded'])
    masks = dict(rb=high,t5=cost<0,clip=predict(read(prior.CLIP)['local']['model'],pooled))
    seal(OUT/ROUTES,dict(protocol=digest(OUT/REG),panel=digest(prior.PANEL),ids=[r['id'] for r in rows],
                         conditions=proof,logit_sha256=ctx.array_hash(logit),masks={k:v.tolist() for k,v in masks.items()}))
    return masks


def confirm(rows, masks):
    require((OUT/ROUTES).is_file(), 'Missing immutable text routes')
    fixed = read(OUT/ROUTES)
    require(fixed['protocol'] == digest(OUT/REG) and fixed['panel'] == digest(prior.PANEL)
            and fixed['ids'] == [r['id'] for r in rows] and fixed['masks'] == {k:m.tolist() for k,m in masks.items()},
            'Score exactly the registered text routes in the frozen panel order')
    receipts = [root/'confirmation.json' for root in (donor.SHARED,donor.OUT)]
    require(all(p.is_file() for p in receipts),'Incomplete native endpoint sources')
    design = read(ctx.design_path('schnell'))
    for root in (donor.SHARED,donor.OUT):
        origin = read(root/'design.json')
        require(all(origin[key] == design[key] for key in ('source','feature_policy')),'Different donor design')
    src = design['source']
    require(digest(Path(src['checkpoint_path'])) == src['official']['native_checkpoint_sha256']
            and digest(Path(src['custom']['source_config'])) == src['custom']['source_sha256']
            and digest(Path(src['custom']['groups'])/'manifest.json') == src['custom']['groups_manifest_sha256'],
            'Native checkpoint or custom settings changed')
    bank, provenance = prior.archive.physical_banks(rows)
    hashes = prior.controls.source_control_checks(rows,bank,provenance)
    real = bank.pop('reference')
    arms = {**bank,**{k:np.where(mask[:,None],bank['challenger'],bank['unit']) for k,mask in masks.items()}}
    stats = prior.comparisons(arms,real)
    require(all(abs(gaussian_fid(x,real)-stats['scores'][k]) < 1e-7 for k,x in arms.items())
            and all(abs(stats['scores'][k]-provenance[k]['image_fid2000']) < 1e-7 for k in prior.controls.STATIC),
            'Independent FID or original donor measurement differs')
    selected = [hashes['challenger' if high else 'unit'][i] for i,high in enumerate(masks['rb'])]
    store_result(OUT/RESULT,dict(protocol=digest(OUT/REG),routes=digest(OUT/ROUTES),eligible=True,
                 scored_rows=len(rows),sources=provenance,source_receipts={prior.rel(p):digest(p) for p in receipts},
                 selected_png_sha256=sha256(''.join(selected).encode()).hexdigest(),statistics=stats,
                 high_counts={k:int(mask.sum()) for k,mask in masks.items()},timing_eligible=prior.clock_gate(stats['scores']),
                 measured_latency=None,new_generated_images=0))


def run(stage):
    result = freeze(stage)
    if result is None or stage == 'freeze2000':
        return
    params, rows = result
    if stage == 'confirm2000':
        require((OUT/ROUTES).is_file(), 'Freeze authenticated hard routes before opening 2000 endpoints')
    missing = prior.missing_inputs(rows)
    require(not missing,f'{len(missing)} confirmation text caches pending')
    masks = routes(params,rows,verify=stage == 'confirm2000')
    if stage == 'confirm2000':
        confirm(rows,masks)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze2000','routes2000','confirm2000'))
    args = cli.parse_args()
    with (OUT/'development256.json').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(args.stage)
