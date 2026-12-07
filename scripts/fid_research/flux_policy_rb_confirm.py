"""Freeze expected-FID T5 rules from text alone and score archived ordinary MJHQ2000 endpoints."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import t

from audit_next_round_data import lexical
import flux_context_gain as previous
import flux_schnell_context_confirm2000 as controls
from flux_lite_qkv_protocol import seal
from flux_prompt_response import predict, response
from pixart_poll_winner import store_result
from search_fid_features import fid_terms
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import digest, read, require


archive = controls.replay
ROOT, PANEL = archive.ROOT, archive.PANEL
OUT = ROOT/'results/flux/policy_expected_fid_v1'
REG, RULE, ROUTES, RESULT = ('confirm2000_protocol.json','rule2000.json','routes2000.json','confirmation2000.json')
TRAIN = OUT/'selection.json'
T5 = previous.OUT/'selection.json'
CLIP = archive.FIT/'selection.json'
POLICIES = ('rb', 't5', 'clip')
BASELINES = ('unit', 'challenger', 'official', 't5', 'clip')


def rel(path):
    return str(path.resolve().relative_to(ROOT))


def sources():
    return [Path(__file__), Path(previous.__file__), Path(archive.__file__), Path(controls.__file__),
            Path(archive.donor.__file__), Path(predict.__code__.co_filename), Path(fid_terms.__code__.co_filename),
            Path(gaussian_fid.__code__.co_filename), PANEL, T5, CLIP, previous.TRAIN, previous.PANELS['schnell'],
            previous.ROOT/'results/fid_protocol/real_fit2500/manifest.json',
            previous.design_path('schnell'), ROOT/'artifacts/embeddings/flux/provenance.json',
            archive.donor.SHARED/'design.json', archive.donor.OUT/'design.json']


def register():
    rows = read(PANEL)
    require(len(rows) == 2000 and sorted(Counter(r['category'] for r in rows).values()) == [200]*10, 'Different panel')
    dev = [*read(previous.TRAIN), *read(previous.PANELS['schnell']), *read(ROOT/'results/fid_protocol/real_fit2500/manifest.json')]
    for key in (lambda r:r['id'], lambda r:lexical(r['prompt']), lambda r:r['reference_image']):
        chosen = {key(r) for r in rows}
        require(len(chosen) == 2000 and chosen.isdisjoint(map(key,dev)), 'Repeated ID, prompt or real input path')
    path = OUT/REG
    if not path.exists():
        require(not any((root/'confirmation.json').exists() for root in (archive.donor.SHARED,archive.donor.OUT)),
                'Cannot preregister after donor scores are published')
    now = read(path)['registered_utc'] if path.exists() else datetime.now(timezone.utc).isoformat()
    seal(path,dict(registered_utc=now, sources={rel(p):digest(p) for p in sources()}, n=2000,
                   rule='Train on development data only. Freeze selection, folded FP64 4096-vector and intercept first. '
                        'Route to FF gain 1.0625 exactly when the full 256-token BF16 T5 mean in FP64 dotted with '
                        'the frozen vector plus intercept is positive; otherwise use unit. No confirmation threshold fitting.',
                   gates='An ineligible training diagnostic closes this experiment. An eligible rule and all 2000 '
                         'text-only routes must be immutable before opening any confirmation image-feature bank. '
                         'Only a realized FID2000 strictly below unit, gain 1.0625 and old T5 qualifies for ordinary timing.',
                   contrasts='RB minus unit, FF 1.0625, offline old projected-T5 and local CLIP policies, and official Nunchaku. '
                             'Each routed vector is the original scored native PNG feature of its selected endpoint. '
                             'All six arms share the actual real JPEG covariance. Report ten joint delete groups '
                             'of 200 prompt/real pairs from NumPy PCG64(20261207) and a two-sided t95 interval.',
                   sources_scope='The 128 and 256 panels were development. Thresholds and text statistics are frozen '
                                 'before these confirmation banks are opened. Endpoint reuse measures realized FID, '
                                 'conditional on these stored images. Timing and fresh policy generation are separate.'))
    return rows


def weights(model):
    w, b = np.asarray(model['weights'], dtype=np.float64), float(model['intercept'])
    require(w.shape == (4096,) and np.isfinite(w).all() and np.isfinite(b), 'Wrong folded T5 policy')
    return w,b


def hard(mean, model):
    w,b = weights(model)
    require(mean.ndim == 2 and mean.shape[1] == len(w) and mean.dtype == np.float64 and np.isfinite(mean).all(),
            'Expected the full FP64 T5 mean')
    value = mean@w + b
    require(np.isfinite(value).all(), 'Invalid T5 logit')
    return value > 0, value


def input_sources():
    paths = [TRAIN, OUT/'protocol.json', OUT/'diagnostic.json',
             *(Path(__file__).with_name('flux_policy_rb_'+name+'.py') for name in ('fit','math'))]
    return {rel(p): digest(p) for p in paths}


def rule(require_frozen=False):
    fitted = read(TRAIN)
    eligible = fitted['eligible']
    require(type(eligible) is bool, 'Training eligibility must be Boolean')
    diagnostic = read(OUT/'diagnostic.json')
    require(fitted['protocol'] == diagnostic['protocol'] == digest(OUT/'protocol.json')
            and fitted['diagnostic'] == digest(OUT/'diagnostic.json') and diagnostic['decision'] is eligible,
            'Training decision or protocol changed')
    if eligible:
        weights(fitted['folded'])
    path = OUT/RULE
    if require_frozen:
        require(path.is_file(), 'Freeze trained rule before computing any confirmation routes')
    if not path.exists():
        require(not any((root/'confirmation.json').exists() for root in (archive.donor.SHARED,archive.donor.OUT)),
                'Cannot first freeze the fitted rule after donor scores are published')
    stamp = read(path)['frozen_utc'] if path.exists() else datetime.now(timezone.utc).isoformat()
    obj = dict(frozen_utc=stamp, registration=digest(OUT/REG), sources=input_sources(), eligible=eligible,
               folded=fitted['folded'] if eligible else None, panel=digest(PANEL))
    seal(path,obj)
    if not eligible:
        store_result(OUT/RESULT,dict(registration=obj['registration'], rule=digest(path), eligible=False,
                                     scored_rows=0, timing_eligible=False, reason='Training diagnostic stopped the policy.'))
    return obj


def missing_inputs(rows):
    cache = ROOT/'artifacts/embeddings/flux'
    return [r['id'] for r in rows if not (cache/(previous.encoder_cache_key(r)+'.pt')).is_file()]


def route(rows, frozen, *, verify=False):
    require(frozen['eligible'], 'Ineligible rule cannot produce routes')
    if verify:
        require((OUT/ROUTES).is_file(), 'Freeze all text-only routes before opening donor measurements')
    expect = read(previous.design_path('schnell'))['source']['official']['encoder_provenance']
    require(read(ROOT/'artifacts/embeddings/flux/provenance.json') == expect, 'Wrong schnell encoder')
    t5 = read(T5)['models']['schnell']
    w,b,source = previous.read_weights('schnell',full=False)
    require(t5['checkpoint'] == source and source['source'] == expect['sha256'], 'Different frozen T5 input projection')
    means, projected, pooled, proof = previous.gather('schnell',rows,w,b,source)
    _, t5_cost = previous.check_fold(means,projected,t5['fit']['model'],t5['folded'])
    clip_model = read(CLIP)['local']['model']
    rb, logits = hard(means,frozen['folded'])
    fitted = read(TRAIN)
    projected_logits = response(projected,fitted['projected'])
    require(fitted['checkpoint'] == source and np.allclose(projected_logits,logits,rtol=0,atol=1e-8)
            and np.array_equal(projected_logits > 0,rb), 'Expected-FID head differs from folded routing')
    masks = {'rb':rb, 't5':t5_cost < 0, 'clip':predict(clip_model,pooled)}
    values = dict(registration=digest(OUT/REG), rule=digest(OUT/RULE), panel=digest(PANEL),
                  ids=[r['id'] for r in rows], encoder=expect['sha256'], text=proof,
                  controls={'t5':digest(T5), 'clip':digest(CLIP)}, rb_logit_sha256=previous.array_hash(logits),
                  routes={k:v.tolist() for k,v in masks.items()})
    seal(OUT/ROUTES,values)
    return masks


def comparisons(arms, real):
    n = len(real)
    require(set(arms) == {'rb',*BASELINES} and n >= 20 and n%10 == 0 and all(x.shape == real.shape for x in arms.values()),
            'Invalid matched endpoint panel')
    blocks = np.random.default_rng(20261207).permutation(n).reshape(10,-1)
    scores = {name:fid_terms(x,real)['fid'] for name,x in arms.items()}
    draws = {key:[] for key in BASELINES}
    for drop in blocks:
        keep = np.ones(n,dtype=bool)
        keep[drop] = False
        y = real[keep]
        rb = fid_terms(arms['rb'][keep],y)['fid']
        for key in BASELINES:
            draws[key].append(rb-fid_terms(arms[key][keep],y)['fid'])
    paired = {}
    for k in BASELINES:
        delta = scores['rb']-scores[k]
        se = float(3*np.std(draws[k]))
        width = float(t.ppf(.975,9))*se
        paired[k] = dict(delta=delta,deleted=draws[k],se=se,t95=[delta-width,delta+width])
    return dict(scores=scores, rb_minus=paired, omitted_indices=blocks.tolist())


def clock_gate(scores):
    return all(scores['rb'] < scores[k] for k in ('unit','challenger','t5'))


def confirm(rows):
    require((OUT/RULE).is_file(), 'No frozen expected-FID policy')
    frozen = rule(require_frozen=True)
    if not frozen['eligible']:
        return
    require((OUT/ROUTES).is_file(), 'Freeze complete text routes before accessing image FID')
    # Independently reproduce raw text routes before opening the first donor endpoint.
    masks = route(rows,frozen,verify=True)
    for path in (archive.donor.SHARED/'confirmation.json', archive.donor.OUT/'confirmation.json'):
        require(path.is_file(), 'Incomplete physical donor: '+str(path))
    dsn = read(previous.design_path('schnell'))
    require(all(read(p/'design.json')['source'] == dsn['source'] and read(p/'design.json')['feature_policy'] == dsn['feature_policy']
                for p in (archive.donor.SHARED,archive.donor.OUT)), 'Different generation/scoring provenance')
    source = dsn['source']
    require(digest(Path(source['checkpoint_path'])) == source['official']['native_checkpoint_sha256']
            and digest(Path(source['custom']['source_config'])) == source['custom']['source_sha256']
            and digest(Path(source['custom']['groups'])/'manifest.json') == source['custom']['groups_manifest_sha256'],
            'Different native checkpoint, custom group metadata or configuration')
    bank, provenance = archive.physical_banks(rows)
    hashes = controls.source_control_checks(rows,bank,provenance)
    real = bank.pop('reference')
    arms = dict(bank)
    for name, mask in masks.items():
        arms[name] = np.where(mask[:,None],bank['challenger'],bank['unit'])
    stats = comparisons(arms, real)
    require(all(abs(gaussian_fid(x,real)-stats['scores'][k]) < 1e-7 for k,x in arms.items()) and
            all(abs(stats['scores'][k]-provenance[k]['image_fid2000']) < 1e-7 for k in controls.STATIC),
            'Independent image FID or historical control score disagrees')
    selected = [hashes['challenger' if flag else 'unit'][i] for i,flag in enumerate(masks['rb'])]
    store_result(OUT/RESULT,dict(registration=digest(OUT/REG), rule=digest(OUT/RULE), routes=digest(OUT/ROUTES),
        scored_rows=len(real), eligible=True, source_receipts={rel(p):digest(p) for p in
        (archive.donor.SHARED/'confirmation.json', archive.donor.OUT/'confirmation.json')}, sources=provenance,
        selected_png_sha256=sha256(''.join(selected).encode()).hexdigest(), high_counts={k:int(m.sum()) for k,m in masks.items()},
        statistics=stats, timing_eligible=clock_gate(stats['scores']), measured_latency=None, new_generated_images=0))


def run(stage):
    rows = register()
    if stage == 'register2000':
        return
    if stage == 'confirm2000':
        confirm(rows)
        return
    frozen = rule(require_frozen=stage == 'routes2000')
    if not frozen['eligible']:
        return
    absent = missing_inputs(rows)
    if absent:
        if stage == 'routes2000':
            raise FileNotFoundError(f'{len(absent)} missing text caches; first {absent[0]}')
        print(f'Frozen policy; {len(absent)} of {len(rows)} text caches pending.',flush=True)
        return
    route(rows,frozen)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('register2000','freeze2000','routes2000','confirm2000'))
    stage = cli.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.confirm2000.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(stage)
