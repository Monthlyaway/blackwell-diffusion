"""Choose a native SANA text V correction by rendered FID128 and evaluate the frozen choice on FID400."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path

import numpy as np
import torch

import sana_centered_key_fid as inherited
import sana_depth_panel as depth
import sana_masked_kv_deploy as packed
import sana_masked_kv_fid as parent
import sana_masked_kv_panel as panels
import sana_null_value_fit as fit
from pixart_scope_baselines400 import timing_order
from sana_depth_confirm import require, verify_numbers

ROOT, OUT, read, record, digest, objhash = parent.ROOT, fit.OUT, parent.read, parent.record, parent.digest, parent.objhash
ROLES = ('parent', 'null', 'positive', 'both')


def weights(proposals, directions):
    baseline = packed.packed_weights(proposals, 1., 0.)
    require(set(directions) == set(fit.NAMES) and len(directions) == 20, 'Expected all 20 text V projections')
    banks = {arm: baseline.copy() for arm in ROLES}
    for name, values in directions.items():
        require(torch.equal(packed.pack_up(values['original']).view(torch.int16), baseline[name].view(torch.int16)),
                'Calibrated V differs from the physical parent at ' + name)
        for arm in ROLES[1:]:
            banks[arm][name] = packed.pack_up(values[arm])
    return banks


class Deployment:
    def __init__(self, proposals, impl, banks, arms):
        self.base = parent.NativeSANA(proposals, impl['physical_sha256'])
        self.base.activate(parent.label(parent.KEY))
        self.targets = self.base.bound.targets
        self.states = {arm: {n: banks[arm][n].to(self.targets[n].device) for n in fit.NAMES}
                       for arm in dict.fromkeys(['parent', *arms])}
        self.current = 'parent'
        for arm in self.states:
            self.activate(arm)
            require(all(torch.equal(target.detach().cpu().view(torch.int16), banks[arm][n].view(torch.int16))
                        for n, target in self.targets.items()), 'Native K/V readback differs for ' + arm)
        self.activate('parent')

    @torch.no_grad()
    def activate(self, arm):
        if self.current != arm:
            self.current = None
            for name, state in self.states[arm].items():
                self.targets[name].copy_(state)
            self.current = arm

    def image(self, arm, row):
        require(self.current == arm, 'Wrong installed V weights')
        return parent.generate_one(self.base.pipe, 'sana', row, 1024, 20)


def holdout_unopened():
    paths = [depth.OUT/'confirm400/execution.json', depth.OUT/'confirmation.json', depth.OUT/'completion.json',
             OUT/'confirm400/execution.json', OUT/'confirmation.json', OUT/'completion.json']
    require(not any(path.exists() for path in paths), 'Freeze FID128 before either study opens the shared FID400 panel')


def choose(scores):
    require(set(scores) == set(ROLES) and all(np.isfinite(scores[a]['fid']) for a in ROLES), 'Incomplete FID128 scores')
    return min(ROLES, key=lambda arm: scores[arm]['fid'])


def promotion(selected, scores, medians):
    require(set(scores) == set(medians) == {'parent', selected}
            and all(np.isfinite(s['fid']) for s in scores.values())
            and all(np.isfinite(t) and t > 0 for t in medians.values()), 'Invalid paired FID or timing')
    return selected != 'parent' and scores[selected]['fid'] < scores['parent']['fid'] and medians[selected] <= 1.05*medians['parent']


def publish(path, value, *, replay=False, numeric=()):
    if replay:
        archived = read(path)
        require(set(archived) == set(value), 'Different receipt fields at ' + str(path))
        for k in value:
            if k in numeric:
                verify_numbers(value[k], archived[k])
            else:
                require(value[k] == archived[k], 'Changed field ' + k + ' at ' + str(path))
        return archived
    record(path, value, immutable=True)
    return value


def register():
    search, previous, design = panels.load_panels()
    depth_fit, depth_line, confirm, depth_design = depth.load_panels()
    data, _, provenance = fit.parent.static_inputs()
    require(fit.plan(provenance) == read(OUT/'fit_design.json'), 'V calibration inputs changed')
    excluded = data['fit'] + data['diagnostic'] + search + previous + depth_fit + depth_line
    for name, checksum in depth_design['excluded'].items():
        require(digest(ROOT/name) == checksum, 'Changed prior panel ' + name)
        excluded.extend(read(ROOT/name))
    from audit_next_round_data import lexical
    excluded.extend(read(ROOT/'results/pixart/masked_kv_fid_v1/confirm800.json'))
    for field, normalize in [('id', str), ('prompt', lexical)]:
        keys = {normalize(r[field]) for r in confirm}
        require(len(keys) == len(confirm) and keys.isdisjoint(normalize(r[field]) for r in excluded),
                'Shared FID400 overlaps a prior panel by ' + field)
    labels = parent.groups(confirm)
    require(len(search) == 128 and len(confirm) == 400 and
            all(sorted(Counter(r['category'] for r,g in zip(confirm,labels,strict=True) if g == i).values()) == [4]*10
                for i in range(10)), 'Incorrect FID128 or category-balanced FID400 panel')
    impl = read(panels.OUT/'fid_implementation.json')
    require(impl['scorer'] == parent.policy() and impl['source_config_sha256'] == digest(parent.CONFIG)
            and all(digest(ROOT/k) == v for k,v in impl['sources'].items())
            and all(digest(ROOT/'artifacts/models/sana'/k) == v for k,v in impl['model_files_sha256'].items()),
            'Changed native generation or Clean-FID implementation')
    proposals = fit.parent.load_proposals()
    banks = weights(proposals, fit.load_directions())
    ids = {arm: packed._hash_bank(b) for arm,b in banks.items()}
    require(ids['parent'] == impl['physical_sha256']['k4_v0'] == read(panels.OUT/'selection.json')['physical_sha256']
            and len(set(ids.values())) == len(ROLES), 'Wrong parent or duplicate physical V states')
    sel, known, _, proofs, reference, binding = inherited.parent_search(search, impl)
    sha = ids['parent']
    require(sel['physical_sha256'] == sha and all(ids[a] not in known for a in ROLES[1:]),
            'A proposed V arm aliases an already rendered candidate')
    source = dict(physical=sha, score=sel['scores'][sel['winner']], feature=proofs[sha], binding=binding)
    verify_numbers(known[sha], source['score'])
    refs = {s:objhash([digest(Path(r['reference_image'])) for r in rows]) for s,rows in [('search',search),('confirm',confirm)]}
    require(refs['search'] == design['reference_hashes']['search'] == binding['references_sha256']
            and refs['confirm'] == depth_design['reference_hashes'][2], 'Changed matched reference JPEGs')
    scripts = [Path(__file__), Path(fit.__file__), Path(inherited.__file__), Path(depth.__file__),
               Path(__file__).with_name('sana_depth_confirm.py')]
    protocol = dict(model='SANA-1.6B', roles=list(ROLES), physical_sha256=ids, native_layers=200, rank=32,
                    fit_sha256=digest(OUT/'fit_receipt.json'), parent_selection_sha256=digest(panels.OUT/'selection.json'),
                    parent_implementation_sha256=digest(panels.OUT/'fid_implementation.json'), parent_search_source=source,
                    manifest_sha256=dict(search=design['manifests']['search'],confirm=depth_design['manifests'][2]),
                    rows_sha256=dict(search=objhash(search),confirm=objhash(confirm)), references_sha256=refs,
                    depth_design_sha256=digest(depth.OUT/'design.json'), groups_sha256=objhash(labels.tolist()),
                    implementation={p.name:digest(p) for p in scripts}, scorer=impl['scorer'], generator=impl['generator'],
                    optimizer='Lowest measured matched FID128 among parent, null, positive, both in that tie order. '
                              'Reuse authenticated parent images; 384 new native 20-step trajectories. Freeze before either '
                              'study opens the shared FID400 panel.',
                    confirmation='Fresh ordinary FID400 for the parent and frozen winner at matched seeds. Identical '
                                 'weights share one measurement. Ten category-balanced paired deletes and t(9) intervals. '
                                 'Time each distinct arm with three warm-ups and ten interleaved, synchronized calls.',
                    advancement='Only a distinct winner with strictly lower FID400 and at most 1.05x parent median seconds is eligible.')
    spec = OUT/'fid_protocol.json'
    if not spec.is_file():
        holdout_unopened()
        require(not (OUT/'search128/execution.json').exists() and not (OUT/'selection.json').exists(),
                'Register physical candidates before rendering search images')
    publish(spec, protocol, replay=spec.is_file())
    return search, confirm, proposals, impl, banks, protocol, reference


def evaluate(stage, rows, arms, proposals, impl, banks, spec, replay, winner=None):
    folder = OUT/('search128' if stage == 'search' else 'confirm400')
    exfile = folder/'execution.json'
    if replay:
        require(exfile.is_file(), 'Missing completed ordinary execution')
        gpu = read(exfile)['gpu']
        deployment = None
        cache = ROOT/'artifacts/embeddings/sana'
    else:
        gpu = torch.cuda.get_device_name()
        require(torch.cuda.get_device_capability() == (12,0) and '5090' in gpu, 'Requires RTX 5090 SM120')
        parent.exclusive()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        cache = parent.encode_manifest('sana', rows)
        deployment = Deployment(proposals, impl, banks, arms)
    identity = dict(gpu=gpu, references_sha256=spec['references_sha256'][stage],
                    embeddings_sha256=objhash([digest(cache/(parent.encoder_cache_key(r)+'.pt')) for r in rows]))
    require('5090' in gpu and (stage != 'search' or identity == spec['parent_search_source']['binding']),
            'Different native accelerator, references or search embeddings')
    physical = {a:spec['physical_sha256'][a] for a in arms}
    identity.update(protocol_sha256=digest(OUT/'fid_protocol.json'), stage=stage, arms=arms, physical=physical,
                    ordered_rows_sha256=objhash(rows), scorer=spec['scorer'],
                    selection_sha256=digest(OUT/'selection.json') if stage == 'confirm' else None)
    publish(exfile, identity, replay=replay or exfile.exists())
    run = digest(exfile)
    try:
        features, measured = parent.measure(folder, rows, arms, run, spec['scorer'], deployment)
        if stage == 'search':
            return features, measured
        require(not replay or (folder/'latency.json').is_file(), 'Missing paired timing')
        times = parent.benchmark(folder, deployment, rows, arms, run)
        delta = parent.paired_estimates(features[winner], features['parent'], features['reference'], parent.groups(rows))
        return dict(**measured, selected=winner, physical=physical, selection_sha256=identity['selection_sha256'],
                    new_quality_images=len(arms)*len(rows), new_timing_calls=len(arms)*13,
                    selected_minus_parent=delta, groups_sha256=spec['groups_sha256'], median_seconds=times,
                    timing_order_sha256=objhash(timing_order(rows, arms)), latency_sha256=digest(folder/'latency.json'),
                    advance=promotion(winner, measured['scores'], times))
    finally:
        if deployment is not None:
            deployment.activate('parent')


def execute(stage):
    search, confirm, proposals, impl, banks, spec, reference = register()
    if stage == 'prepare':
        return
    selection = OUT/'selection.json'
    if stage != 'search':
        require(selection.is_file(), 'Awaiting image-derived FID128 selection')
    if not selection.is_file():
        holdout_unopened()
    rendered, measured = evaluate('search', search, list(ROLES[1:]), proposals, impl, banks, spec, selection.is_file())
    require(np.array_equal(rendered['reference'], reference), 'Parent and new arms use different Inception reference features')
    scores = dict(parent=spec['parent_search_source']['score'], **measured['scores'])
    winner = choose(scores)
    if not selection.is_file():
        holdout_unopened()
    result = dict(n=len(search), selected=winner, physical=spec['physical_sha256'], scores=scores,
                  parent_source=spec['parent_search_source']['feature'], report=measured,
                  protocol_sha256=digest(OUT/'fid_protocol.json'), new_quality_images=3*len(search),
                  reused_quality_images=len(search), delta_vs_parent=scores[winner]['fid']-scores['parent']['fid'])
    if selection.is_file():
        archived = read(selection)
        inherited.matches(measured, archived['report'])
        result['report'] = archived['report']
    publish(selection, result, replay=selection.is_file(), numeric=('scores','delta_vs_parent'))
    if stage == 'search':
        return
    end = OUT/'completion.json'
    report = OUT/'confirmation.json'
    require(stage != 'verify' or end.is_file() and report.is_file(), 'No completed independent FID400')
    arms = list(dict.fromkeys(['parent', winner]))
    confirmed = evaluate('confirm', confirm, arms, proposals, impl, banks, spec, report.is_file(), winner)
    confirmed = publish(report, confirmed, replay=report.is_file(), numeric=('scores','selected_minus_parent'))
    done = dict(status='measured', n=len(confirm), selected=winner, advance=confirmed['advance'],
                selection_sha256=digest(selection), confirmation_sha256=digest(report), run=confirmed['run'],
                latency_sha256=confirmed['latency_sha256'], new_quality_images=confirmed['new_quality_images'],
                new_timing_calls=confirmed['new_timing_calls'])
    return publish(end, done, replay=end.is_file())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare','search','confirm','verify'))
    args = cli.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'.fid.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args.stage)
