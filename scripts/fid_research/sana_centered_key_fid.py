"""Test two within-prompt-centered SANA K corrections at the V amplitude chosen by the parent FID search."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

import sana_masked_kv_fid as parent
from sana_masked_kv_deploy import PackedKV, packed_hash
from sana_masked_kv_panel import OUT as PARENT
from sana_masked_kv_proposal import NAMES

OUT = PARENT.parent / 'centered_key_fid_v1'
ROLES = ('parent', 'centered_half', 'centered_full')
K_VALUES = (.5, 1.)
V_VALUES = (0., .25, .5, .75, 1.)
read, record, digest, objhash = parent.read, parent.record, parent.digest, parent.objhash


def prepare():
    import sana_centered_key_fit as fit

    base, search, confirm, original, impl = parent.prepare()
    if base != PARENT or fit.OUT != OUT:
        raise ValueError('Centered K experiment points at another fit or parent')
    centered = fit.load_proposals()
    if set(original) != set(centered) or set(centered) != set(NAMES):
        raise ValueError('Expected 40 paired K/V projections')
    for name in NAMES:
        if not torch.equal(centered[name][0].view(torch.int16), original[name][0].view(torch.int16)):
            raise ValueError('Centered direction changes the original rank32 weight')
        if name.endswith('to_v') and not torch.equal(centered[name][1].view(torch.int16), original[name][1].view(torch.int16)):
            raise ValueError('Centered fit differs from the registered parent V correction')
    grid = {parent.label((k, v)): packed_hash(centered, k, v) for k in K_VALUES for v in V_VALUES}
    scripts = Path(__file__).resolve().parent
    contract = dict(parent_design_sha256=digest(PARENT / 'design.json'),
        centered_fit_sha256=digest(fit.RECEIPT), centered_archive_sha256=digest(fit.ARCHIVE),
        parent_implementation_sha256=digest(PARENT / 'fid_implementation.json'),
        centered_physical_sha256=grid, search_n=128, confirm_n=400,
        sources={p.name:digest(p) for p in (Path(__file__), Path(fit.__file__), Path(parent.__file__),
                 scripts / 'sana_masked_kv_deploy.py', scripts / 'pixart_kv_fid_search.py')},
        search='Fix V to the realized FID128 winner of the masked K/V study. Compare the parent against centered K at 0.5 and 1.0. Reuse matching packed weights by SHA256. Choose by lowest measured matched FID128; ties in parent, half, full order.',
        confirmation='Freeze choice before opening either FID400 result. Reuse completed parent FID400 baseline and winner features, generate only a newly selected physical candidate. Compute paired candidate minus baseline and candidate minus parent intervals using the same ten category-balanced omissions. Fresh matched ordinary interleaved latency across distinct physical arms.',
        generalization='FID400 is used once for this predeclared comparison; both optimizers use the same search and development rows.',
        gate='A distinct newly selected checkpoint advances on lower ordinary FID400 and median latency at most 1.05 times baseline, using the parent deployment rule. Report the separate contrast with the parent winner.')
    path = OUT / 'fid_protocol.json'
    if not path.exists() and any(p.exists() for p in [PARENT / 'selection.json', OUT / 'search128/execution.json', OUT / 'selection.json']):
        raise ValueError('Register the conditional K hypothesis before either winner is measured')
    record(path, contract, immutable=True)
    return search, confirm, original, centered, impl, contract


def execution(folder, stage, rows, impl, expected_hash, expected_physical):
    """Read a completed ordinary panel and verify every image, feature cache, and its source weights."""
    receipt = folder / 'execution.json'
    ex = read(receipt)
    arms = ex['arms']
    if (ex['stage'] != folder.name or ex['ordered_rows_sha256'] != objhash(rows) or
            ex['implementation_sha256'] != expected_hash or ex['physical'] != {a:expected_physical[a] for a in arms}
            or ex['references_sha256'] != impl['reference_hashes'][stage] or '5090' not in ex['gpu']
            or not arms or len(arms) != len(set(arms))):
        raise ValueError('Cached panel is inconsistent with the measured physical candidate or data')
    banks, report = parent.measure(folder, rows, arms, digest(receipt), impl['scorer'], None)
    return ex, banks, report


def matches(report, archived):
    for key, value in report.items():
        if key == 'scores':
            if set(value) != set(archived[key]) or any(
                set(terms) != set(archived[key][a]) or any(abs(n - archived[key][a][k]) > 1e-7 for k,n in terms.items())
                for a, terms in value.items()):
                raise ValueError('Recomputed feature scores differ from frozen receipt')
        elif archived[key] != value:
            raise ValueError(f'Frozen feature receipt differs at {key}')


def retain(known, features, proofs, folder, physical, banks, report):
    for arm, sha in physical.items():
        if sha in known:
            raise ValueError('Duplicate measured physical arm in a split')
        known[sha] = report['scores'][arm]
        features[sha] = banks[arm]
        proofs[sha] = dict(feature=str((folder / 'features' / (arm + '.npz')).relative_to(parent.ROOT)),
                           sha256=report['feature_sha256'][arm], run=report['run'])
    return banks['reference']


def parent_search(rows, impl):
    sel = read(PARENT / 'selection.json')
    proposal = read(PARENT / 'proposal.json')
    ids = impl['physical_sha256']
    if (sel['proposal_sha256'] != digest(PARENT / 'proposal.json') or sel['n'] != len(rows) or
            proposal['implementation_sha256'] != digest(PARENT / 'fid_implementation.json')):
        raise ValueError('Parent FID search is missing a frozen selection')
    points = list(parent.PROBES)
    proposed = tuple(proposal['point'])
    if proposed not in points:
        points.append(proposed)
    arms, aliases = parent.physical_arms(points, ids)
    first_arms, _ = parent.physical_arms(parent.PROBES, ids)
    extra = set(arms) - set(first_arms)
    expected = {'probes':list(first_arms)}
    if extra:
        expected['adaptive'] = [a for a in arms if a in extra]
    if set(sel['reports']) != set(expected) or sel['aliases'] != aliases or proposal['new_physical'] != bool(extra):
        raise ValueError('Parent search measurements do not cover the frozen candidates')
    known, features, proofs, scores = {}, {}, {}, {}
    reference = None
    search_binding = None
    for tag, names in expected.items():
        folder = PARENT / ('probes128' if tag == 'probes' else 'adaptive128')
        ex, banks, report = execution(folder, 'search', rows, impl, digest(PARENT / 'fid_implementation.json'), ids)
        if ex['arms'] != names or (tag == 'adaptive' and ex['proposal_sha256'] != sel['proposal_sha256']):
            raise ValueError('Parent search arm order or adaptive source changed')
        matches(report, sel['reports'][tag])
        if tag == 'probes':
            search_binding = {k:ex[k] for k in ('gpu','references_sha256','embeddings_sha256')}
            matches(report, proposal['probes'])
            reconstructed, _ = parent.predict({p:banks[aliases[parent.label(p)]] for p in parent.PROBES}, banks['reference'])
            if reconstructed != proposed:
                raise ValueError('Parent adaptive probe differs from its feature secant')
        elif any(ex[k] != v for k, v in search_binding.items()):
            raise ValueError('Parent adaptive probe used a different source')
        ref = retain(known, features, proofs, folder, ex['physical'], banks, report)
        if reference is not None and not np.array_equal(ref,reference):
            raise ValueError('Reference features differ across parent queries')
        reference = ref
        scores.update(report['scores'])
    best = parent.select(points, aliases, scores)
    if (sel['gains'] != list(best) or sel['winner'] != aliases[parent.label(best)] or
            sel['physical_sha256'] != ids[parent.label(best)]):
        raise ValueError('Parent winner differs from minimum realized FID128')
    return sel, known, features, proofs, reference, search_binding


def role_points(sel, contract):
    v = sel['gains'][1]
    points = {'parent':('parent',tuple(sel['gains']))}
    points.update({role:('centered',(k,v)) for role,k in zip(ROLES[1:],K_VALUES,strict=True)})
    ids = {'parent':sel['physical_sha256']}
    ids.update({a:contract['centered_physical_sha256'][parent.label(p)] for a,(owner,p) in points.items() if owner=='centered'})
    return points, ids


def new_arms(roles, ids, known):
    seen = set(known)
    arms = []
    for role in roles:
        if ids[role] not in seen:
            arms.append(role)
            seen.add(ids[role])
    return arms


def choose(ids, known):
    fids = [known[ids[arm]]['fid'] for arm in ROLES]
    if not np.isfinite(fids).all():
        raise ValueError('Unmeasured or nonfinite search loss')
    return ROLES[int(np.argmin(fids))]


class SwitchWeights:
    """Two fitted direction banks on one packed ordinary model with a common baseline."""
    def __init__(self, original, centered, impl, points, ids):
        base = parent.NativeSANA(original,impl['physical_sha256'])
        self.pipe = base.pipe
        self.banks = {'parent':base.bound, 'centered':PackedKV(self.pipe.transformer,centered)}
        self.points, self.ids = points, ids
        self.current = None

    def activate(self, arm):
        if self.current == arm:
            return
        owner, point = self.points[arm]
        if self.current is not None:
            previous = self.points[self.current][0]
            if previous != owner:
                self.banks[previous].set_gains(0.,0.)
        if self.banks[owner].set_gains(*point) != self.ids[arm]:
            raise ValueError('Deployed rank32 weights differ from search selection')
        self.current = arm

    def image(self, arm, row):
        if arm != self.current:
            raise ValueError('Wrong active native checkpoint')
        return parent.generate_one(self.pipe, 'sana', row, 1024, 20)


def device_binding(stage, rows, expected):
    if ('5090' not in torch.cuda.get_device_name() or torch.cuda.get_device_capability() != (12,0)):
        raise ValueError('Expected native SM120 on the 5090')
    parent.exclusive()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    cache = parent.encode_manifest('sana', rows)
    binding = dict(gpu=torch.cuda.get_device_name(),
                   references_sha256=objhash([digest(Path(r['reference_image'])) for r in rows]),
                   embeddings_sha256=objhash([digest(cache / (parent.encoder_cache_key(r) + '.pt')) for r in rows]))
    if binding != expected:
        raise ValueError(f'Centered {stage} does not match parent references, embeddings, or GPU')
    return binding


def search_fid(rows, original, centered, impl, contract, *, verify=False):
    frozen = OUT / 'selection.json'
    verify = verify or frozen.exists()
    if not frozen.exists() and ((PARENT / 'confirmation.json').exists() or (OUT / 'confirmation.json').exists()):
        raise ValueError('Centered search must be frozen before the confirmation scores')
    sel, known, features, proofs, reference, prior = parent_search(rows,impl)
    parent_sel = digest(PARENT / 'selection.json')
    protocol = digest(OUT / 'fid_protocol.json')
    points, ids = role_points(sel,contract)
    new = new_arms(ROLES,ids,known)
    assignment = dict(protocol_sha256=protocol, parent_selection_sha256=parent_sel,
                      points={k:[name,list(p)] for k,(name,p) in points.items()}, physical=ids,
                      new_arms=new, parent_features={sha:p for sha,p in proofs.items() if sha in ids.values()})
    record(OUT / 'search_assignment.json',assignment,immutable=True)
    folder = OUT / 'search128'
    if new:
        deployment = None
        if not verify:
            device_binding('search',rows,prior)
            deployment = SwitchWeights(original,centered,impl,points,ids)
        binding = dict(prior, implementation_sha256=protocol, assignment_sha256=digest(OUT / 'search_assignment.json'))
        banks, report = parent.panel(folder,rows,new,dict(impl,physical_sha256=ids),binding,deployment)
        ref = retain(known,features,proofs,folder,{a:ids[a] for a in new},banks,report)
        if not np.array_equal(reference,ref):
            raise ValueError('Parent and centered FID128 used different reference features')
    winner = choose(ids,known)
    result = dict(n=len(rows), parent_selection_sha256=parent_sel, protocol_sha256=protocol,
                  assignment_sha256=digest(OUT / 'search_assignment.json'), winner=winner,
                  weights_sha256=ids[winner], gains=list(points[winner][1]), roles=ids,
                  scores={a:known[ids[a]] for a in ROLES}, features={a:proofs[ids[a]] for a in ROLES},
                  new_images=len(rows)*len(new))
    if verify and not frozen.exists():
        raise ValueError('No frozen centered K selection to verify')
    record(frozen,result,immutable=True)
    return result, points, ids


def confirm_fid(rows, selection, points, ids, original, centered, impl):
    source = read(PARENT / 'completion.json')
    confirmation = read(PARENT / 'confirmation.json')
    if (not confirmation['complete'] or source['status'] != 'measured' or source['n'] != len(rows) or
            source['confirmation_sha256'] != digest(PARENT / 'confirmation.json') or
            source['selection_sha256'] != selection['parent_selection_sha256'] or
            confirmation['selection_sha256'] != source['selection_sha256']):
        raise ValueError('Complete the matched parent confirmation first')
    base = impl['physical_sha256'][parent.label(parent.BASE)]
    ids = dict(ids,baseline=base)
    points = dict(points,baseline=('parent',parent.BASE))
    old = PARENT / 'confirm400'
    ex, banks, report = execution(old,'confirm',rows,impl,digest(PARENT / 'fid_implementation.json'),impl['physical_sha256'])
    if (ex['selection_sha256'] != source['selection_sha256'] or
            ex['physical'][confirmation['roles']['selected']] != ids['parent'] or
            ex['physical'][confirmation['roles']['baseline']] != base or set(ex['physical'].values()) != {base,ids['parent']}):
        raise ValueError('Parent confirmation does not cover both required physical controls')
    matches(report,confirmation)
    scores, features, proofs = {}, {}, {}
    ref = retain(scores,features,proofs,old,ex['physical'],banks,report)
    selected = selection['winner']
    roles = list(dict.fromkeys(['baseline','parent',selected]))
    unique = new_arms(roles,ids,set())
    new = new_arms(roles,ids,scores)
    prior = {k:ex[k] for k in ('gpu','references_sha256','embeddings_sha256')}
    binding = dict(device_binding('confirm',rows,prior), implementation_sha256=digest(OUT / 'fid_protocol.json'),
                   selection_sha256=digest(OUT / 'selection.json'), parent_confirmation_sha256=source['confirmation_sha256'])
    deployment = SwitchWeights(original,centered,impl,points,ids)
    if new:
        folder = OUT / 'confirm400'
        fresh, measured = parent.panel(folder,rows,new,dict(impl,physical_sha256=ids),binding,deployment)
        new_ref = retain(scores,features,proofs,folder,{a:ids[a] for a in new},fresh,measured)
        if not np.array_equal(ref,new_ref):
            raise ValueError('Parent and centered FID400 used different reference features')
    labels = parent.groups(rows)
    contrast = {a:parent.paired_estimates(features[ids[selected]],features[ids[a]],ref,labels) for a in ('baseline','parent')}
    clock = OUT / 'timing'
    record(clock / 'execution.json',dict(binding,arms=unique,physical={a:ids[a] for a in unique}),immutable=True)
    medians = parent.benchmark(clock,deployment,rows,unique,digest(clock / 'execution.json'))
    by_sha = {ids[a]:medians[a] for a in unique}
    latency = {a:by_sha[ids[a]] for a in roles}
    advance = (ids[selected] not in {base,ids['parent']} and contrast['baseline']['full']['delta']['fid'] < 0
               and latency[selected] <= 1.05 * latency['baseline'])
    result = dict(n=len(rows),selected=selected,gains=selection['gains'], selection_sha256=binding['selection_sha256'],
                  parent_confirmation_sha256=source['confirmation_sha256'], roles={a:ids[a] for a in roles},
                  scores={a:scores[ids[a]] for a in roles}, features={a:proofs[ids[a]] for a in roles},
                  candidate_minus=contrast, group_assignments_sha256=objhash(labels.tolist()), median_seconds=latency,
                  latency_sha256=digest(clock / 'latency.json'), new_confirmation_images=len(rows)*len(new),advance=advance)
    record(OUT / 'confirmation.json',result,immutable=True)
    record(OUT / 'completion.json',dict(status='measured',n=len(rows),advance=advance,
           confirmation_sha256=digest(OUT / 'confirmation.json'),selection_sha256=binding['selection_sha256']),immutable=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','search','confirm'))
    stage = parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT / '.fid.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        search, confirm, original, centered, impl, contract = prepare()
        if stage == 'prepare':
            return
        if stage == 'confirm' and (not (OUT / 'selection.json').exists() or not (PARENT / 'completion.json').exists()):
            raise ValueError('Freeze centered K selection and complete the parent comparison first')
        sel, points, ids = search_fid(search,original,centered,impl,contract,verify=stage=='confirm')
        if stage == 'confirm':
            confirm_fid(confirm,sel,points,ids,original,centered,impl)


if __name__ == '__main__':
    main()
