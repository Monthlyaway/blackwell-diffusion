"""Compare the local reconstruction and image FID search objectives on identical native SANA directions."""
import argparse
import fcntl
from pathlib import Path

import numpy as np

import sana_centered_key_fid as shared
import sana_local_vs_fid as local
import sana_masked_kv_fid as parent
from sana_masked_kv_proposal import NAMES

OUT = local.OUT
PARENT = shared.PARENT
read, record, digest = parent.read, parent.record, parent.digest
ROLES = ('baseline','local','five_fid','adaptive')
PAIRS = [('local','five_fid'),('adaptive','local'),('adaptive','baseline'),
         ('local','baseline'),('five_fid','baseline'),('adaptive','five_fid')]


def checked_local(plan, result):
    if (result['parent_implementation_sha256'] != plan['parent_implementation_sha256']
            or plan['candidates'] != [list(p) for p in parent.PROBES]
            or result['n'] != 250 or result['generated_images'] != 0 or set(result['layers']) != set(NAMES)):
        raise ValueError('Local training score does not match the five frozen native configurations')
    scores = {}
    for point in parent.PROBES:
        ratios = []
        for name, losses in result['layers'].items():
            if set(losses) != {'0.0','0.5','1.0'} or not all(np.isfinite(v) and v >= 0 for v in losses.values()) or losses['0.0'] <= 0:
                raise ValueError('Invalid reconstruction losses')
            ratios.append(losses[str(point[int(name.endswith('to_v'))])] / losses['0.0'])
        scores[parent.label(point)] = sum(ratios) / len(ratios)
    if (set(result['local_scores']) != set(scores) or any(not np.isclose(v, result['local_scores'][a], atol=1e-12,rtol=0)
            for a,v in scores.items())):
        raise ValueError('Local layer-relative scores disagree with the frozen objective')
    best = min(parent.PROBES,key=lambda p:scores[parent.label(p)])
    if list(best) != result['gains'] or parent.label(best) != result['winner']:
        raise ValueError('Local winner differs from the first minimum in the five-probe order')
    return best


def prepare():
    root,search,confirm,original,impl = parent.prepare()
    if root != PARENT:
        raise ValueError('Parent directory differs')
    design = local.register()
    result = read(OUT / 'local_selection.json')
    if result['design_sha256'] != digest(OUT / 'design.json'):
        raise ValueError('Local objective differs from the frozen design')
    point = checked_local(design,result)
    protocol = dict(local_design_sha256=result['design_sha256'],local_selection_sha256=digest(OUT / 'local_selection.json'),
        parent_implementation_sha256=digest(root / 'fid_implementation.json'),confirm_n=len(confirm),search_n=len(search),
        pairs=PAIRS, estimator='Matched ordinary FID128 and FID400; ten paired category-balanced omissions, t(9) prompt sensitivity.',
        timing='Separate 3 warmups and 10 timed ordinary native calls per distinct physical arm, using matched prompt blocks.',
        sources={p.name:digest(p) for p in (Path(__file__), Path(parent.__file__), Path(shared.__file__), Path(local.__file__))})
    # JSON lists are used throughout the immutable record.
    protocol['pairs'] = [list(pair) for pair in PAIRS]
    path = OUT / 'implementation.json'
    if not path.exists() and (PARENT / 'confirmation.json').exists():
        raise ValueError('Freeze comparison before the held-out FIDs are published')
    record(path,protocol,immutable=True)
    return search, confirm, original, impl, point


def assignments(local_point, parent_choice, impl, scores):
    ids = impl['physical_sha256']
    values = [scores[ids[parent.label(p)]]['fid'] for p in parent.PROBES]
    if not np.isfinite(values).all():
        raise ValueError('Invalid five-point FID scores')
    five = parent.PROBES[int(np.argmin(values))]
    points = [parent.BASE,local_point,five,tuple(parent_choice['gains'])]
    return {a:parent.label(p) for a,p in zip(ROLES,points,strict=True)}


def freeze(rows, impl, local_point):
    path = OUT / 'selection.json'
    if not path.exists() and (PARENT / 'confirmation.json').exists():
        raise ValueError('The objective comparison must be frozen before FID400')
    chosen, scores, _, proofs, _, _ = shared.parent_search(rows,impl)
    labels = assignments(local_point,chosen,impl,scores)
    physical = {role:impl['physical_sha256'][arm] for role,arm in labels.items()}
    if physical['adaptive'] != chosen['physical_sha256']:
        raise ValueError('Mismatched parent FID optimizer')
    five = {parent.label(point):scores[impl['physical_sha256'][parent.label(point)]]['fid'] for point in parent.PROBES}
    costs = dict(local=0,five_fid=len(set(impl['physical_sha256'][a] for a in five))*len(rows),adaptive=len(proofs)*len(rows))
    result = dict(n=len(rows),protocol_sha256=digest(OUT / 'implementation.json'),
                  parent_selection_sha256=digest(PARENT / 'selection.json'),local_selection_sha256=digest(OUT / 'local_selection.json'),
                  roles=labels,physical=physical, search_scores={a:scores[k] for a,k in physical.items()}, five_probe_fid128=five,
                  training_features={a:proofs[k] for a,k in physical.items()}, optimizer_generated_images=costs)
    record(path,result,immutable=True)
    return result


def confirm_fid(rows,original,impl,choice):
    record_end = read(PARENT / 'completion.json')
    old = read(PARENT / 'confirmation.json')
    if (record_end['status'] != 'measured' or record_end['n'] != len(rows) or not old['complete']
            or record_end['confirmation_sha256'] != digest(PARENT / 'confirmation.json')
            or record_end['selection_sha256'] != choice['parent_selection_sha256'] or old['selection_sha256'] != record_end['selection_sha256']):
        raise ValueError('Parent FID400 has not been verified against its selection')
    ids = choice['physical']
    labels = choice['roles']
    impl_sha = digest(PARENT / 'fid_implementation.json')
    old_folder = PARENT / 'confirm400'
    ex,banks,report = shared.execution(old_folder,'confirm',rows,impl,impl_sha,impl['physical_sha256'])
    if (ex['selection_sha256'] != choice['parent_selection_sha256']
            or ex['physical'][old['roles']['baseline']] != ids['baseline'] or ex['physical'][old['roles']['selected']] != ids['adaptive']
            or set(ex['physical'].values()) != {ids['baseline'],ids['adaptive']}):
        raise ValueError('Inconsistent parent FID400 checkpoints')
    shared.matches(report,old)
    scores,features,proofs = {},{},{}
    real = shared.retain(scores,features,proofs,old_folder,ex['physical'],banks,report)
    new = [labels[a] for a in shared.new_arms(ROLES,ids,scores)]
    if len(new)>2:
        raise ValueError('Only local and five-point choices can require additional confirmation')
    binding = shared.device_binding('confirm',rows,{k:ex[k] for k in ('gpu','references_sha256','embeddings_sha256')})
    binding.update(implementation_sha256=digest(OUT / 'implementation.json'), selection_sha256=digest(OUT / 'selection.json'),
                   parent_confirmation_sha256=record_end['confirmation_sha256'])
    deployment = parent.NativeSANA(original,impl['physical_sha256'])
    if new:
        folder = OUT / 'confirm400'
        extra,measured = parent.panel(folder,rows,new,impl,binding,deployment)
        matched = shared.retain(scores,features,proofs,folder,{a:impl['physical_sha256'][a] for a in new},extra,measured)
        if not np.array_equal(real,matched):
            raise ValueError('Extra checkpoints used different MJHQ feature rows')
    unique = shared.new_arms(ROLES,ids,set())
    timed = [labels[a] for a in unique]
    clock = OUT / 'timing'
    record(clock / 'execution.json',dict(binding,arms=timed,physical={a:impl['physical_sha256'][a] for a in timed}),immutable=True)
    seconds = parent.benchmark(clock,deployment,rows,timed,digest(clock / 'execution.json'))
    per_physical = {ids[a]:seconds[labels[a]] for a in unique}
    groups = parent.groups(rows)
    evidence = {}
    for a,b in PAIRS:
        key = (ids[a],ids[b])
        if key not in evidence:
            evidence[key] = parent.paired_estimates(features[key[0]],features[key[1]],real,groups)
    result = dict(n=len(rows),selection_sha256=binding['selection_sha256'],parent_confirmation_sha256=binding['parent_confirmation_sha256'],
                  roles=labels,physical=ids,search_scores=choice['search_scores'],scores={a:scores[k] for a,k in ids.items()},
                  contrasts={a+'_minus_'+b:evidence[(ids[a],ids[b])] for a,b in PAIRS}, group_assignments_sha256=parent.objhash(groups.tolist()),
                  features={a:proofs[k] for a,k in ids.items()},median_seconds={a:per_physical[k] for a,k in ids.items()},
                  latency_sha256=digest(clock / 'latency.json'),new_arms=new, additional_confirmation_images=len(new)*len(rows))
    record(OUT / 'confirmation.json',result,immutable=True)
    record(OUT / 'completion.json',dict(status='measured',n=len(rows),selection_sha256=binding['selection_sha256'],
           confirmation_sha256=digest(OUT / 'confirmation.json')),immutable=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','select','confirm'))
    stage = parser.parse_args().stage
    with (OUT / '.confirm.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        search, confirm, original, impl, local_point = prepare()
        if stage=='prepare':
            return
        if stage=='confirm' and (not (OUT / 'selection.json').exists() or not (PARENT / 'completion.json').exists()):
            raise ValueError('Freeze the selection and complete the parent FID400 first')
        frozen = freeze(search,impl,local_point)
        if stage=='confirm':
            confirm_fid(confirm,original,impl,frozen)


if __name__=='__main__':
    main()
