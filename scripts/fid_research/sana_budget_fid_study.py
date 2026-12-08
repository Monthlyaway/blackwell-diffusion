"""Evaluate prompt coverage versus repeating prompts at equal native image generation cost."""
import argparse
from collections import Counter
import fcntl
from hashlib import sha256
from pathlib import Path

import numpy as np

from atomic_metadata import atomic_write_text
from compare_flux_supervisors import read_feature
from pixart_poll_winner import store_result
import sana_budget_fid_math as metric
from sana_budget_fid_register import (
    DONOR, HEAD, HIST_ARMS, MID, MID_ARMS, OUT, PASSES, ROOT, SEARCH, TRAIN,
    historical_allocations, objhash, read, register, require, sha, write,
)
from sana_public_velocity_panels import identities, no_overlap
import second_order_transport_public as native
from verify_deployment_table import gaussian_fid

RULES = ('unique200', 'repeat100x2')


def bind():
    design = register()['design']
    paths = [Path(__file__), Path(metric.__file__), Path(native.__file__),
             Path(__file__).with_name('verify_deployment_table.py'), Path(__file__).with_name('compare_flux_supervisors.py')]
    value = dict(protocol_sha256=sha(OUT/'protocol.json'), source_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths})
    path = OUT/'implementation.json'
    if path.exists():
        require(read(path) == value, 'Changed scoring implementation')
    else:
        require(not any((MID/s).exists() for s in PASSES), 'Bind the scorer before midpoint image search')
        write(path, value)
    return design


def image_identity(rows):
    hashes = [sha(Path(r['reference_image'])) for r in rows]
    identity = identities(rows, hashes)
    require(all(len(v) == len(rows) for v in identity.values()), 'Image panel has duplicate identities')
    return hashes, identity


def training_reference(query, holdout=None):
    rows, plan, marker = (read(TRAIN/f) for f in ('manifest.json','protocol.json','real_fit2500.json'))
    require(len(rows) == marker['count'] == 2500 and Counter(r['category'] for r in rows) == plan['category_counts']
            and list(sorted(plan['category_counts'].values())) == [250]*10, 'Changed fitting reference population')
    bank, meta = read_feature(ROOT/marker['cache'], rows, marker['sha256'], {**marker['source'], **plan['scoring']})
    hashes, train_id = image_identity(rows)
    require(meta['image_hashes'] == hashes and bank.dtype == np.float32 and
            sha256('\n'.join(hashes).encode()).hexdigest() == marker['image_hashes_sha256'], 'Changed training images')
    _, query_id = image_identity(query)
    overlap = {'train_query':no_overlap(train_id, query_id, 'train-query')}
    if holdout is not None:
        _, held_id = image_identity(holdout)
        overlap.update(train_holdout=no_overlap(train_id, held_id, 'train-holdout'), query_holdout=no_overlap(query_id, held_id, 'query-holdout'))
    return bank, overlap


def selection_scores(bound, allocation, offset):
    nested = np.asarray(allocation['repeated'])
    rows = np.concatenate([allocation['unique_a'], np.asarray(allocation['unique_b']) + offset])
    repeat = {p:{a:bank.fid(nested+offset*i) for a,bank in bound.items()} for i,p in enumerate(PASSES)}
    unique = {a:bank.fid(rows) for a,bank in bound.items()}
    average = {a:float(np.mean([repeat[p][a] for p in PASSES])) for a in bound}
    return {RULES[0]:unique, RULES[1]:average}, repeat


def decisions(arms, scores, evaluation):
    require(set(scores) == set(RULES) and all(set(values) == set(arms) for values in [*scores.values(), evaluation])
            and all(np.isfinite(v) for d in [*scores.values(),evaluation] for v in d.values()), 'Missing candidate score')
    picks = {rule:min(arms,key=scores[rule].__getitem__) for rule in RULES}
    best = min(arms,key=evaluation.__getitem__)
    held = {rule:evaluation[pick] for rule,pick in picks.items()}
    return dict(choices=picks, chosen_holdout_fid=held, regret={k:v-evaluation[best] for k,v in held.items()},
                best=best, unique_minus_repeat=held[RULES[0]]-held[RULES[1]])


def bound_scorers(banks, arms, train):
    reference = metric.FixedReference(train)
    return {a:reference.bind(np.concatenate([banks[p][a] for p in PASSES])) for a in arms}


def check_fast_scores(banks, train, plan, scores, per_pass):
    """Run an independent direct SVD on one real deployment arm for both rules."""
    arm = 'stock'
    nested = plan['repeated']
    unique = np.concatenate([banks[p][arm][plan['unique_'+k]] for p,k in zip(PASSES,'ab',strict=True)])
    direct = [gaussian_fid(unique,train)] + [gaussian_fid(banks[p][arm][nested],train) for p in PASSES]
    fast = [scores[RULES[0]][arm]] + [per_pass[p][arm] for p in PASSES]
    error = float(np.max(np.abs(np.asarray(direct)-fast)))
    require(error < 1e-7, 'Cached Gram and direct centered-factor FID disagree')
    return error


def historical_holdout(spec):
    marker, report = HEAD/'completion.json', read(HEAD/'confirmation.json')
    rec, prot = read(HEAD/'confirm/completion.json'), read(HEAD/'protocol.json')
    folder = native.moment_folder('confirm',rec)
    run = read(folder/'execution.json')
    panel = prot['panels']['confirm']
    rows = read(ROOT/panel['manifest'])
    require(sha(marker) == spec['holdout_completion_sha256'] and (HEAD/'verified.sha256').read_text().strip() ==
            sha(marker)+'  '+str(marker.relative_to(ROOT)) and read(marker)['confirmation_sha256'] == sha(HEAD/'confirmation.json')
            and report['holdout_completion_sha256'] == sha(HEAD/'confirm/completion.json')
            and sha(ROOT/panel['manifest']) == panel['manifest_sha256'] and objhash(rows) == panel['ordered_rows_sha256']
            and report['physical'] == prot['physical'] == run['physical'] and run['stage'] == 'confirm'
            and tuple(run['arms']) == HIST_ARMS and run['cohort'] == panel and run['gate'] == report['both_selections_sha256']
            == sha(HEAD/'both_selections.json') and run['protocol'] == report['protocol'] == spec['protocol_sha256']
            and rec['ordinary']['run'] == rec['run'] == sha(folder/'execution.json') and report['features'] == rec['ordinary']['feature_sha256']
            and report['process'] == run['process'] == rec['process'], 'Changed historical independent confirmation')
    ix = np.arange(len(rows))
    data = {a:native.checked_bank(folder,rows,a,rec['ordinary'],prot['scorer'],ix) for a in ('reference',*HIST_ARMS)}
    measured = {a:gaussian_fid(data[a],data['reference']) for a in HIST_ARMS}
    require(len(rows) == report['n'] == 400 and all(abs(v-report['fids'][a]) < 1e-7 for a,v in measured.items()),
            'Failed to reproduce historical held-out FID400')
    return rows, measured, report


def historical(design, rows):
    hold, evaluation, report = historical_holdout(design['historical'])
    train, overlap = training_reference(rows,hold)
    choice, gate = read(HEAD/'selection.json'), read(HEAD/'both_selections.json')
    require(gate['static_study'] == sha(HEAD/'selection.json'), 'Changed authenticated search')
    banks, processes, refs = {}, {}, []
    for p in PASSES:
        banks[p], matched = native.search_data(p,rows,np.arange(len(rows)),gate,choice)
        refs.append(matched)
        donor_proc = read(DONOR/p/'completion.json')['calls']['processes']
        extra = read(HEAD/p/'completion.json')
        moment_proc = [read(native.moment_folder(p,extra)/'execution.json')['process']]
        require(donor_proc == choice['processes'][p+'/donor'] and moment_proc == [extra['process']] == choice['processes'][p+'/moment']
                and len(donor_proc) == len(moment_proc) == 1, 'Ambiguous historical process assignment')
        processes[p] = dict(stock=donor_proc[0],static=donor_proc[0],moment=moment_proc[0])
    used = {tuple(v) for group in processes.values() for v in group.values()}
    require(np.array_equal(*refs) and len(used) == 4 and tuple(report['process']) not in used, 'Changed historical pass identities')
    bound = bound_scorers(banks,HIST_ARMS,train)
    outputs, error = [], None
    for j,plan in enumerate(historical_allocations(rows)):
        h = objhash(plan)
        require(h == design['historical']['allocations_sha256'][j], 'Changed historical budget assignment')
        scores, repeat = selection_scores(bound,plan,len(rows))
        if j == 0:
            error = check_fast_scores(banks,train,plan,scores,repeat)
        outputs.append(dict(draw=j,allocation_sha256=h,scores=scores,repeat_pass_fids=repeat,
                            **decisions(HIST_ARMS,scores,evaluation)))
    summary = {}
    for rule in RULES:
        counts = Counter(v['choices'][rule] for v in outputs)
        summary[rule] = dict(choice_counts={a:counts[a] for a in HIST_ARMS}, observed_best_count=counts[outputs[0]['best']],
                             mean_regret=float(np.mean([q['regret'][rule] for q in outputs])),
                             mean_selected_holdout_fid=float(np.mean([q['chosen_holdout_fid'][rule] for q in outputs])))
    diff = [q['unique_minus_repeat'] for q in outputs]
    return dict(assessment='retrospective', fids400=evaluation, overlap=overlap, source_search=choice['sessions'],
                generation_processes=processes, confirmation_process=report['process'], confirmation_sha256=sha(HEAD/'confirmation.json'),
                confirm_manifest_sha256=sha(ROOT/read(HEAD/'protocol.json')['panels']['confirm']['manifest']),
                summary=summary, mean_unique_minus_repeat=float(np.mean(diff)), unique_better_tie_worse=[sum(v<0 for v in diff),
                sum(v==0 for v in diff),sum(v>0 for v in diff)], draws=outputs, independent_max_abs_fid_error=error)


def midpoint_inputs(rows, spec):
    marker = MID/'selection.json'
    selected = read(marker)
    panel = read(MID/'protocol.json')
    require(selected['protocol'] == spec['protocol_sha256'] and selected['prompts'] == len(rows) == 400
            and selected['fresh_images'] == 2400, 'Different midpoint selection source')
    banks, proofs, refs = {}, {}, []
    for p in PASSES:
        folder = MID/p
        rec, run = read(folder/'completion.json'), read(folder/'execution.json')
        source, trace = rec['ordinary'], rec['calls']
        require(run['stage'] == p and run['roles'] == {a:['native',a] for a in MID_ARMS} and run['protocol'] == spec['protocol_sha256']
                and selected['sessions'][p] == sha(folder/'completion.json') and sha(folder/'execution.json') == source['run'] == rec['run']
                and run['ordered_rows_sha256'] == objhash(rows) and run['references'] == panel['search']['references_sha256']
                and run['order_sha256'] == panel['order_hashes'][p] == source['order_sha256'] and run['scorer'] == panel['scorer']
                and run['embeddings'] == read(MID/'search_embeddings.json')['ordered_embeddings_sha256']
                and trace['n'] == len(rows)*len(MID_ARMS) and len(trace['processes']) == 1, 'Different or mixed midpoint process')
        # The upstream selection independently replays and authenticates per-row solver traces and PNGs in these sealed runs.
        data = {a:native.checked_bank(folder,rows,a,source,panel['scorer'],np.arange(len(rows))) for a in (*MID_ARMS,'reference')}
        refs.append(data.pop('reference'))
        banks[p] = data
        for arm in MID_ARMS:
            require(abs(gaussian_fid(data[arm],refs[-1])-selected['fids'][p][arm]) < 1e-7, 'Changed midpoint measured image FID')
        proofs[p] = dict(completion_sha256=selected['sessions'][p], features=source['feature_sha256'],
                         process=trace['processes'][0], trace_sha256=trace['observations_sha256'])
    require(np.array_equal(*refs) and proofs[PASSES[0]]['process'] != proofs[PASSES[1]]['process'], 'Shared midpoint pass process or unpaired real images')
    return banks, refs[0], proofs


def midpoint(design, rows):
    spec = design['prospective']
    train, overlap = training_reference(rows)
    banks, reference, proofs = midpoint_inputs(rows,spec)
    bound = bound_scorers(banks,MID_ARMS,train)
    results = []
    for i,plan in enumerate(spec['panels']):
        held = spec['panels'][1-i]['fold']
        require(set(plan['fold']).isdisjoint(held) and len(held) == len(plan['fold']) == 200, 'Midpoint test-fold leakage')
        scores, repeat = selection_scores(bound, plan, len(rows))
        by_pass = {p:{a:gaussian_fid(banks[p][a][held],reference[held]) for a in MID_ARMS} for p in PASSES}
        average = {a:float(np.mean([d[a] for d in by_pass.values()])) for a in MID_ARMS}
        results.append(dict(search_fold=i, holdout_fold=1-i, scores=scores, repeat_pass_fids=repeat,
                            eval_pass_fids=by_pass, eval_mean_fid200=average, **decisions(MID_ARMS,scores,average),
                            independent_max_abs_fid_error=check_fast_scores(banks,train,plan,scores,repeat)))
    return dict(assessment='prospective cross-fold', source_selection_sha256=sha(MID/'selection.json'),
                passes=proofs, overlap=overlap, directions=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('bind','historical','midpoint'))
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.analysis.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        design = bind()
        if stage == 'bind':
            return
        result = (historical if stage == 'historical' else midpoint)(design,read(SEARCH))
        result.update(protocol_sha256=sha(OUT/'protocol.json'), implementation_sha256=sha(OUT/'implementation.json'),
                      extra_generated_images=0, real_fit_manifest_sha256=design['real_train']['manifest.json'])
        path = OUT/(stage+'.json')
        store_result(path,result)
        print(path)


if __name__ == '__main__':
    main()
