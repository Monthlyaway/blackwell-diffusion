"""Select a paired smooth/weight-scale exponent for two native dev FF2 blocks by image FID."""
import argparse
import fcntl
from functools import lru_cache
import os
from pathlib import Path
import time

import numpy as np
import torch

import flux_dev_dyadic_states as states
import flux_dev_floor_fid as floor
import flux_dev_v_row_fid as common
from compare_flux_supervisors import label, read, row_hash
from flux_terminal_panel import disjoint
from search_fid_features import ROOT, digest, fid_terms

OUT = ROOT / 'results/flux_dev/text_ff_dyadic_fid_v1'
LOCAL = OUT.parent / 'text_ff_dyadic_range_v1'
FINAL_MANIFEST = ROOT / 'results/fid_protocol/final5000.json'
LAYERS = [f'transformer_blocks.{i}.ff_context.net.2' for i in (0, 1)]
require, immutable = common.require, common.immutable


def register(physical, verify):
    base, cohorts = common.register(verify=True)
    local = read(LOCAL / 'result.json')
    plan = read(LOCAL / 'protocol.json')
    impl = read(LOCAL / 'implementation.json')
    require(local['winner'] == {name: -3 for name in LAYERS} and
            set(local['sources']) == {'protocol.json','implementation.json','train.json','selection.json','heldout.json'} and
            all(digest(LOCAL / file) == h for file, h in local['sources'].items()) and
            impl['dispatch']['checkpoint_sha256'] == base['checkpoint_sha256'] and
            all(digest(ROOT / file) == h for file, h in impl['dispatch']['upstream_source_sha256'].items()),
            'Different two-block physical intervention or diagnostic evidence')
    terminal = read(FINAL_MANIFEST)
    for rows in cohorts.values():
        disjoint(rows, terminal)
        require(set(r['seed'] for r in rows).isdisjoint(r['seed'] for r in terminal), 'Overlapping final seeds')
    diagnostic = plan['prompts']
    overlap = {split: [r['id'] for r in rows if r['id'] in diagnostic] for split, rows in cohorts.items()}
    require(len(diagnostic) == 4 and overlap['search'] == diagnostic and not overlap['confirm'],
            'Different overlap with the four development trajectories')
    historical = {}
    for split in cohorts:
        parent = common.SOURCE / 'official' / split / label((1., 1.))
        files = [parent / f for f in ('config.json','manifest.json','fid.json','features.npz','samples.jsonl')]
        files.append(common.SOURCE / split / 'real.npz')
        historical[split] = {str(p.relative_to(ROOT)): digest(p) for p in files}
    spec = {k: base[k] for k in ('model','steps','guidance','text_length','batch_size','resolution','precision','rank',
                                  'fused_groups','cohorts','reference_archive_sha256','encoder_sha256','source_design_sha256',
                                  'checkpoint_sha256','group_map_sha256','generation_tf32','scorer','timing','quality_order')}
    require(tuple(states.ARMS) == ('unit','m1','m3') and states.POWERS == dict(unit=0,m1=-1,m3=-3) and
            set(physical) == set(states.ARMS) and len(set(physical.values())) == 3, 'Invalid candidate grid')
    spec.update(layers=LAYERS, arm_order=list(states.ARMS), powers=states.POWERS, physical=physical,
        intervention='Scale both packed active BF16 smooth_factor and native BF16 wtscale by the same power of two in both blocks. Original release FP4 kernels and fixed weights throughout all 50 steps.',
        local_evidence_sha256=digest(LOCAL/'result.json'), local_dispatch_sha256=digest(LOCAL/'implementation.json'),
        diagnostic_overlap=overlap, historical=historical, final_manifest_sha256=digest(FINAL_MANIFEST),
        reference_policy='Matched clean Inception image FID to MJHQ-30K Midjourney reference JPEGs; ordinary 1024px batch-one images.',
        search='Lowest exact FID128 on three arms. Tie order unit, m1, m3. Authenticate all original official unit images, ordered features, settings, and scores. The two new arms share one generation campaign (separate from unit).',
        confirm='If unit wins, close without duplicate generation. Otherwise generate a fresh official unit and the frozen winner on all 256 separate prompts with the common category-interleaved order. The original unit has known historical FID on these prompts. Compare the new unit with that historical realization.',
        advance='Promote a nonunit winner only if its FID256 is strictly lower and median time <=1.05 times fresh unit. Export exact four-field checkpoint overlay on promotion.',
        uncertainty=dict(indices=floor.stratify(cohorts['confirm']).tolist(),groups=8,size=32,
                         method='Stratified paired delete-group sensitivities on both generated banks and real features, t(7), fixed seeds.'),
        exposure='All four prompts used to discover and diagnose the local effect are among the 128 fitting rows. Both new candidates were unseen on generated-image FID at registration. The 256 confirmation prompts are disjoint from these 128, including the four diagnostics. Final5000 IDs are used only for the split audit.',
        cost=dict(fit_reused=128,fit_new=256,conditional_confirm_new=512,conditional_clock_calls=26))
    file = OUT / 'protocol.json'
    require(file.exists() or not any((OUT/k).exists() for k in ('fit128','confirm256','selection.json','completion.json')),
            'Register before ordinary candidate generation')
    immutable(file, spec, verify)
    return spec, cohorts


def bind(spec, verify):
    package = Path(__file__).resolve().parent
    files = [package/(stem + '.py') for stem in
             ('flux_dev_dyadic_fid','flux_dev_dyadic_states','flux_dev_dyadic_path','flux_dev_floor_fid','flux_dev_v_row_fid',
              'direct_fid_query_cost','flux_direction_stability','flux_terminal_panel','search_flux_gains','compare_flux_supervisors',
              'pixart_scope_baselines400','pixart_fid_kid_panel400','pixart_last_step_paired2000','pixart_reround_fid','promote_pixart')]
    files.extend(ROOT / p for p in ('src/blackwell_quant/research/flux_dev.py','scripts/search_fid_features.py',
                                    'scripts/paired_fid_sensitivity.py','scripts/benchmark_frozen_runs.py','scripts/single_image_io.py',
                                    'scripts/atomic_metadata.py','src/blackwell_quant/evaluation.py'))
    file = OUT / 'implementation.json'
    require(file.exists() or not any((OUT/k).exists() for k in ('fit128','confirm256','selection.json')), 'Bind before fitting')
    immutable(file, dict(protocol_sha256=digest(OUT/'protocol.json'), physical=spec['physical'],
                         sources={str(p.relative_to(ROOT)):digest(p) for p in files}), verify)


def choose(scores):
    require(set(scores) == set(states.ARMS) and all(np.isfinite(v['fid']) for v in scores.values()),
            'Expected three finite FID128 measurements')
    return min(states.ARMS, key=lambda a: scores[a]['fid'])


def promote(winner, scores, seconds):
    require(winner in states.ARMS[1:] and set(scores) == set(seconds) == {'unit',winner} and
            all(np.isfinite(v['fid']) for v in scores.values()) and
            all(np.isfinite(v) and v > 0 for v in seconds.values()), 'Incomplete matched FID256 or timing')
    return bool(scores[winner]['fid'] < scores['unit']['fid'] and seconds[winner] <= 1.05 * seconds['unit'])


def phase(split, spec, cohorts, deployment, verify, winner=None):
    search = split == 'search'
    arms = list(states.ARMS[1:]) if search else ['unit',winner]
    rows = cohorts[split]
    timed = cohorts['search'][:13]
    folder = OUT / ('fit128' if search else 'confirm256')
    file = folder / 'execution.json'
    old, real, donor = floor.historical(split, rows, spec)
    live = None if verify else deployment()
    context = read(file) if verify else dict(gpu=torch.cuda.get_device_name(),fixed=live.fixed)
    fixed = context['fixed']
    require('5090' in context['gpu'] and len(fixed) == 64 and all(c in '0123456789abcdef' for c in fixed),
            'Invalid native execution identity')
    if not search:
        require(fixed == read(OUT/'fit128/execution.json')['fixed'], 'Fixed weights changed between fit and confirmation')
    selection = None if search else digest(OUT/'selection.json')
    immutable(file, dict(stage=split, arms=arms, physical={a:spec['physical'][a] for a in arms}, gpu=context['gpu'],
        fixed=fixed, generation_cpu_threads=4, checkpoint_sha256=spec['checkpoint_sha256'], scope=spec['layers'],
        protocol_sha256=digest(OUT/'protocol.json'), implementation_sha256=digest(OUT/'implementation.json'),
        cohort=spec['cohorts'][split], selection_sha256=selection, original_unit=donor), verify)
    run = digest(file)
    def stamp(name):
        path = folder / (name + '.json')
        if not path.exists():
            immutable(path, dict(run=run,unix_seconds=time.time()), verify)
        require(read(path)['run'] == run, 'Wall time belongs to another execution')
    stamp('wall_start')
    try:
        banks, proof = common.features(folder, rows, arms, run, spec['scorer'], live)
        require(np.array_equal(banks['reference'],real), 'Original and current MJHQ feature matrices disagree')
        scores = proof['scores'].copy()
        result = dict(run=run, n=len(rows), **{k:v for k,v in proof.items() if k != 'scores'},
                      physical=spec['physical'], historical_unit=donor, fresh_roles=arms, selection_sha256=selection)
        if search:
            scores['unit'] = fid_terms(old, real)
            require(abs(scores['unit']['fid'] - donor['fid']) < 1e-7, 'Historical FID128 failed recomputation')
            result['feature_sha256']['unit'] = donor['feature_sha256']
            result.update(winner=choose(scores), inherited_roles=['unit'], same_generation_session_as_unit=False)
        else:
            clock = common.clock_session(folder, timed, arms, run, live)
            seconds = clock['median_seconds']
            labels = np.array(spec['uncertainty']['indices'])
            contrast = floor.contrast(banks[winner], banks['unit'], real, labels)
            require(abs(contrast['full']['difference'] - (scores[winner]['fid']-scores['unit']['fid'])) < 1e-7,
                    'Paired difference does not match point FIDs')
            result.update(selected=winner, selected_minus_unit=contrast, median_seconds=seconds,
                          latency_ratio=seconds[winner]/seconds['unit'], latency_sha256=digest(folder/'latency.json'),
                          repeat_fresh_minus_historical=floor.contrast(banks['unit'],old,real,labels),
                          same_generation_session_as_unit=True, advance=promote(winner,scores,seconds))
    finally:
        if live is not None:
            live.restore_and_check()
    stamp('wall_end')
    result.update(scores=scores, cost=common.cost(folder,run,len(rows),arms,not search))
    target = OUT / ('selection.json' if search else 'confirmation.json')
    immutable(target,result,verify,numeric=True)
    return read(target)


def execute(stage):
    strict = stage == 'verify'
    banks, physical = states.packed_states()
    spec, cohorts = register(physical, strict)
    bind(spec, strict)
    require(all(os.environ.get(k) == value for k,value in spec['scorer']['blas_thread_environment'].items()),
            'Use the registered CleanFID thread settings')
    if stage == 'prepare':
        for split,rows in cohorts.items():
            floor.historical(split,rows,spec)
        return
    @lru_cache(maxsize=1)
    def deployment():
        return states.Deployment(spec, banks)
    selected = OUT/'selection.json'
    complete = OUT/'completion.json'
    require(stage not in ('confirm','verify') or selected.is_file(), 'Finish FID128 before validating')
    require(not strict or complete.is_file(), 'Missing completed study')
    fit = phase('search',spec,cohorts,deployment,strict or selected.is_file())
    winner = fit['winner']
    require(winner == choose(fit['scores']), 'Winner differs from the minimum FID128')
    done = dict(winner=winner, physical_sha256=physical[winner], selection_sha256=digest(selected),
                protocol_sha256=digest(OUT/'protocol.json'), implementation_sha256=digest(OUT/'implementation.json'),
                fit_new_images=fit['cost']['committed_quality_images'], fit_reused_images=len(cohorts['search']))
    if winner == 'unit':
        require(not any((OUT/k).exists() for k in ('confirm256','confirmation.json','adapter')), 'Unexpected conditional evaluation')
        done.update(status='closed_unit', n=0, advance=False, new_quality_images=0, new_timing_calls=0)
    elif stage == 'fit':
        return
    else:
        confirm = OUT/'confirmation.json'
        result = phase('confirm',spec,cohorts,deployment,strict or confirm.is_file(),winner)
        done.update(status='measured', n=result['n'], advance=result['advance'], confirmation_sha256=digest(confirm),
                    latency_sha256=result['latency_sha256'], new_quality_images=result['cost']['committed_quality_images'],
                    new_timing_calls=result['cost']['committed_timing_calls'])
        if done['advance']:
            if strict:
                require((OUT/'adapter'/('dyadic_' + winner + '.safetensors')).is_file(), 'Missing released FID-selected overlay')
            done['adapter'] = states.export_adapter(OUT/'adapter',winner,banks)
            require(done['adapter']['physical'] == physical[winner], 'Selected overlay differs from the measured arm')
        else:
            require(not (OUT/'adapter').exists(), 'Unexpected export for nonpromoted weights')
    immutable(complete,done,strict)
    print(done['status'], winner, done['n'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','fit','confirm','verify'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args.stage)
