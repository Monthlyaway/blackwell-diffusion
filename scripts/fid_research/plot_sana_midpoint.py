"""Read independent SANA image-FID and latency for frozen midpoint-history corrections."""
import sana_midpoint_image_fid as study
from plot_sana_cfg_image import INTERACTION, PAIRS, scored_table
from plot_sana_public import verified
from plot_sana_public_heads import chart_session, schedule_choice

PANEL = 'sana_midpoint_history400'
TITLE = 'SANA · midpoint history and precision'
SPEC_SHA = '2ccbdfe6bd5733d153439ad0d89d9edb6c838f43ca7610abfb80b4453ac58980'
STUDY = 'midpoint_history_image_fid_v1'
NAMES = {'stock': 'stock midpoint', 'fd': 'FD-fitted history', 'mse': 'MSE-fitted history'}
ARMS = study.cfg.CONFIRM
require = study.require
verify = study.head.verify_numbers


def phase(plot, root, stage, spec, manifest, roles, selection_hash, processes):
    folder = root/stage
    cohort = 'confirm' if stage == 'confirm' else 'search'
    info = spec[cohort]
    binding = plot.read(root/(cohort+'_embeddings.json'))
    ex = plot.read(folder/'execution.json')
    result = plot.read(folder/'completion.json')
    roles = {a: list(r) for a,r in roles.items()}
    order = study.objhash(study.head.orders(manifest, list(roles), 'masked-kv/'+stage))
    require(binding['cohort'] == cohort and binding['rows'] == info['ordered_rows_sha256']
            and ex == dict(stage=stage, protocol=SPEC_SHA, roles=roles, selection=selection_hash,
                           ordered_rows_sha256=info['ordered_rows_sha256'], references=info['references_sha256'],
                           embeddings=binding['ordered_embeddings_sha256'], scorer=spec['scorer'], order_sha256=order)
            and (cohort == 'confirm' or order == spec['order_hashes'][stage]), 'Changed midpoint execution or deployment')
    ordinary, calls = result['ordinary'], result['calls']
    require(result['run'] == ordinary['run'] == plot.digest(folder/'execution.json')
            and ordinary['order_sha256'] == order and ordinary['n'] == len(manifest)
            and set(ordinary['scores']) == set(roles) and set(ordinary['feature_sha256']) == {'reference', *roles}
            and calls['n'] == len(manifest)*len(roles)
            and calls['trace'] == {a:study.solver.expected_trace(spec, r) for a,r in roles.items()},
            'Unmatched ordinary images or midpoint trajectories')
    observed = {tuple(v) for v in calls['processes']}
    require(observed and processes.isdisjoint(observed), 'Midpoint search and confirmation share a generation process')
    processes.update(observed)
    verify(result['independent_fid'], {a:x['fid'] for a,x in ordinary['scores'].items()})
    return result


def collect(plot, metrics, rows, paired, pending):
    root = plot.RESULTS/'sana'/STUDY
    plan = root/'protocol.json'
    if not plan.is_file():
        return None
    if not verified(plot, root):
        pending.append(dict(model='sana', study=STUDY, missing=[plot.rel(root/'verified.sha256')]))
        return None

    spec = plot.read(plan)
    require(plot.digest(plan) == SPEC_SHA and spec['arms'] == list(study.ARMS)
            and spec['settings'] == dict(steps=20, resolution=1024, guidance=4.5, batch_size=1)
            and (spec['native_projections'], spec['total_projections']) == (160, 200), 'Changed frozen midpoint protocol')
    paths = {'search':plot.ROOT/spec['search']['manifest'], 'confirm':root.parent/'public_cfg_image_fid_v1/confirm400.json'}
    panels = {}
    for key, path in paths.items():
        panel, info = plot.read(path), spec[key]
        require(len(panel) == len({r['id'] for r in panel}) == 400 and info['manifest_sha256'] == plot.digest(path)
                and info['ordered_rows_sha256'] == study.objhash(panel)
                and info['groups_sha256'] == study.objhash(study.study.groups(panel).tolist()), 'Changed midpoint image-FID cohort')
        panels[key] = panel
    manifest = panels['confirm']
    ids = [r['id'] for r in manifest]
    require(set(ids).isdisjoint(r['id'] for r in panels['search']), 'Midpoint confirmation overlaps search')

    choice_path = root/'selection.json'
    choice = plot.read(choice_path)
    rank = schedule_choice(study.ARMS, choice['fids'], choice['winner'])
    focus = next(a for a in rank if a != 'stock')
    require(choice['nonstock'] == focus and choice['protocol'] == SPEC_SHA
            and choice['winner_schedule'] == spec['schedules'][rank[0]]
            and choice['nonstock_schedule'] == spec['schedules'][focus]
            and (choice['prompts'], choice['fresh_images']) == (400, 2400)
            and choice['sessions'] == {p:plot.digest(root/p/'completion.json') for p in study.PASSES},
            'Midpoint search changed its frozen FID choice or sessions')
    processes = set()
    for p in study.PASSES:
        rec = phase(plot, root, p, spec, panels['search'], study.roles_for(p), None, processes)
        verify(rec['independent_fid'], choice['fids'][p])

    score, folder = root/'confirmation.json', root/'confirm'
    report, end = plot.read(score), plot.read(root/'completion.json')
    roles = study.roles_for('confirm', focus)
    stage = phase(plot, root, 'confirm', spec, manifest, roles, plot.digest(choice_path), processes)
    ordinary = stage['ordinary']
    require(end['status'] == 'measured' and end['n'] == report['n'] == 400
            and (end['new_search_images'], end['new_confirmation_images']) == (2400, 1600)
            and report['protocol'] == SPEC_SHA and report['primary'] == INTERACTION
            and end['confirmation'] == plot.digest(score) and end['holdout'] == report['holdout'] == plot.digest(folder/'completion.json')
            and end['selection'] == report['selection'] == plot.digest(choice_path)
            and report['features'] == ordinary['feature_sha256'] and report['roles'] == {a:list(r) for a,r in roles.items()}
            and (report['winner'],report['nonstock']) == (rank[0], focus), 'Changed measured midpoint confirmation')
    clock, times = chart_session(plot, folder, manifest, list(ARMS), stage['run'], stage['timing'])
    require(report['timing'] == stage['timing'] and end['latency'] == plot.digest(clock), 'Changed midpoint four-arm timing')
    seconds = times['median_seconds']
    verify(report['timing_ratio'], {b:seconds[b+'_selected']/seconds[b+'_stock'] for b in ('native','bf16')})
    verify(report['native_speedup'], {s:seconds['bf16_'+s]/seconds['native_'+s] for s in ('stock','selected')})

    table = scored_table(plot, metrics, folder, manifest, spec, ordinary)
    verify(table[0], stage['independent_fid'])
    verify(table[0], report['fids'])
    verify(table[1:], report['deleted_scores'])
    sensitivity = {a:study.cfg.contrast(table, {a:1}) for a in ARMS}
    verify(sensitivity, report['fid_sensitivity'])
    weights = {k:{a:1,b:-1} for k,(a,b) in PAIRS.items()}
    weights[INTERACTION] = dict(native_selected=1, native_stock=-1, bf16_selected=-1, bf16_stock=1)
    contrasts = {k:study.cfg.contrast(table,w) for k,w in weights.items()}
    verify(contrasts, report['contrasts'])
    winner_delta = contrasts['native_selected_minus_stock'] if rank[0] != 'stock' else study.head.confidence(0., [0.]*10)
    verify(winner_delta, report['native_winner_minus_stock'])

    points = []
    for arm_name, (backend, schedule) in roles.items():
        path = folder/'features'/(arm_name+'.npz')
        native = spec['native_projections'] if backend == 'native' else 0
        label = ('NVFP4' if native else 'BF16') + ' · ' + ('stock midpoint' if schedule == 'stock' else schedule.upper()+' history')
        style = dict(native_stock='official', native_selected='gain', bf16_stock='bf16', bf16_selected='other')[arm_name]
        params = dict(backend=backend, schedule=schedule, history_coefficients=spec['schedules'][schedule],
                      physical=stage['calls']['trace'][arm_name]['transformer_sha256'], guidance_scale=spec['settings']['guidance'],
                      reference_sha256=ordinary['feature_sha256']['reference'],
                      native_projections=native, total_projections=spec['total_projections'])
        timing = dict(samples=times['samples'][arm_name], median_seconds=seconds[arm_name])
        arm = plot.Arm(path, ordinary['feature_sha256'][arm_name], table[0][arm_name], timing, params, [arm_name], arm_name, label, style)
        row = plot.development_row('sana', PANEL, arm, len(ids), ids, spec['confirm']['manifest_sha256'],
                                   spec['settings']['steps'], score, clock, choice_path)
        lo, hi = sensitivity[arm_name]['t95']
        points.append(dict(row, feature_path=plot.rel(path), feature_sha256=arm.feature_hash, fid_t95_lo=lo, fid_t95_hi=hi,
                           speedup_vs_bf16=seconds['bf16_'+arm_name.split('_')[1]]/seconds[arm_name],
                           native_projection_count=native, total_projection_count=spec['total_projections']))
    intervals = []
    roles_by_contrast = {**PAIRS, INTERACTION:('NVFP4 history effect', 'BF16 history effect'),
                         'native_winner_minus_stock':('native_stock' if rank[0] == 'stock' else 'native_selected', 'native_stock')}
    for key, stat in {**contrasts, 'native_winner_minus_stock':winner_delta}.items():
        a, b = roles_by_contrast[key]
        intervals.append(dict(protocol=PANEL, model='sana', candidate=a, baseline=b, contrast=key, primary=key==INTERACTION,
                              difference=stat['value'], approximate_t95=stat['t95'], groups=10,
                              source=plot.rel(score), source_sha256=plot.digest(score)))
    rows.extend(points)
    paired.extend(intervals)
    return dict(global_winner=rank[0], confirmed_nonstock=focus, search_rank=rank, search_fids=choice['fids'],
                native_winner_minus_stock=winner_delta, fids=table[0], fid_sensitivity=sensitivity, contrasts=contrasts,
                median_seconds=seconds, timing_ratio=report['timing_ratio'], speedup=report['native_speedup'],
                source=plot.rel(score), timing_source=plot.rel(clock), selection_source=plot.rel(choice_path))


def markdown(evidence):
    if not evidence:
        return []
    e = evidence
    focus, winner = NAMES[e['confirmed_nonstock']], NAMES[e['global_winner']]
    lines = ['### SANA midpoint history and quantization', '',
             'The three native deployments each generated 400 images twice with matching MJHQ prompts, seeds and references. '
             f'Mean search FID selected {winner} overall and {focus} among the two fitted schedules.', '',
             '| Midpoint schedule | Search FID400 A | Search FID400 B | Mean FID400 |', '|---|---:|---:|---:|']
    for a in e['search_rank']:
        scores = e['search_fids']
        lines.append(f"| {NAMES[a]} | {scores['search-a'][a]:.4f} | {scores['search-b'][a]:.4f} | {scores['mean'][a]:.4f} |")
    lines += ['', 'On 400 disjoint prompts, all four deployments generated fresh 1024-pixel images with the same 20 solver steps '
              'and CFG 4.5. NVFP4 used 160 of 200 logical projections. Each arm ran three warmups and ten interleaved, '
              'synchronized batch-one calls in one timing session.', '',
              '| Held-out precision and schedule | MJHQ FID400 | 95% prompt-deletion interval | Median s/image |',
              '|---|---:|---:|---:|']
    for a in ARMS:
        precision, condition = a.split('_')
        backend = 'Released NVFP4' if precision == 'native' else 'Full BF16'
        lo, hi = e['fid_sensitivity'][a]['t95']
        lines.append(f"| {backend}, {NAMES['stock'] if condition=='stock' else focus} | {e['fids'][a]:.4f} | "
                     f"[{lo:.4f}, {hi:.4f}] | {e['median_seconds'][a]:.4f} |")
    lines += ['', f"Fitted/stock median latency was {e['timing_ratio']['native']:.3f}× on NVFP4 and "
              f"{e['timing_ratio']['bf16']:.3f}× on BF16. The BF16/NVFP4 median latency ratio was {e['speedup']['stock']:.3f}× "
              f"with stock midpoint and {e['speedup']['selected']:.3f}× with {focus}."]
    titles = {INTERACTION:'NVFP4 schedule change minus BF16 schedule change (primary)',
              'native_selected_minus_stock':'Frozen minus stock on NVFP4', 'bf16_selected_minus_stock':'Frozen minus stock on BF16',
              'native_minus_bf16_stock':'NVFP4 minus BF16 with stock midpoint', 'native_minus_bf16_selected':'NVFP4 minus BF16 with frozen history'}
    lines += ['', '| Paired contrast | ΔFID400 | 95% prompt-deletion interval |', '|---|---:|---:|']
    for key, name in titles.items():
        v = e['contrasts'][key]
        lo, hi = v['t95']
        lines.append(f"| {name} | {v['value']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    v = e['native_winner_minus_stock']
    meaning = 'The two roles refer to the same physical stock deployment.' if e['global_winner'] == 'stock' else (
        'The overall winner was the fitted schedule measured in the four-arm comparison.')
    lines += ['', f"The global search winner minus stock on NVFP4 was {v['value']:+.4f} "
              f"[{v['t95'][0]:+.4f}, {v['t95'][1]:+.4f}]. {meaning} A negative primary interaction means the fitted "
              'schedule reduced FID more, or increased it less, on NVFP4 than on BF16. Each deletion omitted the same '
              'category-balanced group from all four generated feature banks and the reference bank. '
              f"[Search](../../{e['selection_source'].removeprefix('results/')}) · "
              f"[Holdout](../../{e['source'].removeprefix('results/')}) · "
              f"[Timing](../../{e['timing_source'].removeprefix('results/')})", '']
    return lines
