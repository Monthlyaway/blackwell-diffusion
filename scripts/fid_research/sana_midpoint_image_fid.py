"""Choose a SANA midpoint history schedule with replicated image FID and confirm its precision interaction."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import fcntl
from hashlib import sha256
import inspect
from itertools import combinations
from pathlib import Path
from uuid import uuid4

from diffusers import DPMSolverMultistepScheduler
import numpy as np
from PIL import Image
import torch

from blackwell_quant.research.sana_midpoint import SanaDampedMidpointScheduler
from blackwell_quant.runtime import pipeline_class
import sana_cfg_image_fid as cfg
import sana_midpoint_image_deploy as solver
import sana_public_velocity_fid as head
from verify_deployment_table import gaussian_fid

ROOT = head.ROOT
OUT = ROOT/'results/sana/midpoint_history_image_fid_v1'
FIT = OUT.parent/'midpoint_history_fd_v1'
SEARCH = ROOT/'results/fid_protocol/search400.json'
CONFIRM = cfg.OUT/'confirm400.json'
ARMS = ('stock', 'fd', 'mse')
PASSES = head.PASSES
read, digest, freeze, require, objhash = head.read, head.digest, head.freeze, head.require, head.objhash
study = head.study


def panels(spec, mechanism):
    identities, rows = {}, {}
    for key, path in [('search', SEARCH), ('confirm', CONFIRM)]:
        cohort = read(path)
        hashes = [digest(Path(r['reference_image'])) for r in cohort]
        pinned = spec[key]
        require(pinned['manifest_sha256'] == digest(path) and pinned['ordered_rows_sha256'] == objhash(cohort)
                and pinned['references_sha256'] == objhash(hashes)
                and head.panels.group_receipt(cohort)['groups_sha256'] == pinned['groups_sha256'],
                'Changed registered cohort, references or deletion groups: '+key)
        identities[key] = head.panels.identities(cohort, hashes)
        require(all(len(values) == 400 for values in identities[key].values()), 'Duplicate rows in '+key)
        rows[key] = cohort
    audit = {'search_confirm': head.panels.no_overlap(identities['search'], identities['confirm'], 'search-confirm')}
    calibration_path = ROOT/'artifacts/data/calibration.json'
    require(digest(calibration_path) == spec['confirm']['exclusions'][str(calibration_path.relative_to(ROOT))],
            'Different calibration prompts')
    calibration = {r['id']:r for r in read(calibration_path)}
    captured = [calibration[k] for k in mechanism['fit']+mechanism['heldout']]
    require(len({r['id'] for r in captured}) == len(captured) == 16, 'Expected 16 distinct mechanism trajectories')
    fit_keys = head.panels.identities(captured, [])
    for key, values in identities.items():
        audit[key+'_mechanism'] = head.panels.no_overlap(values, fit_keys, key+'-mechanism')
    return rows, audit, captured[0]


def register():
    env = read(cfg.OUT/'protocol.json')
    mechanism, fit = read(FIT/'design.json'), read(FIT/'fit.json')
    require(digest(cfg.OUT/'protocol.json') == '877563311c8b02a2ba633ca2a17261cd89b4b7a0706015b5811388fc6ed67e05'
            and read(FIT/'result.json')['fit_sha256'] == digest(FIT/'fit.json')
            and fit['design'] == digest(FIT/'design.json') and fit['fit'] == mechanism['fit']
            and fit['fit_moments_sha256'] == digest(FIT/'fit_moments.npz'), 'Changed fitted schedules or physical protocol')
    schedules = fit['schedules']
    require(set(schedules) == set(ARMS) and schedules['stock'] == [1.]*20
            and len({tuple(v) for v in schedules.values()}) == len(ARMS)
            and all(len(v) == 20 and v[0] == v[-1] == 1 and all(0 <= c <= 1 for c in v) for v in schedules.values()),
            'Expected three distinct frozen damping schedules')
    require(env['stock_transformer'] == mechanism['quantized_checkpoint'] == head.stock.release_identity()
            and env['bf16_transformer'] == mechanism['teacher'] and env['wheel'] == head.fit.cap.repeat.wheel()
            and env['scorer'] == study.policy() and env['pipeline_sha256'] == digest(Path(inspect.getfile(pipeline_class('sana'))))
            and all(digest(ROOT/key) == h for key,h in env['bf16_and_shared_assets'].items()),
            'Changed transformer, VAE, scheduler, native wheel, scorer or pipeline')
    rows, audit, smoke = panels(env, mechanism)
    grid = DPMSolverMultistepScheduler.from_pretrained(ROOT/'artifacts/models/sana', subfolder='scheduler')
    grid.set_timesteps(20)
    require(grid.timesteps.tolist() == mechanism['timesteps'] and grid.sigmas.tolist() == mechanism['sigmas'],
            'Standard SANA scheduler no longer produces the calibration grid')
    order = {p:head.orders(rows['search'], list(ARMS), 'masked-kv/'+p) for p in PASSES}
    require(order[PASSES[0]] != order[PASSES[1]], 'Both fresh searches have the same execution order')
    modules = [Path(__file__), Path(solver.__file__), Path(cfg.__file__), Path(head.__file__), Path(head.panels.__file__),
               *(Path(inspect.getfile(f)) for f in (SanaDampedMidpointScheduler, DPMSolverMultistepScheduler,
                 study.measure, study.generate_one, study.benchmark, study.groups, study.fid_terms, head.confidence,
                 head.orders, head.store_result, head.stock.load_public, gaussian_fid))]
    spec = {k:env[k] for k in ['stock_head_words','stock_transformer','bf16_transformer','bf16_and_shared_assets',
                                'wheel','scorer','settings','tf32','pipeline_sha256','native_projections','total_projections']}
    spec.update(schedules=schedules, timesteps=grid.timesteps.tolist(), sigmas=grid.sigmas.tolist(), arms=list(ARMS),
                source_fit=digest(FIT/'fit.json'), mechanism=digest(FIT/'design.json'), prior_cfg_protocol=digest(cfg.OUT/'protocol.json'),
                source_sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in modules},
                encoder=head.panels.encoder(verify_files=True)['sha256'], smoke_row=smoke,
                search=env['search'], confirm=env['confirm'], overlap=audit, order_hashes={p:objhash(v) for p,v in order.items()},
                selection='Two separate fresh native search processes. Interleave stock, FD and MSE on the same 400 prompts and seeds per pass. Minimize the arithmetic mean of the two ordinary image FIDs, tie order stock, fd, mse. Also freeze the best nonstock for the factorial.',
                confirmation='Generate all four native/BF16 by stock/nonstock schedules on the disjoint CFG confirmation cohort. Constant CFG 4.5, 20 original grid steps, release versus unmodified BF16 transformer. Use stock solver for control. Measure full-trajectory FID400 and independent 3+10 interleaved batch-one latency.',
                primary='(native nonstock minus native stock) minus (BF16 nonstock minus BF16 stock). Report each contrast and global search winner versus stock on native; if stock won the latter is identically zero. Compute matched ten-group deletion t(9) sensitivity intervals.',
                reuse='All 4,000 quality images come from this study. Known head/CFG/control outcomes never supply an arm. Freeze both decisions before accessing the confirmation generation.')
    if not (OUT/'protocol.json').exists():
        require(not any((OUT/k).exists() for k in (*PASSES,'confirm','selection.json')), 'Study began before registration')
    freeze(OUT/'protocol.json',spec)
    return rows, spec


def roles_for(stage, nonstock=None):
    if stage in PASSES:
        return {a:('native',a) for a in ARMS}
    if stage == 'smoke':
        return {b+'_'+a:(b,a) for b in ('native','bf16') for a in ARMS}
    require(stage == 'confirm' and nonstock in ARMS[1:], 'Holdout requires a frozen nonstock candidate')
    return {a:(a.split('_')[0], 'stock' if a.endswith('_stock') else nonstock) for a in cfg.CONFIRM}


class QualityCalls:
    def __init__(self, deploy, folder, run, roles, spec):
        self.deploy, self.roles, self.spec, self.run = deploy, roles, spec, run
        self.session = folder/'sessions'/uuid4().hex
        freeze(self.session/'session.json', dict(run=run, process=head.process_id()))

    def activate(self, arm):
        self.deploy.activate(arm)

    def image(self, arm, row):
        image = self.deploy.image(arm,row)
        require(self.deploy.trace == solver.expected_trace(self.spec,self.roles[arm]), 'Unexpected actual solver trajectory')
        freeze(self.session/arm/(row['filename']+'.json'), dict(run=self.run, id=row['id'], seed=row['seed'], arm=arm,
               trace=self.deploy.trace, rgb_sha256=sha256(image.tobytes()).hexdigest()))
        return image


def audit_calls(folder, rows, roles, run, spec):
    sessions, seen, hashes = {}, defaultdict(set), {}
    allowed = {r['filename']:r for r in rows}
    expected = {a:solver.expected_trace(spec,role) for a,role in roles.items()}
    for path in sorted((folder/'sessions').glob('*/session.json')):
        meta, name = read(path), path.parent.name
        require(meta['run'] == run and len(meta['process']) == 3, 'Unmatched generation process')
        sessions[name] = tuple(meta['process'])
        hashes[str(path.relative_to(folder))] = digest(path)
        for call in sorted(path.parent.glob('*/*.json')):
            a, r, item = call.parent.name, allowed[call.stem], read(call)
            require(item == dict(run=run,id=r['id'],seed=r['seed'],arm=a,trace=expected[a],rgb_sha256=item['rgb_sha256']),
                    'Incorrect midpoint, model or row receipt')
            seen[a,call.stem,item['rgb_sha256']].add(name)
            hashes[str(call.relative_to(folder))] = digest(call)
    for r in rows:
        common = set(sessions)
        for a in roles:
            with Image.open(folder/'images'/a/(r['filename']+'.png')) as im:
                require(im.size == (1024,1024) and im.mode == 'RGB','Unexpected output image')
                common &= seen[a,r['filename'],sha256(im.tobytes()).hexdigest()]
        require(common, 'A prompt lacks matching co-run physical calls for all arms')
    return dict(processes=sorted(map(list,set(sessions.values()))), sessions=len(sessions), n=len(rows)*len(roles),
                trace=expected, observations_sha256=objhash(hashes))


def prepare_device():
    head.exclusive()
    require(torch.cuda.get_device_capability() == (12,0) and '5090' in torch.cuda.get_device_name(), 'Require SM120 RTX 5090')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True


def measure(stage, rows, roles, spec, *, replay, selection=None):
    folder, arms = OUT/stage, list(roles)
    complete = folder/'completion.json'
    require(not replay or complete.is_file(), 'Missing complete ordinary session')
    if not replay:
        prepare_device()
    emb = head.panels.embeddings(rows,encode=not replay)
    key = 'search' if stage in PASSES else 'confirm'
    cohort = spec[key]
    require(len(rows) == 400 and objhash(rows) == cohort['ordered_rows_sha256'], 'Wrong panel')
    binding = OUT/(key+'_embeddings.json')
    require(not replay or binding.exists(), 'Missing embedding binding')
    freeze(binding, dict(cohort=key,rows=cohort['ordered_rows_sha256'],ordered_embeddings_sha256=emb))
    order = objhash(head.orders(rows,arms,'masked-kv/'+stage))
    require(stage not in PASSES or order == spec['order_hashes'][stage], 'Changed planned execution order')
    execution = folder/'execution.json'
    require(not replay or execution.is_file(), 'Missing stage execution')
    freeze(execution,dict(protocol=digest(OUT/'protocol.json'),stage=stage,roles={a:list(v) for a,v in roles.items()},
                          selection=selection,ordered_rows_sha256=cohort['ordered_rows_sha256'], embeddings=emb,
                          references=cohort['references_sha256'],order_sha256=order,scorer=spec['scorer']))
    run = digest(execution)
    deploy = None if replay else solver.Deployment(roles,spec['schedules'],spec)
    try:
        observed = None if replay else QualityCalls(deploy,folder,run,roles,spec)
        banks, result = study.measure(folder,rows,arms,run,spec['scorer'],observed)
        require(result['order_sha256'] == order, 'Different realized generation order')
        audit = audit_calls(folder,rows,roles,run,spec)
        timing = None
        if stage == 'confirm':
            clock = folder/'latency.json'
            require(not replay or clock.is_file(), 'Missing four-arm latency')
            with nullcontext() if replay else deploy.timing():
                seconds = study.benchmark(folder,deploy,rows,arms,run)
            timing = dict(median_seconds=seconds, latency_sha256=digest(clock))
    finally:
        if deploy is not None:
            deploy.restore()
    independent = {a:gaussian_fid(banks[a],banks['reference']) for a in arms}
    head.verify_numbers(independent, {a:result['scores'][a]['fid'] for a in arms})
    head.store_result(complete, dict(run=run,ordinary=result,independent_fid=independent,calls=audit,timing=timing))
    return banks, read(complete)


def search_stats(banks, labels):
    require(set(banks) == set(PASSES) and np.array_equal(banks[PASSES[0]]['reference'],banks[PASSES[1]]['reference']),
            'Missing pass or different real feature matrix')
    tables = {p:cfg.sample_scores(banks[p],labels,ARMS) for p in PASSES}
    mean = [{a:(x[a]+y[a])/2 for a in ARMS} for x,y in zip(tables[PASSES[0]],tables[PASSES[1]],strict=True)]
    tables['mean'] = mean
    return dict(winner=min(ARMS,key=mean[0].__getitem__),nonstock=min(ARMS[1:],key=mean[0].__getitem__),
                fids={k:v[0] for k,v in tables.items()},
                contrasts={k:{a+'_minus_'+b:cfg.contrast(t,{a:1,b:-1}) for b,a in combinations(ARMS,2)}
                           for k,t in tables.items()})


def choose(rows, spec, *, verify):
    path = OUT/'selection.json'
    require(not verify or path.exists(), 'Missing frozen deployment selection')
    require(path.exists() or not (OUT/'confirm').exists(), 'Confirmation started before selection')
    banks, processes, sources = {}, {}, {}
    for p in PASSES:
        banks[p], rec = measure(p,rows,roles_for(p),spec,replay=True)
        processes[p] = {tuple(v) for v in rec['calls']['processes']}
        sources[p] = digest(OUT/p/'completion.json')
    require(all(processes.values()) and processes[PASSES[0]].isdisjoint(processes[PASSES[1]]),
            'Search realizations share a process')
    result = search_stats(banks,study.groups(rows))
    for p in PASSES:
        head.verify_numbers(result['fids'][p], read(OUT/p/'completion.json')['independent_fid'])
    head.store_result(path, dict(**result,protocol=digest(OUT/'protocol.json'),sessions=sources,
                          winner_schedule=spec['schedules'][result['winner']], nonstock_schedule=spec['schedules'][result['nonstock']],
                          prompts=len(rows),fresh_images=2*len(ARMS)*len(rows)))
    return read(path)


def smoke(spec):
    path, row, roles = OUT/'smoke.json', spec['smoke_row'], roles_for('smoke')
    if path.exists():
        rec = read(path)
        require(rec['protocol']==digest(OUT/'protocol.json') and rec['row']==row
                and rec['traces']=={a:solver.expected_trace(spec,role) for a,role in roles.items()}, 'Changed smoke receipt')
        return
    prepare_device()
    emb = head.panels.embeddings([row],encode=True)
    deploy = solver.Deployment(roles,spec['schedules'],spec)
    traces, pixels = {}, {}
    try:
        for a,role in roles.items():
            deploy.activate(a)
            im = deploy.image(a,row)
            require(im.size == (1024,1024) and im.mode == 'RGB' and deploy.trace == solver.expected_trace(spec,role),
                    'Smoke did not use registered calls or image size')
            traces[a], pixels[a] = deploy.trace, sha256(im.tobytes()).hexdigest()
    finally:
        deploy.restore()
    freeze(path,dict(protocol=digest(OUT/'protocol.json'),row=row,embedding=emb,traces=traces,rgb_sha256=pixels))


def execute(stage):
    rows, spec = register()
    if stage == 'prepare':
        return
    if stage == 'smoke':
        smoke(spec)
        return
    if stage in PASSES:
        require(stage == PASSES[0] or (OUT/PASSES[0]/'completion.json').is_file(), 'First complete search-a')
        measure(stage,rows['search'],roles_for(stage),spec,replay=(OUT/stage/'completion.json').exists())
        return
    choice = choose(rows['search'],spec,verify=stage != 'select')
    if stage == 'select':
        return
    require(stage != 'verify' or (OUT/'completion.json').is_file(), 'Missing completed factorial')
    roles = roles_for('confirm',choice['nonstock'])
    bank, rec = measure('confirm',rows['confirm'],roles,spec,replay=stage=='verify' or (OUT/'confirm/completion.json').is_file(),
                        selection=digest(OUT/'selection.json'))
    earlier = {tuple(pid) for p in PASSES for pid in read(OUT/p/'completion.json')['calls']['processes']}
    require(earlier.isdisjoint(map(tuple,rec['calls']['processes'])), 'Holdout and search share a generation process')
    result = cfg.confirm_stats(bank,study.groups(rows['confirm']))
    head.verify_numbers(result['fids'],rec['independent_fid'])
    seconds = rec['timing']['median_seconds']
    winner = choice['winner']
    result.update(n=len(rows['confirm']), roles={k:list(v) for k,v in roles.items()},winner=winner,nonstock=choice['nonstock'],
                  native_winner_minus_stock=(result['contrasts']['native_selected_minus_stock'] if winner != 'stock'
                                             else head.confidence(0.,[0.]*10)),
                  timing=rec['timing'], timing_ratio={b:seconds[b+'_selected']/seconds[b+'_stock'] for b in ('native','bf16')},
                  native_speedup={s:seconds['bf16_'+s]/seconds['native_'+s] for s in ('stock','selected')},
                  protocol=digest(OUT/'protocol.json'),selection=digest(OUT/'selection.json'),
                  holdout=digest(OUT/'confirm/completion.json'),features=rec['ordinary']['feature_sha256'])
    head.store_result(OUT/'confirmation.json',result)
    freeze(OUT/'completion.json',dict(status='measured',n=len(rows['confirm']),new_search_images=choice['fresh_images'],
            new_confirmation_images=len(roles)*len(rows['confirm']),confirmation=digest(OUT/'confirmation.json'),
            selection=result['selection'],holdout=result['holdout'],latency=rec['timing']['latency_sha256']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','smoke',*PASSES,'select','confirm','verify'])
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with (OUT/'.fid.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args.stage)
