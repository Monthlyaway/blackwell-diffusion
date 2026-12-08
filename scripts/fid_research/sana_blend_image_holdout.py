"""Confirm a direct image-FID-selected SANA terminal blend with four ordinary deployments."""
import argparse
from contextlib import nullcontext
import fcntl
from hashlib import sha256
import inspect
from pathlib import Path

from diffusers import DPMSolverMultistepScheduler
from PIL import Image
import torch

from atomic_metadata import atomic_write_text
from blackwell_quant.research.sana_terminal_blend import SanaTerminalBlendScheduler
from blackwell_quant.runtime import pipeline_class
import sana_blend_image_deploy as deploy
from sana_blend_image_search import WEIGHTS as ALPHAS, decisions
import sana_cfg_image_fid as cfg
import sana_midpoint_image_fid as midpoint
from search_gains import record
from verify_deployment_table import gaussian_fid

ROOT, head, study = cfg.ROOT, cfg.donor, cfg.study
read, digest, freeze, require, objhash = cfg.read, cfg.digest, cfg.freeze, cfg.require, cfg.objhash
OUT = cfg.OUT.parent / 'terminal_blend_image_fid_v1'
MECHANISM = cfg.OUT.parent / 'terminal_velocity_blend_v1/design.json'
CFG_PROTOCOL = '877563311c8b02a2ba633ca2a17261cd89b4b7a0706015b5811388fc6ed67e05'


def register():
    env = read(cfg.OUT/'protocol.json')
    require(digest(cfg.OUT/'protocol.json')==CFG_PROTOCOL and env['settings']==dict(steps=20,resolution=1024,guidance=4.5,batch_size=1)
            and env['scorer']==study.policy() and env['wheel']==head.fit.cap.repeat.wheel()
            and env['stock_transformer']==head.stock.release_identity() and env['tf32']==dict(matmul=False,cudnn=True)
            and all(digest(ROOT/p)==h for p,h in env['bf16_and_shared_assets'].items())
            and env['pipeline_sha256']==digest(Path(inspect.getfile(pipeline_class('sana')))),
            'Changed conditioning, released model, BF16 weights, scheduler or scorer')
    mechanism = read(MECHANISM)['design']
    require(mechanism['grid']==list(ALPHAS.values()) and mechanism['native']==env['stock_transformer']
            and mechanism['teacher']==env['bf16_transformer'], 'Changed calibration model or coefficient grid')
    rows, audit, smoke = midpoint.panels(env,mechanism)
    base = DPMSolverMultistepScheduler.from_pretrained(ROOT/'artifacts/models/sana',subfolder='scheduler')
    base.set_timesteps(20)
    modules = [Path(__file__), Path(deploy.__file__), Path(cfg.__file__), Path(midpoint.__file__)]
    modules.extend(Path(inspect.getfile(f)) for f in (SanaTerminalBlendScheduler, DPMSolverMultistepScheduler,
                   deploy.SchedulerDeployment, study.measure, study.benchmark, study.generate_one, head.store_result,
                   head.panels.embeddings, head.stock.load_public, head.orders, gaussian_fid))
    keys = ('stock_transformer','stock_head_words','bf16_transformer','bf16_and_shared_assets','scorer',
            'settings','tf32','wheel','pipeline_sha256','native_projections','total_projections','search','confirm')
    spec = dict({k:env[k] for k in keys}, alphas=ALPHAS, timesteps=base.timesteps.tolist(), sigmas=base.sigmas.tolist(),
                mechanism=digest(MECHANISM), cfg_protocol=CFG_PROTOCOL, source_sha256={
                    str(p.relative_to(ROOT)):digest(p) for p in modules}, disjoint=audit, smoke_row=smoke,
                comparison='Four newly generated images per prompt. Each precision runs the stock solver and the best nonzero coefficient by two native search FIDs. Also evaluate the global choice versus native stock.',
                population='This 400-prompt confirmation panel is disjoint from the two search passes and the 16 mechanism prompts. The prior CFG and midpoint studies use this same confirmation cohort; all current images and clocks are fresh.',
                order_sha256=objhash(head.orders(rows['confirm'],cfg.CONFIRM,'masked-kv/confirm')),
                uncertainty='Ten balanced paired deletions of 40 prompts. Contrast native and BF16 effects and their difference using t(9).',
                timing='Three warmup and ten synchronized single-image calls per arm in interleaved order, cached text through PIL conversion. Remove call tracing for timing.')
    path = OUT/'holdout_protocol.json'
    if not path.exists():
        require(not any((OUT/name).exists() for name in (*cfg.PASSES,'selection.json','confirm')),
                'Register before terminal blend search generation')
    freeze(path,spec)
    return rows['confirm'], spec


def chosen(spec):
    path = OUT/'selection.json'
    require((OUT/'selection.verified.sha256').read_text().split()==[digest(path),str(path.relative_to(ROOT))],
            'A verified, frozen search selection is required')
    plan, selection = read(OUT/'protocol.json'), read(path)
    require(selection['protocol_sha256']==digest(OUT/'protocol.json') and plan['weights']==spec['alphas']
            and selection['implementation']==digest(OUT/'implementation.json')
            and all(plan[k]==spec[k] for k in ('stock_transformer','stock_head_words','bf16_transformer','bf16_and_shared_assets',
            'scorer','settings','tf32','wheel','pipeline_sha256','timesteps','sigmas','search','confirm')),
            'Search and confirmation deployments or objectives differ')
    fids, processes = {},[]
    for p in cfg.PASSES:
        source = OUT/p/'completion.json'
        require(selection['sessions'][p]==digest(source), 'Changed search session')
        receipt = read(source)
        require(len(receipt['process'])==3 and selection['processes'][p]==receipt['process'], 'Missing search process')
        processes.append(receipt['process'])
        fids[p]=receipt['independent_fid']
    require(processes[0]!=processes[1] and all(selection[k]==v for k,v in decisions(fids).items()),
            'Frozen global or nonzero choice differs from the repeated independent image FIDs')
    return selection, processes


def roles_for(alpha):
    require(alpha in list(ALPHAS.values())[1:], 'The factorial comparison needs a nonzero coefficient')
    return {arm:(arm.split('_')[0],0. if arm.endswith('_stock') else alpha) for arm in cfg.CONFIRM}


class ObservedImages:
    """Write the evidence alongside each physical image, including process identity on retry."""

    def __init__(self, live, folder, run):
        self.live, self.folder, self.run = live,folder,run
        self.activate = live.activate
        self.process = head.process_id()

    def image(self, arm, row):
        image = self.live.image(arm,row)
        require(self.live.trace==self.live.expected[arm], 'Missing expected ordinary terminal velocity trace')
        trace = dict(run=self.run,id=row['id'],seed=row['seed'],arm=arm,process=self.process,
                     trace_sha256=objhash(self.live.trace),rgb_sha256=sha256(image.tobytes()).hexdigest())
        record(self.folder/'observed'/arm/(row['filename']+'.json'),trace)
        return image


def observations(folder, rows, expected, run, search_processes):
    checks, processes = [],set()
    for r in rows:
        row_processes = set()
        for arm, signature in expected.items():
            file = folder/'observed'/arm/(r['filename']+'.json')
            call = read(file)
            with Image.open(folder/'images'/arm/(r['filename']+'.png')) as image:
                require(image.mode=='RGB' and image.size==(1024,1024) and call==dict(run=run,id=r['id'],seed=r['seed'],
                        arm=arm,process=call['process'],trace_sha256=objhash(signature),rgb_sha256=sha256(image.tobytes()).hexdigest()),
                        'Changed holdout pixels, applied terminal flow or prompt')
            require(len(call['process'])==3, 'Missing generation process')
            row_processes.add(tuple(call['process']))
            checks.append(digest(file))
        require(len(row_processes)==1, 'The four arms of a held-out prompt must share a process')
        processes.update(row_processes)
    require(processes.isdisjoint(map(tuple,search_processes)), 'Search and confirmation share a generation process')
    return dict(n=len(checks),processes=sorted(map(list,processes)),traces=expected,observations_sha256=objhash(checks))


def run(stage):
    rows, spec = register()
    if stage=='prepare':
        return
    choice, search_processes = chosen(spec)
    arms = cfg.CONFIRM
    roles = roles_for(choice['nonstock_alpha'])
    expected = {a:deploy.expected_trace(spec,role) for a,role in roles.items()}
    folder = OUT/'confirm'
    completion = OUT/'completion.json'
    replay = stage=='verify' or completion.is_file()
    require(not replay or completion.is_file(), 'Missing ordinary holdout completion')
    if not replay:
        midpoint.prepare_device()
    embeds = head.panels.embeddings(rows,encode=not replay)
    ex = folder/'execution.json'
    require(not replay or ex.is_file(), 'Missing holdout execution')
    freeze(ex,dict(protocol=digest(OUT/'holdout_protocol.json'),search_protocol=digest(OUT/'protocol.json'),
                   selection=digest(OUT/'selection.json'),roles={k:list(v) for k,v in roles.items()},
                   panel=spec['confirm'],embeddings=embeds,scorer=spec['scorer'],order_sha256=spec['order_sha256']))
    run_sha = digest(ex)
    live = None if replay else deploy.Deployment(roles,spec)
    try:
        observer = None if replay else ObservedImages(live,folder,run_sha)
        banks, ordinary = study.measure(folder,rows,arms,run_sha,spec['scorer'],observer)
        require(ordinary['order_sha256']==spec['order_sha256'], 'Changed generation order')
        calls = observations(folder,rows,expected,run_sha,search_processes)
        clock = folder/'latency.json'
        require(not replay or clock.is_file(), 'Missing holdout latency measurements')
        with nullcontext() if replay else live.timing():
            seconds = study.benchmark(folder,live,rows,arms,run_sha)
    finally:
        if live is not None:
            live.restore()
    stats = cfg.confirm_stats(banks,study.groups(rows))
    independent = {a:gaussian_fid(banks[a],banks['reference']) for a in arms}
    head.verify_numbers(stats['fids'],{a:ordinary['scores'][a]['fid'] for a in arms})
    head.verify_numbers(stats['fids'],independent)
    effect = stats['contrasts']['native_selected_minus_stock'] if choice['winner']!='stock' else head.confidence(0.,[0.]*10)
    stats.update(n=len(rows),execution_sha256=run_sha,protocol=digest(OUT/'holdout_protocol.json'),selection=digest(OUT/'selection.json'),
                 winner=choice['winner'],nonstock=choice['nonstock'],winner_alpha=choice['winner_alpha'],nonstock_alpha=choice['nonstock_alpha'],
                 roles={k:list(v) for k,v in roles.items()},native_winner_minus_stock=effect,ordinary=ordinary,calls=calls,
                 independent_fid=independent,median_seconds=seconds,latency_sha256=digest(clock),
                 timing_ratio={b:seconds[b+'_selected']/seconds[b+'_stock'] for b in ('native','bf16')},
                 native_speedup={s:seconds['bf16_'+s]/seconds['native_'+s] for s in ('stock','selected')})
    result = OUT/'confirmation.json'
    head.store_result(result,stats)
    freeze(completion,dict(status='measured',n=len(rows),new_confirmation_images=len(rows)*len(roles),
                           confirmation=digest(result),selection=stats['selection'],latency=digest(clock)))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','confirm','verify'))
    stage = cli.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.holdout.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(stage)
        if stage=='verify':
            source = OUT/'completion.json'
            atomic_write_text(OUT/'verified.sha256',digest(source)+'  '+str(source.relative_to(ROOT))+'\n')
