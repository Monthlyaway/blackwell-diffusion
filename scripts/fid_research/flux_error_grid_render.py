"""Render and time four ordinary FluxPipeline Euler calls on a frozen physical sigma grid."""
import argparse
from contextlib import contextmanager
import fcntl
from importlib.metadata import version
import inspect
import math
from pathlib import Path
from time import perf_counter

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline
from PIL import Image

import flux_lite_public_native as public
import flux_quadrature_driver as loader
from flux_error_grid_protocol import HOLD, LOCAL, OUT, ROOT, TRAIN, digest, quality_rows, read, require, seal
from single_image_io import atomic_save_png


NAMES = ('stock', 'half', 'full')
STOCK = [1., .75, .5, .25, 0.]


def implementation():
    paths = [Path(__file__), Path(loader.__file__), Path(public.__file__),
             Path(inspect.getfile(quality_rows)), Path(inspect.getfile(seal)), Path(inspect.getfile(atomic_save_png)),
             ROOT/'src/blackwell_quant/runtime.py', Path(__file__).with_name('flux_error_grid_protocol.py')]
    return dict(protocol=digest(OUT/'protocol.json'), sources={str(p.relative_to(ROOT)): digest(p) for p in paths},
                diffusers_pipeline=digest(Path(inspect.getfile(FluxPipeline))),
                euler_scheduler=digest(Path(inspect.getfile(FlowMatchEulerDiscreteScheduler))),
                packages={p:version(p) for p in ('diffusers', 'torch', 'nunchaku', 'pillow')})


def physical_grids(grids):
    require(set(grids) == set(NAMES) and grids['stock'] == STOCK, 'Missing grid or changed stock Euler schedule')
    unique, aliases = {}, {}
    for name in NAMES:
        g = torch.tensor(grids[name], dtype=torch.float32)
        require(g.shape == (5,) and g.tolist() == grids[name] and g[0] == 1. and g[-1] == 0.,
                'Expected physical float32 sigmas from one to zero')
        widths = g[:-1] - g[1:]
        require(bool(((widths >= .1875 - 1e-7) & (widths <= .3125 + 1e-7)).all()), 'Grid violates width bounds')
        match = next((key for key in unique if unique[key] == g.tolist()), None)
        aliases[name] = name if match is None else match
        if match is None:
            unique[name] = g.tolist()
    return unique, aliases


def plan(stage, precision):
    require(stage in ('fit','holdout','clock') and precision in ('native','bf16')
            and (stage != 'fit' or precision == 'native'), 'Unsupported grid stage or precision')
    imp = OUT/'render_implementation.json'
    require(read(imp) == implementation(), 'Different generation implementation or package')
    spec = read(OUT/'protocol.json')
    manifest = TRAIN if stage == 'fit' else HOLD
    require(digest(manifest) == spec['assets'][str(manifest.relative_to(ROOT))], 'Changed frozen quality panel')
    geom = read(OUT/'geometry.json')
    protocol = digest(OUT/'protocol.json')
    require(geom['protocol'] == protocol and
            all(digest(OUT/'calibration'/s/'complete.json') == geom['complete'][s] for s in ('native','repeat','bf16')),
            'Geometry differs from the completed calibration')
    grids, aliases = physical_grids(geom['grids'])
    selection = None
    if stage != 'fit':
        chosen = read(OUT/'selection.json')
        winner = chosen['winner']
        require(chosen['protocol'] == protocol and chosen['geometry'] == digest(OUT/'geometry.json') and
                winner in grids and chosen['grid'] == grids[winner], 'Invalid frozen grid choice')
        require(winner != 'stock', 'Stock was selected; holdout and clocks are closed')
        selection = digest(OUT/'selection.json')
        grids = {name:grids[name] for name in ('stock', winner)}
        aliases = {name:name for name in grids}
    return dict(protocol=protocol, geometry=digest(OUT/'geometry.json'), selection=selection,
                implementation=digest(imp), panel=digest(manifest), precision=precision, stage=stage, arms=list(grids),
                grids=grids, aliases=aliases, weights=spec['original_nvfp4'] if precision == 'native' else spec['bf16'])


def panel(stage):
    rows = quality_rows('train' if stage == 'fit' else 'holdout')
    return rows[:13] if stage == 'clock' else rows


def cached_condition(row):
    path = public.cached_path(row)
    require(digest(path) == row['embedding_sha256'], 'Changed prompt archive')
    stored = torch.load(path, map_location='cpu', weights_only=True)
    require(stored['model'] == 'flux' and stored['prompt'] == row['prompt'] and
            stored['encoder_provenance_sha256'] == public.ENCODER, 'Changed prompt or encoder')
    kw = stored['kwargs']
    shapes = dict(prompt_embeds=(1,256,4096), pooled_prompt_embeds=(1,768))
    require(set(kw) == set(shapes) and all(kw[k].shape == v and kw[k].dtype == torch.bfloat16
                                         for k,v in shapes.items()), 'Invalid FLUX conditioning')
    return kw


@torch.inference_mode()
def ordinary(pipe, conditions, seed, grid):
    kwargs = {k:v.to('cuda') for k,v in conditions.items()}
    return pipe(**kwargs, height=1024, width=1024, num_inference_steps=4, guidance_scale=0.,
                max_sequence_length=256, sigmas=grid[:-1],
                generator=torch.Generator(device='cpu').manual_seed(seed)).images[0]


def expected_trace(grid):
    times = torch.tensor(grid[:-1], dtype=torch.float32) * 1000
    # FluxPipeline first casts the raw scheduler time to the latent dtype, then divides by 1000.
    return dict(sigmas=grid, timesteps=times.tolist(),
                denoiser_timestep_bf16=(times.bfloat16() / 1000).float().tolist())


def check_scheduler(pipe, grid, image):
    sch = pipe.scheduler
    expected = expected_trace(grid)
    require(sch.timesteps.dtype == sch.sigmas.dtype == torch.float32 and sch.step_index == 4 and
            pipe.num_timesteps == 4 and sch.sigmas.detach().cpu().tolist() == expected['sigmas'] and
            sch.timesteps.detach().cpu().tolist() == expected['timesteps'], 'Changed physical Euler update grid')
    require(image.mode == 'RGB' and image.size == (1024,1024), 'Wrong ordinary PIL output')


@contextmanager
def denoiser_trace(transformer):
    calls = []
    def before(_module, _args, kw):
        t = kw['timestep']
        require(t.shape == (1,) and t.dtype == torch.bfloat16, 'Wrong actual timestep input')
        calls.append(t.detach().clone())
    handle = transformer.register_forward_pre_hook(before, with_kwargs=True)
    try:
        yield calls
    finally:
        handle.remove()


def measured_image(pipe, conditions, row, grid):
    with denoiser_trace(pipe.transformer) as calls:
        image = ordinary(pipe, conditions, row['seed'], grid)
    check_scheduler(pipe, grid, image)
    require(len(calls) == 4, 'Wrong actual denoiser call count')
    times = torch.cat(calls).float().cpu().tolist()
    trace = expected_trace(grid)
    require(times == trace['denoiser_timestep_bf16'], 'Wrong actual BF16 denoiser times')
    return image, dict(sigmas=pipe.scheduler.sigmas.cpu().tolist(), timesteps=pipe.scheduler.timesteps.cpu().tolist(),
                       denoiser_timestep_bf16=times)


def order_for(arms, i):
    start = i % len(arms)
    return arms[start:] + arms[:start]


def live_runtime(spec, runtime):
    packages = read(OUT/'render_implementation.json')['packages']
    require('5090' in runtime['device'] and runtime['torch'] == packages['torch'] and
            runtime['diffusers'] == packages['diffusers'], 'Incompatible live FLUX runtime')
    if spec['precision'] == 'native':
        require(runtime['nvfp4_modules'] == 304 and runtime['nunchaku'] == packages['nunchaku'] and
                runtime['checkpoint_sha256'] == spec['weights'] and runtime['base_sha256'] == public.BASE_FILES and
                runtime['encoder_provenance_sha256'] == public.ENCODER, 'Wrong live original NVFP4 checkpoint')
    else:
        require(runtime['checkpoint'] == spec['weights'], 'Wrong BF16 checkpoint')


def execution(stage, precision):
    folder = OUT/stage/precision
    spec = plan(stage, precision)
    record = read(folder/'execution.json')
    require(all(record[k] == v for k,v in spec.items()), 'Changed execution provenance')
    live_runtime(spec, record['runtime'])
    return folder, spec, digest(folder/'execution.json')


def row_path(folder, row):
    return folder/'rows'/(row['filename']+'.json')


def png_path(spec, arm, row):
    return LOCAL/spec['stage']/spec['precision']/arm/(row['filename']+'.png')


def verify_row(folder, spec, run, row, i):
    path = row_path(folder, row)
    info = read(path)
    order = order_for(spec['arms'], i)
    require(info['run'] == run and info['id'] == row['id'] and info['seed'] == row['seed'] and
            info['embedding'] == row['embedding_sha256'] and info['order'] == order and
            set(info['images']) == set(info['traces']) == set(order), 'Changed row or arm population')
    for arm in order:
        png = png_path(spec, arm, row)
        require(info['traces'][arm] == expected_trace(spec['grids'][arm]) and
                info['images'][arm] == dict(path=str(png.relative_to(ROOT)), sha256=digest(png)),
                'Changed deployed clock grid or ordinary PNG')
        with Image.open(png) as im:
            require(im.format == 'PNG' and im.mode == 'RGB' and im.size == (1024,1024), 'Invalid generated image')
    return digest(path)


def checked_generation(folder, spec, run, rows):
    require(set((folder/'rows').glob('*.json')) == {row_path(folder, r) for r in rows}, 'Wrong receipt population')
    image_root = LOCAL/spec['stage']/spec['precision']
    require(set(image_root.rglob('*.png')) == {png_path(spec,arm,r) for arm in spec['arms'] for r in rows},
            'Wrong generated PNG population')
    return dict(run=run, **spec, n=len(rows),
                row_sha256=[verify_row(folder, spec, run, row, i) for i,row in enumerate(rows)])


def verify_generated(stage, precision):
    require(stage in ('fit', 'holdout'), 'Unknown image stage')
    folder, spec, run = execution(stage, precision)
    result = checked_generation(folder, spec, run, panel(stage))
    require(read(folder/'generated.json') == result, 'Changed generated-image receipt')
    return result


def generation(stage, precision):
    folder = OUT/stage/precision
    if (folder/'generated.json').exists():
        return verify_generated(stage, precision)
    spec = plan(stage, precision)
    rows = panel(stage)
    pipe, runtime = loader.pipeline(precision)
    live_runtime(spec, runtime)
    seal(folder/'execution.json', dict(**spec, runtime=runtime))
    run = digest(folder/'execution.json')
    for i,row in enumerate(rows):
        mark = row_path(folder, row)
        if mark.exists():
            verify_row(folder, spec, run, row, i)
            continue
        conditions = cached_condition(row)
        images, traces = {}, {}
        order = order_for(spec['arms'], i)
        for arm in order:
            image, traces[arm] = measured_image(pipe, conditions, row, spec['grids'][arm])
            path = png_path(spec, arm, row)
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_save_png(image, path)
            images[arm] = dict(path=str(path.relative_to(ROOT)), sha256=digest(path))
        seal(mark, dict(run=run, id=row['id'], seed=row['seed'], embedding=row['embedding_sha256'],
                        order=order, images=images, traces=traces))
        if (i+1)%16 == 0:
            print(stage, precision, i+1, flush=True)
    done = checked_generation(folder, spec, run, rows)
    seal(folder/'generated.json', done)
    return done


def clock_orders(spec, rows):
    return [dict(id=r['id'], seed=r['seed'], embedding=r['embedding_sha256'],
                 phase='warmup' if i<3 else 'measured', arms=order_for(spec['arms'], i))
            for i,r in enumerate(rows)]


def verify_clock(precision):
    folder, spec, run = execution('clock', precision)
    record = read(folder/'timing.json')
    raw_file = folder/'calls.json'
    raw = read(raw_file)
    order = clock_orders(spec, panel('clock'))
    require(raw['run'] == run and raw['orders'] == order, 'Clock session order differs from execution')
    require(all(record[k] == v for k,v in spec.items()) and record['orders'] == order and len(order) == 13 and
            record['sources'] == dict(execution=run, calls=digest(raw_file), generated=digest(OUT/'holdout'/precision/'generated.json')),
            'Clock bound to another physical arm, panel or generator')
    for key,n in [('seconds',10),('warmup_seconds',3)]:
        groups = record[key]
        require(groups == raw[key] and set(groups) == set(spec['arms']) and all(len(seq) == n and
                all(type(x) is float and math.isfinite(x) and x > 0 for x in seq) for seq in groups.values()),
                'Missing or invalid synchronized clock times')
    return record


def clock(precision):
    folder = OUT/'clock'/precision
    if (folder/'timing.json').exists():
        return verify_clock(precision)
    spec = plan('clock', precision)
    verify_generated('holdout', precision)
    rows = panel('clock')
    require(len(rows) == 13, 'Clock needs thirteen matched rows')
    orders = clock_orders(spec, rows)
    raw_file = folder/'calls.json'
    if raw_file.exists():
        _, _, run = execution('clock', precision)
        raw = read(raw_file)
        require(raw['run'] == run and raw['orders'] == orders, 'Clock session differs from resumed execution')
        samples = {k:raw[k] for k in ('seconds', 'warmup_seconds')}
    else:
        pipe, runtime = loader.pipeline(precision)
        live_runtime(spec, runtime)
        seal(folder/'execution.json', dict(**spec, runtime=runtime))
        run = digest(folder/'execution.json')
        samples = timed_calls(pipe, spec, rows, orders)
        seal(raw_file, dict(run=run, orders=orders, **samples))
    seal(folder/'timing.json', dict(**spec, **samples, orders=orders,
         scope='cached CPU conditions through synchronized RGB PIL; excludes disk IO, trace hooks and validation',
         sources=dict(execution=run, calls=digest(raw_file), generated=digest(OUT/'holdout'/precision/'generated.json'))))
    return verify_clock(precision)


def timed_calls(pipe, spec, rows, orders):
    samples = {key:{arm:[] for arm in spec['arms']} for key in ('seconds', 'warmup_seconds')}
    for row, block in zip(rows, orders, strict=True):
        conditions = cached_condition(row)
        key = 'warmup_seconds' if block['phase'] == 'warmup' else 'seconds'
        for arm in block['arms']:
            grid = spec['grids'][arm]
            torch.cuda.synchronize()
            start = perf_counter()
            image = ordinary(pipe, conditions, row['seed'], grid)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            check_scheduler(pipe, grid, image)
            samples[key][arm].append(elapsed)
    return samples


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['register','fit','holdout-native','holdout-bf16','clock-native','clock-bf16'])
    command = parser.parse_args().command
    with (OUT/'.render.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        seal(OUT/'render_implementation.json', implementation())
        if command == 'fit':
            generation('fit', 'native')
        elif command != 'register':
            stage, precision = command.split('-')
            if stage == 'clock':
                clock(precision)
            else:
                generation(stage, precision)
