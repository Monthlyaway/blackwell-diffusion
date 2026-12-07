"""Drive the reversible packed Lite QKV projection, ordinary PNGs and co-session clocks."""
import argparse
import fcntl
from pathlib import Path
import time

from flux_lite_fused_protocol import ASSETS, LOCAL, OUT, PUBLIC, ROOT, SHARED, digest, provenance, read, require, seal
from flux_lite_qkv_driver import binding as shared_binding, bound_rows, controls
import flux_lite_public_native as public

ARMS = ('separate', 'shared', 'fused')
SCHEDULE = dict(timesteps=[1000.,750.,500.,250.], sigmas=[1.,.75,.5,.25,0.])


def implementation():
    require(shared_binding() == read(SHARED / 'implementation.json') and
            all(digest(ROOT / f) == h for f,h in read(SHARED / 'protocol.json')['scripts'].items()),
            'Changed prerequisite public runner or shared graph')
    s = Path(__file__).parent
    paths = [s / ('flux_lite_fused_' + name + '.py')
             for name in ('protocol', 'layout', 'graph', 'smoke', 'driver', 'score')]
    paths += [s / 'flux_dev_packed_weight_audit.py', s / 'pixart_terminal_scale.py',
              ROOT / 'vendor/deepcompressor/deepcompressor/backend/nunchaku/utils.py']
    return dict(protocol=digest(OUT / 'protocol.json'), layout=digest(OUT / 'layout.json'),
                sources={str(p.relative_to(ROOT)):digest(p) for p in paths})


def deploy():
    from flux_lite_fused_graph import fork_pipeline
    from flux_lite_qkv_shared import fork_pipeline as fork_shared
    controls()
    original, runtime = public.load_pipeline('lite')
    shared = fork_shared(original)
    wide = fork_pipeline(original)
    runtime['noise_preflight_sha256'] = digest(SHARED / 'lite_noise.json')
    require(runtime == read(SHARED / 'smoke.json')['runtime'], 'Changed Lite native deployment identity')
    return dict(separate=original, shared=shared, fused=wide), runtime


def rotations(count):
    return [list(ARMS[i%3:] + ARMS[:i%3]) for i in range(count)]


def clock(pipes, rows, roots, runtime):
    import torch
    path = OUT / 'latency.json'
    orders = rotations(len(rows))
    design = dict(**roots, runtime=runtime, rows=[r['id'] for r in rows], orders=orders, warmups=3,
                  scope='Same session, cached BF16 embedding through 4 denoising steps, VAE and RGB PIL. '
                        'Synchronized CUDA, excluding compression, deployment setup and instrumentation.')
    require(len(rows) == 13, 'Expected 13 frozen timed prompts')
    if path.exists():
        rec = read(path)
        require(all(rec[k] == v for k,v in design.items()), 'Changed three-arm clock identity')
        return
    cold = {a:[] for a in ARMS}
    hot = {a:[] for a in ARMS}
    quality = []
    for i, (r, order) in enumerate(zip(rows, orders, strict=True)):
        for arm in order:
            controls()
            torch.cuda.synchronize()
            start = time.perf_counter()
            im = public.image(pipes[arm], r)
            torch.cuda.synchronize()
            (cold if i < 3 else hot)[arm].append(time.perf_counter() - start)
            require(public.schedule(pipes[arm]) == SCHEDULE, 'Clock used a different native schedule')
            if arm == 'fused':
                png = LOCAL / 'train/fused' / (r['filename'] + '.png')
                public.png_save(im, png)
                quality.append(public.receipt(r, png, digest(png)))
    seal(path, dict(**design, warmup_seconds=cold, seconds=hot, quality_pngs={'fused':quality}, schedule=SCHEDULE))


def render(stage, pipe, rows, roots, runtime):
    timed = read(OUT / 'latency.json')['quality_pngs']['fused'] if stage == 'train' else []
    records = []
    for i, row in enumerate(rows):
        png = LOCAL / stage / 'fused' / (row['filename'] + '.png')
        receipt = LOCAL / 'receipts' / stage / 'fused' / (row['filename'] + '.json')
        key = dict(**roots, stage=stage, arm='fused')
        if not receipt.exists():
            if i < len(timed):
                observed = public.receipt(row, png, digest(png))
                require(observed == timed[i], 'Lost measured fused quality PNG')
            else:
                public.png_save(public.image(pipe, row), png)
                require(public.schedule(pipe) == SCHEDULE, 'Wrong four-step schedule')
                observed = public.receipt(row, png, digest(png))
            seal(receipt, dict(**key, receipt=observed, schedule=SCHEDULE))
        current = public.receipt(row, png, digest(png))
        require(read(receipt) == dict(**key, receipt=current, schedule=SCHEDULE), 'Foreign physical PNG row')
        records.append(current)
        if (i+1)%16 == 0:
            print(stage, i+1, '/', len(rows), flush=True)
    require(set((LOCAL / stage / 'fused').glob('*.png')) == {ROOT / r['path'] for r in records},
            'Unexpected additional fused PNG')
    seal(OUT / stage / 'render.json', dict(**roots, stage=stage, arms={'fused':records},
                                          runtime=runtime, schedule=SCHEDULE))


def run(stage):
    require(read(OUT / 'implementation.json') == implementation(), 'Changed sealed fused implementation')
    roots = dict(protocol=digest(OUT / 'protocol.json'), implementation=digest(OUT / 'implementation.json'))
    if stage == 'smoke' and (OUT / 'smoke.json').exists():
        evidence = read(OUT / 'smoke.json')
        require(all(evidence[k] == v for k, v in roots.items()) and evidence['different_bf16_words'] == 0 and
                all(digest(OUT / 'smoke' / (k + '.png')) == v['png'] for k, v in evidence['traces'].items()),
                'Changed completed native smoke evidence')
        return
    if stage != 'smoke':
        observed = read(OUT / 'smoke.json')
        require(all(observed[k] == v for k,v in roots.items()) and observed['different_bf16_words'] == 0,
                'No authenticated all-group wide-output smoke')
        roots['smoke'] = digest(OUT / 'smoke.json')
    if stage == 'holdout':
        selection = read(OUT / 'selection.json')
        require(all(selection[k] == v for k,v in roots.items()) and selection['render'] == digest(OUT / 'train/render.json')
                and selection['latency'] == digest(OUT / 'latency.json')
                and selection['scorer'] == digest(Path(__file__).with_name('flux_lite_fused_score.py')),
                'Changed training decision')
        winner = selection['scores']['fused'] < selection['scores']['separate'] and selection['median_latency_ratio'] <= 1.05
        require(selection['winner'] == ('fused' if winner else 'separate'), 'Wrong training winner')
        if not winner:
            print('Training selected separate; holdout gate closed', flush=True)
            return
        require(read(PUBLIC / 'extraction.json')['render'] == digest(PUBLIC / 'lite/render.json'),
                'Missing independently authenticated separate Lite control')
        roots['selection'] = digest(OUT / 'selection.json')
    rows = bound_rows(stage)
    pipes, runtime = deploy()
    if stage == 'smoke':
        from flux_lite_fused_smoke import run as measure
        evidence = dict(**roots, runtime=runtime, **measure(pipes['fused'], rows[0]))
        if evidence['different_bf16_words']:
            from flux_lite_kernel import save
            save(OUT / 'smoke_mismatch.json', evidence)
            raise ValueError('Wide GEMM differs on identical input buffers, see smoke_mismatch.json')
        seal(OUT / 'smoke.json', evidence)
        return
    if stage == 'train':
        clock(pipes, rows[:13], roots, runtime)
    render(stage, pipes['fused'], rows, roots, runtime)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('seal', 'smoke', 'train', 'holdout'))
    args = parser.parse_args()
    provenance()
    public.offline()
    if args.stage == 'seal':
        seal(OUT / 'implementation.json', implementation())
    else:
        with (ASSETS / '.physical_execution.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.stage)
