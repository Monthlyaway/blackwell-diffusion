"""Select five physical PixArt NVFP4 K/V adapters by real-image clean FID200, then cross-deploy on 400 fresh rows."""
import argparse
from collections import Counter
import fcntl
import hashlib
from importlib.util import find_spec
from pathlib import Path
from uuid import uuid4

from PIL import Image
import torch

import pixart_kv_fid_search as kv
import pixart_lattice_fid_donor as donor
import pixart_lattice_fid_statistics as stats
import pixart_lattice_smoke as smoke
from pixart_rank32_atomic_lattice import ROOT, read, require, sha

OUT = ROOT/'results/pixart/rank32_lattice_direct_fid_v1'
SCRIPTS = Path(__file__).resolve().parent
COUNTS = dict(lattice=252, plain=0, ordinary_down=28, fixed=28, fp4=280, int4=0)


def freeze(path, value):
    if path.exists():
        donor.compare(value, read(path))
    else:
        kv.record(path, value, immutable=True)
    return sha(path)


def check_bindings():
    impl = read(smoke.OUT/'implementation.json')
    source = read(kv.CONFIG)
    built = read(smoke.DEFAULT_LIBRARY.parent/'build.json')
    wheel = Path(find_spec('nunchaku._C').origin)
    require(impl['protocol'] == sha(smoke.OUT/'protocol.json') and impl['library'] == sha(smoke.DEFAULT_LIBRARY)
            == built['library_sha256'] and impl['original_wheel'] == sha(wheel) == built['wheel_sha256']
            and impl['source_config'] == sha(kv.CONFIG) and impl['native_model'] == source['state_fingerprint']
            and impl['measured_native_implementation'] == donor.PINS['implementation.json']
            and all(sha(ROOT/k) == v for k,v in impl['deployment_source'].items())
            and impl['runtime'] == source['runtime_sha256']
            and all(sha(ROOT/'src/blackwell_quant'/k) == v for k,v in impl['runtime'].items()),
            'Different fused kernel, ordinary wheel or deployed PixArt implementation')
    files = [SCRIPTS/name for name in ('pixart_lattice_direct_fid.py','pixart_lattice_fid_panels.py',
             'pixart_lattice_fid_arms.py','pixart_lattice_fid_donor.py','pixart_lattice_fid_statistics.py',
             'pixart_rank32_atomic_lattice.py','search_gains.py')]
    files += [ROOT/'scripts'/name for name in ('atomic_metadata.py','run_experiments.py','benchmark_frozen_runs.py')]
    return dict(sources={str(p.relative_to(ROOT)):sha(p) for p in files}, smoke_protocol_sha256=impl['protocol'],
                smoke_implementation_sha256=sha(smoke.OUT/'implementation.json'), library_sha256=impl['library'],
                wheel_sha256=impl['original_wheel'])


def prepare():
    import pixart_lattice_fid_arms as adapters
    import pixart_lattice_fid_panels as panels
    prospective = ['donor.json','weights.json','protocol.json','implementation.json']
    if any((OUT/k).exists() for k in ['search','confirm','selection.json','confirmation.json']):
        require(all((OUT/k).is_file() for k in prospective), 'Prospective registration must predate image generation')
    binding = check_bindings()
    search, reference, evidence = donor.certify()
    banks, weights = adapters.prepare()
    require(weights['signatures']['release'] == evidence['original_selection']['physical_sha256'], 'Different K/V candidates')
    confirm, panel = panels.prepare()
    labels = kv.groups(confirm)
    require(len(confirm) == len({r['seed'] for r in confirm}) == len({r['id'] for r in confirm}) == 400
            and sha(ROOT/panel['manifest']) == panel['manifest_sha256'] and kv.objhash(labels.tolist()) == panel['groups_sha256']
            and all(sorted(Counter(r['category'] for r,g in zip(confirm,labels,strict=True) if g == i).values()) == [4]*10
                    for i in range(10)), 'Invalid confirmation panel or delete groups')
    protocol = dict(model='PixArt-Σ', checkpoint=evidence['state_fingerprint'], settings=evidence['settings'], scorer=evidence['scorer'],
        arithmetic=dict(release='Original Nunchaku native NVFP4 kernel for all 280 projections.',
            hybrid='252 binary-gauged lattice native reductions and 28 attn2.to_out.0 fixed K-order rank-downs. '
                   'Every projection retains its native NVFP4 main GEMM. All 56 text K/V UP sites are in the lattice group.'),
        candidates=[dict(name=k,key_gain=v[0],value_gain=v[1]) for k,v in kv.POINTS.items()],
        weights='Use the archived masked K/V calibration. Apply gains to logical original-basis UP, cast to BF16, '
                'pack the result and only then transform once to the frozen reciprocal gauge. Per-layer words in weights.json.',
        donor_sha256=freeze(OUT/'donor.json',evidence), weights_sha256=freeze(OUT/'weights.json',weights),
        search=dict(n=200, donor_manifest=str((kv.OUT/'search200.json').relative_to(ROOT)),
                    manifest_sha256=evidence['search_manifest_sha256'], references_sha256=evidence['references_sha256'],
                    common_reference_feature_sha256=evidence['original_selection']['feature_sha256']['reference'],
                    objective='Minimum clean Inception-2048 plug-in FID against the archived real feature bank. '
                              'The same matched MJHQ input rows, seeds, generation settings, scorer and historical '
                              'five-point tie order apply to both backends. One ordinary winner is already sealed.',
                    historical_winner=evidence['original_selection']['winner'], new_hybrid_images=1000),
        confirm=panel, design='Evaluate SVD32, ordinary-FID200 winner and hybrid-FID200 winner under each backend. '
               'Deduplicate a physically identical selection only within a backend. Deduplicate neither across backends nor across panels.',
        primary='FID400[hybrid backend, hybrid-selected weights] minus FID400[release backend, untouched SVD32].',
        secondary='Within each backend, hybrid-selected minus release-selected, their interaction, and hybrid minus '
                  'release at fixed candidate. One feature bank for all 400 references. Lower FID is better.',
        intervals='Ten category-balanced paired prompt deletions. Shared omission across arms and references. '
                  'SE=sqrt(9/10*sum((delete-mean(delete))^2)). Approximate unadjusted two-sided t(9), fixed seeds.',
        latency='Cached conditioning; synchronized denoiser plus VAE/PIL at 1024 and batch 1. Shared three warmup and '
                'ten timed prompt/seed rows, randomized interleaving, weight switches and disk writes outside timer.',
        prerequisite='Verify both smoke executions, tile/counter evidence, 8/8 hybrid pixel matches, latency ratio <=1.05.',
        scope='One full pipeline per process. Each prompt is generated across all physical arms in one process. '
              'No final5000 allocation or promotion, and no change to the original calibration or candidate grid.')
    binding['protocol_sha256'] = freeze(OUT/'protocol.json',protocol)
    implementation = freeze(OUT/'implementation.json',binding)
    return dict(search=search, confirm=confirm, ref=reference, donor=evidence, weights=weights, banks=banks,
                protocol=protocol, implementation=implementation)


def smoke_gate():
    """Read and verify the producer's raw receipts without writing into the smoke study."""
    completed = smoke.OUT/'completion.json'
    if not completed.is_file():
        raise RuntimeError('Smoke gate pending; no hybrid FID images authorized')
    result = read(completed)
    require(result['status']=='measured' and result['run']==sha(smoke.OUT/'implementation.json') and
            result['protocol_sha256']==sha(smoke.OUT/'protocol.json') and result['new_fid_images']==0 and
            (result['paired_image_count'],result['layers'],result['snapped'],result['fixed'])==(8,280,252,28),
            'Wrong prerequisite smoke experiment')
    if result['advance'] is not True:
        raise RuntimeError('Smoke gate closed; no hybrid FID images authorized')
    spec = read(smoke.OUT/'protocol.json')
    proofs = []
    by_id = {r['id']:r for r in read(ROOT/'artifacts/data/calibration.json')}
    for s in ('a','b'):
        p = smoke.OUT/(s+'.json')
        require(sha(p) == result['session_sha256'][s], 'Changed smoke session receipt')
        proof = read(p)
        require(proof['run']==result['run'] and proof['stage']==s and len(proof['images'])==8
                and (proof['layout']['total'],proof['layout']['snapped'],proof['layout']['fixed'])==(280,252,28),
                'Wrong smoke deployment')
        folder = smoke.OUT/'attempts'/proof['attempt']
        for i,(row,key) in enumerate(zip(proof['images'],spec['calibration_confirm_ids'],strict=True)):
            original = by_id[key]
            order = list(smoke.MODES[i%3:]+smoke.MODES[:i%3])
            require(row['id']==key and row['seed']==original['seed'] and set(row['pngs'])==set(smoke.MODES)
                    and row['order']==(order if s=='a' else order[::-1]), 'Unmatched smoke prompt, seed or order')
            for arm,receipt in row['pngs'].items():
                png = ROOT/receipt['file']
                require(png==folder/(original['filename']+'-'+arm+'.png') and sha(png)==receipt['sha256'], 'Changed smoke PNG')
                with Image.open(png) as im:
                    require(im.mode=='RGB' and im.size==(1024,1024) and hashlib.sha256(im.tobytes()).hexdigest()==receipt['rgb'],
                            'Changed smoke pixels')
        proofs.append(proof)
    a,b = proofs
    require(a['attempt']!=b['attempt'] and a['process']!=b['process'], 'Smoke repeats must be separate processes')
    first = smoke.OUT/'attempts'/a['attempt']
    raw = read(first/'trace_events.json')
    trace = smoke.kernel_counts([k for k,n in raw.items() for _ in range(n)])
    require(sha(first/'trace_events.json')==a['trace_sha256'] and a['trace']==trace and
            trace['counts']==result['kernel_counts']==COUNTS and set(a['tiles'])==set(spec['probes']), 'Changed smoke kernel route')
    for k,v in a['tiles'].items():
        require(read(first/'tiles'/(k+'.json'))==v and v['repeats']==8 and v['partial_words']>0 and
                v['plain_relative_l2']<=1e-5 and len(v['exact_hidden_sha256'])==64, 'Changed native integer-oracle proof')
    clock = ROOT/b['timing']['file']
    require(clock==smoke.OUT/'attempts'/b['attempt']/'latency.json' and sha(clock)==b['timing']['sha256']==result['timing_sha256'],
            'Changed smoke clock')
    timed = [by_id[k] for k in spec['timing_ids']]
    timing = read(clock)
    kv.validate_timing(timing,list(smoke.MODES),timed,result['run'],kv.timing_order(timed,list(smoke.MODES)))
    medians = timing['median_seconds']
    matches = {m:sum(x['pngs'][m]['rgb']==y['pngs'][m]['rgb'] for x,y in zip(a['images'],b['images'],strict=True)) for m in smoke.MODES}
    require(matches==result['cross_process_pixel_matches'] and matches['hybrid']==8 and medians==result['median_seconds'] and
            medians['hybrid']/medians['release']==result['hybrid_release_ratio']<=1.05, 'Unmet repeatability or speed gate')
    return sha(completed)


def accelerator():
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 5090' and torch.cuda.get_device_capability()==(12,0),
            'This experiment requires the registered RTX 5090')
    kv.exclusive()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True


def conditioning(ctx, create=False):
    if create:
        kv.encode_manifest('pixart',ctx['search']+ctx['confirm'],encoder_override=str(kv.T5))
    result = dict(search=donor.embeddings(ctx['search']), confirm=donor.embeddings(ctx['confirm']),
                  encoder_sha256=kv.embedding_provenance('pixart')['sha256'])
    require(result['search']==ctx['donor']['embeddings_sha256'], 'Different historical search conditioning')
    path = OUT/'conditioning.json'
    if create:
        freeze(path,result)
    else:
        require(path.exists() and result==read(path), 'Incomplete or changed registered conditioning')
    return sha(path)


def execution(ctx, stage, gate, cached, choices, selected=None):
    identity = dict(stage=stage, implementation_sha256=ctx['implementation'], smoke_completion_sha256=gate,
                    conditioning_sha256=cached, choices=choices, gpu='NVIDIA GeForce RTX 5090', sm=120,
                    tf32=dict(matmul=False,cudnn=True), manifest_sha256=ctx['protocol'][stage]['manifest_sha256'],
                    weights_sha256=ctx['protocol']['weights_sha256'], selection_sha256=selected)
    return identity


def validate_session(session, run, choices, weights):
    layout = session['validation']
    engine = layout['engine']
    require(session['run']==run and session['choices']==choices and set(session['process'])=={'boot','pid','start_ticks'}
            and layout['single_pipeline'] is True and set(layout['arms'])==set(choices)
            and (engine['total'],engine['snapped'],engine['fixed'])==(280,252,28)
            and engine['gauge_manifest_sha256']==weights['gauge_sha256'] and engine['layout']['analytic_offsets_equal_empirical'],
            'Wrong PixArt quality or timing session')
    for label,(backend,arm) in choices.items():
        require(layout['arms'][label]==dict(backend=backend,candidate=arm,up_sha256=weights['signatures'][backend][arm],
                layer_sha256=weights['layer_sha256'][backend][arm]), 'Changed live physical K/V readback at '+label)


def new_session(folder, deployment, run, choices, weights):
    data = dict(run=run,process=smoke.identity(), choices=choices, validation=deployment.validation)
    validate_session(data,run,choices,weights)
    token = kv.objhash(data)
    freeze(folder/'sessions'/(token+'.json'),data)
    return token


def check_token(folder, token, run, choices, weights, seen):
    require(isinstance(token,str) and len(token)==64 and set(token)<=set('0123456789abcdef'), 'Invalid session identifier')
    if token not in seen:
        saved = read(folder/'sessions'/(token+'.json'))
        require(kv.objhash(saved)==token, 'Session content hash changed')
        validate_session(saved,run,choices,weights)
        seen.add(token)


def render_rows(folder, rows, choices, run, weights, deployment=None, token=None):
    """Commit a single interleaved process receipt after every arm has produced its lossless PNG."""
    order = kv.orders(rows, list(choices), 'masked-kv/'+folder.name)
    seen, tokens = set(), []
    for i,row in enumerate(rows):
        labels = order[row['id']]
        stamp = dict(run=run,id=row['id'],seed=row['seed'],order=labels)
        receipt = folder/'rows'/(row['filename']+'.json')
        paths = {a:folder/'images'/a/(row['filename']+'.png') for a in labels}
        if receipt.is_file():
            prev = read(receipt)
            require(all(prev.get(k)==v for k,v in stamp.items()) and set(prev['images'])==set(paths), 'Different row identity')
            check_token(folder,prev['session'],run,choices,weights,seen)
            if all(p.is_file() and sha(p)==prev['images'][a] for a,p in paths.items()):
                tokens.append(prev['session'])
                continue
        require(deployment is not None and token is not None, 'Missing or corrupt sealed interleaved row')
        check_token(folder,token,run,choices,weights,seen)
        hashes = {}
        for a,p in paths.items():
            deployment.activate(a)
            im = deployment.image(a,row)
            require(im.mode=='RGB' and im.size==(1024,1024), 'Expected full-resolution RGB')
            p.parent.mkdir(parents=True,exist_ok=True)
            kv.atomic_save_png(im,p)
            hashes[a] = sha(p)
        kv.record(receipt,dict(**stamp,session=token,images=hashes))
        tokens.append(token)
        if (i+1)%25==0:
            print(folder.name,i+1,'/',len(rows),flush=True)
    return dict(session_sha256=sorted(set(tokens)), ordered_row_sessions_sha256=kv.objhash(tokens))


def measured(ctx, folder, rows, choices, run, deployment=None):
    weights = ctx['weights']
    token = new_session(folder,deployment,run,choices,weights) if deployment is not None else None
    quality = render_rows(folder,rows,choices,run,weights,deployment,token)
    # All rows already have atomic single-process receipts. Block accidental repair through
    # the legacy helper between our receipt check and feature extraction.
    class NoRegeneration:
        def activate(self, arm):
            raise RuntimeError('Paired row changed during scoring')
    banks, report = kv.measure(folder,rows,list(choices),run,ctx['protocol']['scorer'],
                               None if deployment is None else NoRegeneration())
    return banks, dict(**report, **quality), token


def clock(ctx, folder, rows, choices, run, deployment=None, token=None):
    record = folder/'timing.json'
    if not record.is_file():
        require(deployment is not None and token is not None, 'Missing held-out timing block')
        attempt = uuid4().hex
        directory = folder/'clocks'/attempt
        times = kv.benchmark(directory,deployment,rows,list(choices),run)
        freeze(record,dict(run=run,session=token,attempt=attempt,latency_sha256=sha(directory/'latency.json'),median_seconds=times))
    data = read(record)
    check_token(folder,data['session'],run,choices,ctx['weights'],set())
    require(data['run']==run and len(data['attempt'])==32 and set(data['attempt'])<=set('0123456789abcdef'), 'Wrong timing block')
    path = folder/'clocks'/data['attempt']/'latency.json'
    require(sha(path)==data['latency_sha256'], 'Changed raw matched timings')
    raw = read(path)
    kv.validate_timing(raw,list(choices),rows,run,kv.timing_order(rows,list(choices)))
    require(data['median_seconds']==raw['median_seconds'], 'Wrong timing medians')
    return data['median_seconds'], sha(record)


def stage_data(ctx, stage, gate, cached, choices, *, selected=None, generate=False):
    folder = OUT/stage
    runpath = folder/'execution.json'
    ident = execution(ctx,stage,gate,cached,choices,selected)
    if generate:
        run = freeze(runpath,ident)
    else:
        require(runpath.is_file() and read(runpath)==ident, 'Unmatched or missing '+stage+' execution')
        run = sha(runpath)
    from pixart_lattice_fid_arms import Deployment
    deployment = Deployment(ctx['banks'],choices) if generate else None
    try:
        rows = ctx[stage]
        banks,report,token = measured(ctx,folder,rows,choices,run,deployment)
        timing = clock(ctx,folder,rows,choices,run,deployment,token) if stage=='confirm' else None
        return banks,report,timing
    finally:
        if deployment is not None:
            deployment.restore()


def search_winner(ctx, gate, cached, generate=False):
    choices = {a:['hybrid',a] for a in kv.POINTS}
    banks,report,_ = stage_data(ctx,'search',gate,cached,choices,generate=generate)
    common = ctx['ref']
    raw_scores = report['scores']
    report['scores'] = {a:kv.fid_terms(banks[a],common) for a in choices}
    require(report['order_sha256']==ctx['donor']['original_selection']['order_sha256'], 'Hybrid search changed arm order')
    report.update(new_extraction_scores=raw_scores, selection_reference_feature_sha256=ctx['protocol']['search']['common_reference_feature_sha256'],
                  search_real_feature_max_abs_diff=float(abs(banks['reference']-common).max()))
    selection = kv.choice(report,ctx['weights']['aliases'],ctx['weights']['signatures']['hybrid'])
    selection.update(original_basis_sha256=ctx['weights']['signatures']['release'],
                     donor_selection_sha256=donor.PINS['selection.json'])
    path = OUT/'selection.json'
    if generate:
        freeze(path,selection)
    else:
        donor.compare(selection,read(path))
    return read(path)


def confirm(ctx, gate, cached, selection, generate=False):
    historical = ctx['donor']['original_selection']['winner']
    roles,choices = stats.factorial(historical,selection['winner'])
    digest = sha(OUT/'selection.json')
    banks,report,timing = stage_data(ctx,'confirm',gate,cached,choices,selected=digest,generate=generate)
    times,timing_signature = timing
    baseline = times[roles['release']['baseline']]
    proposed = times[roles['hybrid']['hybrid_selected']]
    report.update(**stats.heldout(banks,roles,kv.groups(ctx['confirm'])), roles=roles, choices=choices,
                  selection_sha256=digest, release_winner=historical, hybrid_winner=selection['winner'],
                  winners_identical=historical==selection['winner'], original_physical_sha256=ctx['weights']['signatures']['release'],
                  common_reference_feature_sha256=report['feature_sha256']['reference'], groups_sha256=ctx['protocol']['confirm']['groups_sha256'],
                  median_seconds=times, timing_sha256=timing_signature, hybrid_selected_over_release_baseline_seconds=proposed/baseline,
                  release_baseline_over_hybrid_selected_speedup=baseline/proposed)
    path = OUT/'confirmation.json'
    if generate:
        freeze(path,report)
    else:
        donor.compare(report,read(path))
    completion = dict(status='measured', n=400, run=report['run'], search_selection_sha256=digest,
                      confirmation_sha256=sha(path), timing_sha256=timing_signature,
                      unique_confirm_arms=len(choices), new_search_images=1000, new_confirm_images=400*len(choices),
                      final5000_images=0, smoke_sha256=gate, implementation_sha256=ctx['implementation'])
    if generate:
        freeze(OUT/'completion.json',completion)
    else:
        donor.compare(completion,read(OUT/'completion.json'))
        freeze(OUT/'verified.json',dict(status='verified', completion_sha256=sha(OUT/'completion.json'),
               implementation_sha256=ctx['implementation'], ordered_receipts_sha256=report['ordered_receipts_sha256'],
               search_feature_sha256=selection['feature_sha256'], confirm_feature_sha256=report['feature_sha256']))


def execute(stage):
    if stage=='prepare':
        ctx = prepare()
        print('FID200/FID400 registered',ctx['implementation'],flush=True)
        return
    gate = smoke_gate()
    if stage=='gate':
        print('Verified smoke advance',gate,flush=True)
        return
    ctx = prepare()
    new_search = stage=='search' and not (OUT/'selection.json').exists()
    new_confirm = stage=='confirm' and not (OUT/'completion.json').exists()
    if new_search:
        accelerator()
    cached = conditioning(ctx,create=new_search)
    selection = search_winner(ctx,gate,cached,generate=new_search)
    print('Hybrid FID200', {a:v['fid'] for a,v in selection['scores'].items()}, 'winner', selection['winner'],flush=True)
    if stage in ('confirm','verify'):
        if new_confirm:
            accelerator()
        confirm(ctx,gate,cached,selection,generate=new_confirm)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','gate','search','confirm','verify'))
    stage = parser.parse_args().stage
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.driver.lock').open('ab') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(stage)
