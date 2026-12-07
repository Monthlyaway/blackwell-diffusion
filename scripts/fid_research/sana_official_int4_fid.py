"""Matched SVDQuant SANA INT4 FID400 comparator on the original Blackwell wheel."""
import argparse
from collections import Counter
import fcntl
import hashlib
from importlib.metadata import distribution
from pathlib import Path
import subprocess
import sys

import numpy as np
from safetensors import safe_open
import torch

from atomic_metadata import atomic_write_text
from pixart_scope_baselines400 import timing_order
from sana_depth_confirm import verify_numbers
import sana_official_int4_audit as audit
import sana_public_nvfp4_eval as stock

release, study, masked = audit.release, stock.study, stock.joint.masked
ROOT, OUT, EXACT = stock.ROOT, audit.OUT, stock.OUT.parent/'exact_bias_fid_v1'
read, freeze, digest, require = stock.read, stock.freeze, stock.digest, stock.require
INT4, HALF = 'official_int4', 'exact_half'
ARMS = [INT4, stock.PUBLIC, HALF]
TIMED = ARMS[:2]
BIND = ('gpu', 'references_sha256', 'embeddings_sha256')


def verified_completion(folder, stamp):
    path = folder/'completion.json'
    sha = digest(path)
    require((folder/stamp).read_text() == f'{sha}  {path.relative_to(ROOT)}\n', 'Invalid completion stamp '+str(folder))
    report = read(path)
    require(report['n']==400 and report['status']=='measured' and
            report['confirmation_sha256']==digest(folder/'confirmation.json'), 'Wrong completed development FID')
    return sha


def prepare():
    manifest = stock.scope.PARENT/'confirm400.json'
    rows, spec = read(manifest), read(stock.OUT/'protocol.json')
    pub, ex = read(stock.OUT/'confirmation.json'), read(EXACT/'confirmation.json')
    pub_run, ex_run = read(stock.OUT/'execution.json'), read(EXACT/'confirm400/execution.json')
    design = read(EXACT/'design.json')
    group_sha = study.objhash(study.groups(rows).tolist())
    completed = {stock.PUBLIC: verified_completion(stock.OUT, 'verified.sha256'),
                 HALF: verified_completion(EXACT, 'completion.verified.sha256')}
    require(stock.PUBLIC in pub['physical'] and ex['selected']=='half' and
            ex['binding_sha256']==digest(EXACT/'binding.json')==ex_run['binding_sha256'] and
            ex['selection_sha256']==digest(EXACT/'selection.json')==ex_run['selection_sha256'] and
            ex['physical']['half']==ex_run['physical']['half'] and ex['stock_completion_sha256']==completed[stock.PUBLIC] and
            pub['run']==digest(stock.OUT/'execution.json') and ex['ordinary']['run']==digest(EXACT/'confirm400/execution.json') and
            pub_run['protocol_sha256']==digest(stock.OUT/'protocol.json')==design['stock_protocol_sha256'] and
            design['stock_execution_sha256']==pub['run'] and pub_run['wheel_files']==stock.wheel_sources() and
            pub['group_assignments_sha256']==ex['group_assignments_sha256']==group_sha and
            set(ex_run['arms'])=={'half','zero'}, 'Mismatch between the two completed donor studies')
    require(len(rows)==400 and len({r['id'] for r in rows})==len({r['filename'] for r in rows})==400 and
            sorted(Counter(r['category'] for r in rows).values())==[40]*10 and
            spec['manifest_sha256']==design['manifest_sha256']['confirm']==digest(manifest) and
            spec['ordered_rows_sha256']==study.objhash(rows)==ex_run['ordered_rows_sha256']==pub_run['ordered_rows_sha256'] and
            spec['settings']==design['settings']==dict(resolution=1024,steps=20,guidance=4.5,batch_size=1) and
            spec['scorer']==ex_run['scorer']==design['scorer']==study.policy() and
            spec['gen_tf32']==design['gen_tf32']==dict(matmul=False,cudnn=True), 'Different samples, settings or Clean-FID')
    binding = {k: spec[k] for k in BIND}
    require(binding==design['binding']['confirm']=={k:ex_run[k] for k in BIND}=={k:pub_run[k] for k in BIND} and
            binding['references_sha256']==study.objhash([digest(Path(r['reference_image'])) for r in rows]) and
            binding['embeddings_sha256']==masked.embedding_hash(rows), 'Different JPEGs, GPU or cached text')
    impl = read(stock.scope.PARENT/'fid_implementation.json')
    for name, sha in impl['model_files_sha256'].items():
        require(digest(stock.model_path('sana')/name)==sha, 'Changed pipeline component '+name)
    evidence = read(OUT/'audit.json')
    for source, sha in evidence['source'].items():
        require(digest(Path(__file__).with_name(source))==sha, 'Changed CPU audit '+source)
    for name in release.FILES:
        release.verify(release.DIRECTORY/name, name)
    require(evidence['wheel']['extension_sha256']==digest(audit.wheel()) and
            evidence['weights']['files'][release.WEIGHT]['sha256']==release.FILES[release.WEIGHT][1] and
            stock.release_identity()==spec['physical'][stock.PUBLIC]==pub['physical'][stock.PUBLIC],
            'Changed physical release or stock wheel')
    sources = [Path(__file__), Path(stock.__file__), Path(study.__file__), Path(stock.scope.__file__),
               Path(stock.joint.shared.__file__), Path(masked.__file__), ROOT/'src/blackwell_quant/runtime.py',
               ROOT/'scripts/search_fid_features.py', Path(__file__).with_name('pixart_kv_fid_search.py'),
               Path(__file__).with_name('pixart_scope_baselines400.py'), Path(__file__).with_name('sana_depth_confirm.py')]
    physical = {INT4:release.FILES[release.WEIGHT][1], stock.PUBLIC:pub['physical'][stock.PUBLIC], HALF:ex['physical']['half']}
    protocol = dict(model='SANA-1.6B', arms=ARMS, n=400, physical=physical, repo=release.REPO, revision=release.REV,
        audit_sha256=digest(OUT/'audit.json'), source_sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in sources},
        wheel_files=pub_run['wheel_files'], model_components=impl['model_files_sha256'], panel=str(manifest.relative_to(ROOT)),
        manifest_sha256=digest(manifest), ordered_rows_sha256=study.objhash(rows), group_assignments_sha256=group_sha,
        settings=spec['settings'], gen_tf32=spec['gen_tf32'], scorer=spec['scorer'], binding=binding, donor_completion_sha256=completed,
        donor_run={stock.PUBLIC:pub['run'], HALF:ex['ordinary']['run']},
        donor_features={stock.PUBLIC:pub['ordinary']['feature_sha256'], HALF:ex['ordinary']['feature_sha256']},
        donor_historical_latency_sha256={stock.PUBLIC:pub['latency_sha256'], HALF:ex['rebuilt_timing']['sha256']},
        smoke='One 20-step CFG trajectory on the first registered row. Profile the first native block call for 120 INT4 GEMMs including 20 LiteLA projections and zero FP4 GEMMs. Require finite BF16 hidden states and predictions and nonconstant RGB.',
        quality='Original NVIDIA-licensed Nunchaku SVDQuant INT4 single file. Measure 400 new ordinary images after successful smoke. Reuse completed public NVFP4 and exact-half banks with identical real features.',
        method='Whole-checkpoint comparison across different FP4/INT4 quantizer, scales, smoothing, and runtime kernels. All retained inputs and gain choices come from published files or verified completed studies.',
        comparison='Primary public NVFP4 minus official INT4 FID. Secondary exact-half minus official INT4 and exact-half minus public NVFP4. Ten paired category-balanced delete-groups with t(9) sensitivity intervals. Previously evaluated development cohort.',
        timing='Original-wheel INT4 and public NVFP4 share a shuffled interleaved session, three warmups then ten synchronous 1024-pixel calls per arm on identical cached prompts. The exact-half clock comes from its separate verified rebuilt-wheel session. Loading, arm switches and saving PNG excluded.',
        timed_arms=TIMED, timing_order=timing_order(rows,TIMED))
    require((OUT/'protocol.json').exists() or not any((OUT/k).exists() for k in ('smoke.json','ordinary','confirmation.json')),
            'Cannot register a protocol after observations')
    freeze(OUT/'protocol.json', protocol)
    return rows, protocol


def donor_banks(rows, plan):
    banks, real = {}, None
    for label, root, folder, names, arm in [
        (stock.PUBLIC, stock.OUT, stock.OUT/'ordinary', [stock.PUBLIC], stock.PUBLIC),
        (HALF, EXACT, EXACT/'confirm400', ['zero','half'], 'half')]:
        prior = read(root/'confirmation.json')
        values, ordinary = study.measure(folder, rows, names, plan['donor_run'][label], plan['scorer'])
        require(masked.same_report(prior['ordinary'],ordinary) and ordinary['feature_sha256']==plan['donor_features'][label],
                'Different ordinary image receipts or feature arrays for '+label)
        verify_numbers(prior['scores'][arm],ordinary['scores'][arm])
        if real is None:
            real = values['reference']
        else:
            require(np.array_equal(real,values['reference']), 'Donors have different realized reference features')
        banks[label] = values[arm]
    path = EXACT/'confirm400/latency.json'
    require(digest(path)==plan['donor_historical_latency_sha256'][HALF], 'Rebuilt historical clock changed')
    historical = study.benchmark(path.parent, None, rows, ['zero','half'], plan['donor_run'][HALF])['half']
    require(historical==read(EXACT/'confirmation.json')['rebuilt_timing']['median_seconds']['half'],
            'Rebuilt timing disagrees with historical confirmation')
    return banks, real, historical


def load_official():
    import nunchaku._C as ext
    from nunchaku.models.transformers import transformer_sana as wrapper
    require(Path(ext.__file__).resolve()==audit.wheel() and
            Path(wrapper.__file__).resolve()==Path(distribution('nunchaku').locate_file('nunchaku/models/transformers/transformer_sana.py')).resolve(),
            'Wrong active extension or wrapper')
    path = release.DIRECTORY/release.WEIGHT
    transformer = wrapper.NunchakuSanaTransformer2DModel.from_pretrained(
        str(path), precision='int4', torch_dtype=torch.bfloat16, device='cuda', pag_layers=[], local_files_only=True)
    pipe = stock.pipeline_class('sana').from_pretrained(stock.model_path('sana'), transformer=transformer,
        text_encoder=None, tokenizer=None, variant='bf16', torch_dtype=torch.bfloat16, local_files_only=True).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    require(len(transformer.transformer_blocks)==1 and isinstance(transformer.transformer_blocks[0],wrapper.NunchakuSanaTransformerBlocks)
            and transformer.config.num_layers==20 and transformer.config.mlp_ratio==2.5 and
            transformer.dtype==transformer.transformer_blocks[0].dtype==pipe.vae.dtype==torch.bfloat16 and
            type(pipe.scheduler).__name__=='DPMSolverMultistepScheduler', 'Wrong official transformer, VAE or scheduler')
    expected = read(OUT/'audit.json')['weights']['outer']
    with safe_open(path,framework='pt',device='cpu') as original:
        resident = {k:v for k,v in transformer.named_parameters() if not k.startswith('transformer_blocks.')}
        require(set(resident)==set(expected) and all(v.dtype==torch.bfloat16 and torch.equal(v.detach().cpu(), original.get_tensor(k).bfloat16())
                for k,v in resident.items()), 'Loader changed retained SANA parameters')
    transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    return pipe


class Deployment:
    def __init__(self):
        self.pipes = {INT4:load_official()}
        self.current = None

    def activate(self, arm):
        require(arm in self.pipes,'Missing official or public stock runtime')
        self.current = arm

    def image(self, arm, row):
        require(arm==self.current,'Mismatched active pipeline')
        return study.generate_one(self.pipes[arm],'sana',row,1024,20)


def kernel_summary(names):
    native = Counter(n for n in names if 'gemm_w4a4_kernel' in n)
    litela = sum(v for k,v in native.items() if 'EpilogueLiteLA' in k)
    fp4 = sum('gemm_w4a4_fp4_kernel' in n for n in names)
    require((sum(native.values()),litela,fp4)==(120,20,0),
            f'Unexpected INT4/LiteLA/FP4 GEMM counts {(sum(native.values()),litela,fp4)}')
    return dict(int4_gemm_launches=sum(native.values()),int4_litela_launches=litela,fp4_gemm_launches=fp4,
                int4_kernel_counts=dict(sorted(native.items())))


def smoke_worker(row, run):
    from torch.profiler import profile, ProfilerActivity
    pipe = load_official()
    block = pipe.transformer.transformer_blocks[0]
    item = torch.load(ROOT/'artifacts/embeddings/sana'/(study.encoder_cache_key(row)+'.pt'), map_location='cpu', weights_only=True)['kwargs']
    mask = torch.cat([item['negative_prompt_attention_mask'],item['prompt_attention_mask']]).bool()
    text = torch.cat([item['negative_prompt_embeds'],item['prompt_embeds']])
    require(mask.shape==(2,300) and text.shape==(2,300,2304) and not torch.equal(text[0],text[1]),'Missing both CFG branches')
    trajectory, predictions, kernels = [], [], {}
    profiler = profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA])

    def conditioning(_, args, kwargs):
        require(torch.equal(args[0][0],args[0][1]) and torch.equal(kwargs['encoder_hidden_states'].cpu(),text)
                and torch.equal(kwargs['encoder_attention_mask'].cpu().bool(),mask), 'Wrong cached CFG inputs')

    def enter(_, args):
        x, _, cond, padded_mask, time, height, width = args
        require(x.shape==(2,1024,2240) and (height,width)==(32,32) and x.dtype==cond.dtype==torch.bfloat16
                and cond.shape==(2,300,2240) and torch.equal((padded_mask[:,0]>-9000).cpu(),mask)
                and all(value.isfinite().all().item() for value in (x,cond,time)), 'Malformed native input')
        if not trajectory:
            profiler.start()

    def leave(_, args, output):
        if not trajectory:
            torch.cuda.synchronize()
            profiler.stop()
            names = [e.name for e in profiler.events() if e.device_type==torch.autograd.DeviceType.CUDA]
            kernels.update(kernel_summary(names))
        require(output.shape==args[0].shape and output.dtype==torch.bfloat16 and output.isfinite().all().item(), 'Malformed native trajectory')
        trajectory.append(float(output.float().abs().amax()))

    def predict(_, args, output):
        value = output[0]
        require(value.shape==(2,32,32,32) and value.isfinite().all().item(), 'Malformed CFG prediction')
        predictions.append(float(value.float().abs().amax()))

    handles = [pipe.transformer.register_forward_pre_hook(conditioning,with_kwargs=True), block.register_forward_pre_hook(enter),
               block.register_forward_hook(leave), pipe.transformer.register_forward_hook(predict)]
    try:
        image = study.generate_one(pipe,'sana',row,1024,20)
    finally:
        for handle in handles:
            handle.remove()
    pixels = np.asarray(image)
    require(pixels.shape==(1024,1024,3) and pixels.dtype==np.uint8 and image.mode=='RGB'
            and (np.ptp(pixels,axis=(0,1))>0).all() and len(trajectory)==len(predictions)==20,'Incomplete trajectory or RGB')
    freeze(OUT/'smoke.json',dict(status='passed', run=run, id=row['id'], seed=row['seed'], calls=20,
        cfg_active_tokens=mask.sum(1).tolist(), trajectory_absmax=trajectory, prediction_absmax=predictions,
        rgb_min=pixels.min((0,1)).tolist(), rgb_max=pixels.max((0,1)).tolist(),
        raw_rgb_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(), **kernels))


def smoke_digest(row, run):
    proof = read(OUT/'smoke.json')
    require((proof['status'],proof['run'],proof['id'],proof['seed'],proof['calls'])==('passed',run,row['id'],row['seed'],20)
            and all(len(proof[k])==20 and np.isfinite(proof[k]).all() for k in ('trajectory_absmax','prediction_absmax'))
            and len(proof['cfg_active_tokens'])==2 and all(0<n<=300 for n in proof['cfg_active_tokens'])
            and len(proof['rgb_min'])==len(proof['rgb_max'])==3
            and all(0<=lo<hi<=255 for lo,hi in zip(proof['rgb_min'],proof['rgb_max'],strict=True)),
            'Missing 20-step native INT4 smoke')
    counts = proof['int4_kernel_counts']
    names = [kernel for kernel,n in counts.items() for _ in range(n)]
    require(all(proof[k]==v for k,v in kernel_summary(names).items()), 'Wrong smoke launch receipt')
    return digest(OUT/'smoke.json')


def smoke(row, run):
    if not (OUT/'smoke.json').exists():
        log = OUT/'smoke.log'
        with log.open('wb') as stream:
            child = subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'_smoke_worker'],
                                   stdout=stream, stderr=subprocess.STDOUT)
        if child.returncode:
            stock.record(OUT/'smoke_failure.json',dict(status='failed', run=run, returncode=child.returncode,
                log_sha256=digest(log), tail=log.read_text(errors='replace').splitlines()[-40:]))
            raise RuntimeError(f'Official checkpoint smoke exited {child.returncode}. See {log}')
    return smoke_digest(row,run)


def report_match(result, prior):
    require(set(result)==set(prior) and masked.same_report(prior['ordinary'],result['ordinary']), 'Changed ordinary measurements')
    for key in ('scores','deleted_fids'):
        verify_numbers(result[key],prior[key])
    require(set(result['contrasts'])==set(prior['contrasts']), 'Changed paired tests')
    for name,contrast in result['contrasts'].items():
        saved = prior['contrasts'][name]
        require((contrast['candidate'],contrast['control'])==(saved['candidate'],saved['control']), 'Reversed contrast')
        verify_numbers({k:v for k,v in contrast.items() if k not in ('candidate','control')},
                       {k:v for k,v in saved.items() if k not in ('candidate','control')})
    require(all(prior[k]==v for k,v in result.items() if k not in ('ordinary','scores','deleted_fids','contrasts')),
            'Different hardware, timing or input provenance')


def execute(stage):
    rows, plan = prepare()
    run = digest(OUT/'protocol.json')
    if stage=='_smoke_worker':
        stock.joint.shared.device_binding('official INT4 smoke',rows,plan['binding'])
        return smoke_worker(rows[0],run)
    if stage=='smoke':
        return smoke(rows[0],run)
    if stage=='prepare':
        donor_banks(rows,plan)
        return
    smoke_sha = smoke_digest(rows[0],run)
    sources, real, historical = donor_banks(rows,plan)
    path, complete = OUT/'confirmation.json', OUT/'completion.json'
    replay = stage=='verify' or path.is_file()
    require(stage!='verify' or (path.is_file() and complete.is_file()),'No completed official FID to verify')
    live = None
    if not replay:
        stock.joint.shared.device_binding('official INT4 development FID400',rows,plan['binding'])
        live = Deployment()
    fresh, ordinary = study.measure(OUT/'ordinary',rows,[INT4],run,plan['scorer'],live)
    require(np.array_equal(real,fresh['reference']), 'Different reference feature array for official INT4')
    require(not replay or (OUT/'latency.json').is_file(), 'Missing official in-session timing')
    if not replay and not (OUT/'latency.json').is_file():
        live.pipes[stock.PUBLIC] = stock.load_public()
        torch.cuda.empty_cache()
    times = study.benchmark(OUT,live,rows,TIMED,run)
    summary = stock.scope.statistics({INT4:fresh[INT4], **sources},real,study.groups(rows))
    for label, folder, key in [(stock.PUBLIC,stock.OUT,stock.PUBLIC),(HALF,EXACT,'half')]:
        verify_numbers(summary['scores'][label],read(folder/'confirmation.json')['scores'][key])
        verify_numbers(summary['deleted_fids'][label],read(folder/'confirmation.json')['deleted_fids'][key])
    result = dict(n=400, new_images=400, reused_images=800, run=run, smoke_sha256=smoke_sha, ordinary=ordinary, physical=plan['physical'],
        median_seconds={**times, HALF:historical}, interleaved_arms=TIMED, historical_arm=HALF,
        latency_sha256=digest(OUT/'latency.json'), historical_latency_sha256=plan['donor_historical_latency_sha256'][HALF], **summary)
    if replay:
        report_match(result, read(path))
    else:
        freeze(path,result)
    receipt = dict(status='measured', n=400, run=run, smoke_sha256=smoke_sha, latency_sha256=result['latency_sha256'],
                   confirmation_sha256=digest(path))
    if stage=='verify':
        require(read(complete)==receipt,'Different completion identity')
        atomic_write_text(OUT/'verified.sha256',f'{digest(complete)}  {complete.relative_to(ROOT)}\n')
    else:
        freeze(complete,receipt)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare','smoke','run','verify','_smoke_worker'])
    stage = parser.parse_args().stage
    if stage=='_smoke_worker':
        execute(stage)
    else:
        OUT.mkdir(exist_ok=True,parents=True)
        with (OUT/'.fid.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            execute(stage)
