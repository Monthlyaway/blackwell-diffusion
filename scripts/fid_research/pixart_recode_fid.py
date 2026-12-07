"""Choose native PixArt activation encoding by two complete image-FID searches, then deploy on fresh prompts."""
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch

import pixart_kv_fid_search as kv
import pixart_lattice_fid_donor as donor
from pixart_lattice_fid_statistics import summarize
from pixart_lattice_smoke import identity as process_identity
from pixart_rank32_atomic_lattice import ROOT, read, require, sha
import pixart_recode_fid_panel as panels

OUT=panels.OUT
MECH=ROOT/'results/pixart/activation_scale_recode_v1'
SMOKE=ROOT/'results/pixart/stored_scale_smoke_v1'
WHEEL,Q,ALL='wheel','recode_q','recode_all'
ORDER=(WHEEL,Q,ALL)
CONFIG,META=kv.CONFIG,kv.CONFIG.with_name('layer_metadata.json')


def bind_json(path, value, create):
    if path.exists():
        donor.compare(value,read(path))
    else:
        require(create,'Missing bound file '+str(path))
        kv.record(path,value,immutable=True)
    return sha(path)


def scope(arm):
    choices={WHEEL:('wheel','none'), Q:('recode','q'),ALL:('recode','all'),
             'plain_q':('plain','q'),'plain_all':('plain','all')}
    return choices[arm]


def sites(arm, all_sites):
    mode, extent=scope(arm)
    if extent=='none':
        return []
    return [n for n in all_sites if extent=='all' or n.endswith('.attn2.to_q')]


def select(first, second):
    require(set(first)==set(second)==set(ORDER), 'Missing search arm')
    values={a:[float(first[a]),float(second[a])] for a in ORDER}
    require(np.isfinite(list(values.values())).all(),'Nonfinite FID')
    means={a:float(np.mean(x)) for a,x in values.items()}
    return dict(fids=values,mean_fids=means,winner=min(ORDER,key=means.get))


def confirm_arms(winner):
    require(winner in ORDER,'Unknown search decision')
    return list(dict.fromkeys([WHEEL,winner,ALL,'plain_all']+(['plain_q'] if winner==Q else [])))


def estimates(banks,groups,winner):
    real=banks['reference']
    arms=confirm_arms(winner)
    require(set(banks)==set(arms)|{'reference'} and len(groups)==len(real) and set(groups)==set(range(10))
            and len(set(Counter(groups).values()))==1,'Unaligned FID400 banks or groups')
    samples={}
    for a in arms:
        s=[kv.fid_terms(banks[a],real)['fid']]
        s.extend(kv.fid_terms(banks[a][groups!=g],real[groups!=g])['fid'] for g in range(10))
        samples[a]=np.asarray(s)
    names={'selected_minus_wheel':(winner,WHEEL),'selected_minus_local':(winner,ALL),
           'recode_minus_plain_all':(ALL,'plain_all'),'plain_all_minus_wheel':('plain_all',WHEEL)}
    if winner==Q:
        names.update(recode_minus_plain_q=(Q,'plain_q'),plain_q_minus_wheel=('plain_q',WHEEL))
    names.update({a+'_versus_'+b:(a,b) for a,b in combinations(arms,2)})
    return dict(absolute={a:summarize(v) for a,v in samples.items()},contrasts={
        name:dict(candidate=a,control=b,**summarize(samples[a]-samples[b])) for name,(a,b) in names.items()})


def register():
    design=read(MECH/'design.json')
    train=read(MECH/'train_summary.json')
    local=read(MECH/'selection.json')
    require(train['source']==sha(MECH/'train.json')==local['train_sha256'],'Changed physical SSE data')
    sums={k: v['total_sse']['output_stock']-v['total_sse']['output_recoded'] for k,v in train['families'].items()}
    require(len(sums)==8 and set(local['families'])==set(sums) and min(sums.values())>0
            and max(sums,key=sums.get)=='attn2.to_q','Different physical SSE choice')
    all_sites=sorted(design['layers'])
    require(len(set(all_sites))==len(all_sites)==224 and len(sites(Q,all_sites))==28
            and set(read(META))==set(all_sites)|set(kv.KV) and set(all_sites).isdisjoint(kv.KV),
            'Unexpected all/Q/text projection layout')
    parent=read(kv.OUT/'protocol.json')
    cfg=read(CONFIG)
    require(sha(CONFIG)==parent['source_config_sha256'] and parent['scorer']==kv.policy() and
            (cfg['execution_kind'],cfg['batch_size'],cfg['denoising_steps'],cfg['resolution'])==('native',1,20,1024),
            'Different deployment or scorer')
    search=read(kv.OUT/'search200.json')
    require(sha(kv.OUT/'search200.json')==parent['search_manifest_sha256'] and len(search)==200,
            'Different matched search panel')
    references=kv.objhash([sha(Path(r['reference_image'])) for r in search])
    require(references==parent['search_reference_ordered_sha256'],'Changed 200 real JPEGs')
    confirm,panel=panels.prepare()
    require(set(r['id'] for r in search).isdisjoint(r['id'] for r in confirm) and panel['n']==400,
            'Overlapping search and confirmation')
    spec=dict(model='PixArt-Σ', hardware='NVIDIA GeForce RTX 5090',state=cfg['state_fingerprint'],
        source_config=sha(CONFIG),model_files=read(kv.OUT/'implementation.json')['model_files'],
        runtime=cfg['runtime_sha256'],source_metadata=sha(META),settings=parent['settings'],scorer=parent['scorer'],
        sources={f:sha(MECH/f) for f in ('design.json','selection.json','train_summary.json','train.json')},
        train_family_output_sse_reduction=sums, layer_names=all_sites, q_names=sites(Q,all_sites),
        unchanged_text_kv=sorted(kv.KV),search=dict(n=200,manifest_sha256=sha(kv.OUT/'search200.json'),
        references_sha256=references,ordered_row_seeds_sha256=kv.objhash([(r['id'],r['seed']) for r in search])),
        confirm=panel,choices=list(ORDER),local_predictor=ALL,replicates=['search-a','search-b'],
        search_objective='In each of two separate OS processes, freshly render the original wheel, recoded 28 image-conditioned '
           'cross-attention Q projections, and all 224 image projections. Each process interleaves all three arms for the same 200 '
           'prompts/seeds in a session-specific category-balanced Latin order. Extract each actual clean FID200 on matched real JPEGs. '
           'Select the lowest arithmetic mean of the two FIDs; exact ties prefer wheel, Q, all. No historical generated bank or score enters.',
        gate='Verified measured hardware oracle on this encoder and original wheel, 224 sites, unchanged E4M3, real changed E2M1, '
           'unchanged single-tile low-rank activations, and interleaved 3+10 median full-scope recode/wheel <= 1.05.',
        holdout='400 fresh paired prompts, each of ten categories 40 times. Always test wheel, selected, '
           'local-all and plain_all. Add plain_q when selected=Q. Each physical alias is rendered once. Plain uses stock encoding '
           'with the same compiled launch layout as recode. Freeze choice before opening any generated confirmation images.',
        inference='Ordinary batch-1 1024px, 20 steps, all 280 projections run native NVFP4. One resident pipeline, freeze weights. '
           'Count actual wheel and compiled encoder entry points by site and native FP4 GEMMs on every quality image. Record counts '
           'and pixel hashes per row. No observer/weight switching/PNG I/O in 3 warmup + 10 synchronized interleaved per-arm clocks.',
        primary=['selected_minus_wheel','selected_minus_local'],statistics='All distinct arm pairs plus fixed matched-compiled and '
           'plain-vs-wheel contrasts, and all absolute FIDs with ten balanced paired deletion groups, unadjusted t(9). '
           'Each complete process session uses an isolated attempt. Interrupted unsealed attempts may be rerun in a new process.',
        new_images_search=1200, new_final5000_images=0)
    p=OUT/'protocol.json'
    if not p.exists():
        require(not any((OUT/k).exists() for k in ('attempts','selection.json','confirmation.json','completion.json')),
                'Registration requires unopened outcomes')
    bind_json(p,spec,True)
    return spec,dict(search=search,confirm=confirm)


def gate():
    from blackwell_quant.research import stored_scale
    import pixart_stored_scale_smoke as smoke
    path=SMOKE/'completion.json'
    require(path.is_file(),'Wait for measured hardware smoke before allocating FID images')
    rows,study=smoke.register()
    fid_spec=read(OUT/'protocol.json')
    require(study['sites']==fid_spec['layer_names'] and study['inputs']['native_state']==fid_spec['state']
            and study['inputs']['mechanism_design']==fid_spec['sources']['design.json']
            and study['inputs']['mechanism_selection']==fid_spec['sources']['selection.json'],
            'Hardware proof does not cover the same native model and image projections')
    smoke.binding(rows)
    run=sha(SMOKE/'implementation.json')
    measured=smoke.verify(rows,study,run)
    require(measured==read(path) and measured['advance'] and measured['sites']==224 and measured['status']=='measured'
            and measured['recode_over_wheel']<=1.05 and all(n>0 for n in measured['changed_code_words'].values()),
            'Native encoder oracle or latency gate did not advance')
    binding=read(SMOKE/'implementation.json')
    require(sha(stored_scale.DEFAULT_LIBRARY)==binding['library_sha256'],'Different loaded encoder')
    return dict(smoke_sha256=sha(path),smoke_implementation=run,library_sha256=binding['library_sha256'],
                wheel_sha256=binding['wheel_sha256'],hardware_sha256=measured['hardware_sha256'],
                smoke_script_sha256=sha(Path(smoke.__file__)),wrapper_sha256=sha(Path(stored_scale.__file__)))


def implementation(spec,hardware):
    require(kv.state_fingerprint(kv.STATE)==spec['state'] and all(sha(ROOT/'src/blackwell_quant'/k)==v for k,v in spec['runtime'].items())
            and all(sha(ROOT/'artifacts/models/pixart'/k)==v for k,v in spec['model_files'].items()),'Different native model weights or code')
    scripts=[Path(__file__),Path(panels.__file__),Path(panels.panels.__file__),Path(kv.__file__),Path(donor.__file__),
             Path(__file__).with_name('pixart_lattice_fid_statistics.py'),Path(__file__).with_name('pixart_lattice_smoke.py'),
             Path(__file__).with_name('pixart_fid_kid_panel400.py'),Path(__file__).with_name('pixart_scope_baselines400.py'),
             ROOT/'scripts/search_fid_features.py',ROOT/'scripts/single_image_io.py',ROOT/'src/blackwell_quant/research/scope_control.py']
    return bind_json(OUT/'implementation.json',dict(protocol_sha256=sha(OUT/'protocol.json'),**hardware,
                sources={str(p.resolve().relative_to(ROOT)):sha(p) for p in scripts}),True)


def expected_calls(arm, all_sites):
    switched=set(sites(arm,all_sites))
    mode=scope(arm)[0]
    names=sorted(set(all_sites)|set(kv.KV))
    return {route:{n:20 for n in names if route=='fp4' or (mode if n in switched else 'wheel')==route}
            for route in ('wheel','plain','recode','fp4')}


def trace_receipt(counts,steps,expected):
    require(steps==20 and set(counts)==set(expected) and all(dict(counts[k])==v for k,v in expected.items()), 'Real quantizer/GEMM calls differ by site')
    return dict(steps=steps,counts={k:sum(v.values()) for k,v in counts.items()},site_counts_sha256=kv.objhash(counts))


class Deployment:
    def __init__(self,spec):
        from blackwell_quant.research.stored_scale import StoredScaleDeployment
        self.pipe=kv.load_pipeline('pixart')
        self.pipe.transformer.eval().requires_grad_(False)
        self.pipe.vae.eval().requires_grad_(False)
        meta=kv.install_scope(self.pipe.transformer,kv.STATE,'pixart','all')
        require(meta==read(META),'Deployed state differs from source native rank32 layout')
        self.cores={n:self.pipe.transformer.get_submodule(n).native for n in meta}
        self.downs={id(core.proj_down):n for n,core in self.cores.items()}
        self.weights={id(core.qweight):n for n,core in self.cores.items()}
        self.modules={id(core):n for n,core in self.cores.items()}
        require(len(self.downs)==len(self.weights)==len(self.modules)==280,'Nonunique physical sites')
        self.q=StoredScaleDeployment(self.pipe.transformer,spec['q_names'])
        self.rest=StoredScaleDeployment(self.pipe.transformer,sorted(set(spec['layer_names'])-set(spec['q_names'])))
        self.expected={a:expected_calls(a,spec['layer_names']) for a in [*ORDER,'plain_q','plain_all']}
        self.current=None

    def activate(self,arm):
        mode, extent=scope(arm)
        self.q.set_mode(mode)
        self.rest.set_mode(mode if extent=='all' else 'wheel')
        self.current=arm

    def image(self,arm,row):
        require(arm==self.current,'Encoder route changed')
        return kv.generate_one(self.pipe,'pixart',row,1024,20)

    def observed_image(self,arm,row):
        from blackwell_quant.research import stored_scale
        from nunchaku.models import linear
        calls={k:Counter() for k in ('wheel','plain','recode','fp4')}
        steps=0
        wheel=linear.svdq_quantize_w4a4_act_fuse_lora_cuda
        compiled=stored_scale.quantize
        gemm=linear.svdq_gemm_w4a4_cuda

        def see_wheel(*args,**kw):
            require(kw['fp4'] is True,'Unexpected wheel INT4 dispatch')
            calls['wheel'][self.downs[id(kw['lora_down'])]]+=1
            return wheel(*args,**kw)

        def see_compiled(x,module,*,recode=True,library=stored_scale.DEFAULT_LIBRARY):
            calls['recode' if recode else 'plain'][self.modules[id(module)]]+=1
            return compiled(x,module,recode=recode,library=library)

        def see_gemm(*args,**kw):
            require(kw['fp4'] is True,'Unexpected INT4 GEMM')
            calls['fp4'][self.weights[id(kw['wgt'])]]+=1
            return gemm(*args,**kw)

        def count_step(*unused):
            nonlocal steps
            steps+=1

        with ExitStack() as stack:
            stack.enter_context(patch.object(linear,'svdq_quantize_w4a4_act_fuse_lora_cuda',see_wheel))
            stack.enter_context(patch.object(stored_scale,'quantize',see_compiled))
            stack.enter_context(patch.object(linear,'svdq_gemm_w4a4_cuda',see_gemm))
            stack.callback(self.pipe.transformer.register_forward_pre_hook(count_step).remove)
            image=self.image(arm,row)
        return image,trace_receipt(calls,steps,self.expected[arm])

    def restore(self):
        self.q.restore()
        self.rest.restore()


def write_rows(folder, rows, arms, run, deployment):
    schedule=kv.orders(rows,arms,'masked-kv/'+folder.name)
    for i,row in enumerate(rows):
        order=schedule[row['id']]
        images,observations={},{}
        for arm in order:
            deployment.activate(arm)
            image,observations[arm]=deployment.observed_image(arm,row)
            require(image.mode=='RGB' and image.size==(1024,1024), 'Unexpected ordinary pipeline output')
            path=folder/'images'/arm/(row['filename']+'.png')
            path.parent.mkdir(parents=True,exist_ok=True)
            kv.atomic_save_png(image,path)
            images[arm]=sha(path)
        kv.record(folder/'rows'/(row['filename']+'.json'),
                  dict(run=run,id=row['id'],seed=row['seed'],order=order,images=images,observed=observations),immutable=True)
        if (i+1)%25==0:
            print(folder.name,i+1,'/',len(rows),flush=True)


def score(folder,rows,arms,run,spec,extract):
    class CompleteRowsOnly:
        def activate(self,arm):
            raise ValueError('Missing paired quality row after generation')
    expected={arm:expected_calls(arm,spec['layer_names']) for arm in arms}
    proof={a:trace_receipt(v,20,v) for a,v in expected.items()}
    for row in rows:
        receipt=read(folder/'rows'/(row['filename']+'.json'))
        require(receipt['observed']==proof,'Changed per-site quality call evidence')
    banks,report=kv.measure(folder,rows,arms,run,spec['scorer'],CompleteRowsOnly() if extract else None)
    return banks,dict(**report,expected_calls_per_image=proof,
                      observed_images_per_arm=len(rows),new_generated_images=len(rows)*len(arms))


def ensure_process(proc):
    require(isinstance(proc,dict) and set(proc)=={'pid','boot','start_ticks'} and type(proc['pid']) is int
            and proc['pid']>0 and str(proc['start_ticks']).isdigit()
            and len(proc['boot'])==36,'Missing independent process identity')


def run_session(stage,ctx,decision=None,generate=False):
    spec,panels_,binding=ctx
    confirm=stage=='confirm'
    rows=panels_['confirm' if confirm else 'search']
    arms=confirm_arms(decision['winner']) if confirm else list(ORDER)
    published=OUT/stage/'completion.json'
    fresh=generate and not published.exists()
    if fresh:
        require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 5090' and torch.cuda.get_device_capability()==(12,0),
                'Expected RTX 5090 SM120')
        kv.exclusive()
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=True
        kv.encode_manifest('pixart',rows,encoder_override=str(kv.T5))
        token=uuid4().hex
        proc=process_identity()
    else:
        require(published.is_file(),'Missing complete isolated '+stage+' session')
        old=read(published)
        token,proc=old['attempt'],old['process']
    require(len(token)==32 and set(token)<=set('0123456789abcdef'),'Invalid attempt identifier')
    ensure_process(proc)
    folder=OUT/'attempts'/token/stage
    identity=dict(stage=stage,process=proc,attempt=token,implementation_sha256=binding,
                  protocol_sha256=sha(OUT/'protocol.json'),manifest_sha256=spec['confirm' if confirm else 'search']['manifest_sha256'],
                  selected_sha256=sha(OUT/'selection.json') if confirm else None,arms=arms,
                  embeddings_sha256=donor.embeddings(rows),encoder_sha256=kv.embedding_provenance('pixart')['sha256'])
    if not confirm:
        require(identity['embeddings_sha256']==read(kv.OUT/'search/execution.json')['embeddings_sha256'],
                'Different search conditioning')
    if stage=='search-b':
        first=read(OUT/'search-a/completion.json')
        require(proc!=first['process'] and token!=first['attempt'],'Search repetitions must use independent processes')
    run=bind_json(folder/'execution.json',identity,fresh)
    deployment=Deployment(spec) if fresh else None
    try:
        if fresh:
            write_rows(folder,rows,arms,run,deployment)
        banks,report=score(folder,rows,arms,run,spec,extract=fresh)
        if confirm:
            if fresh:
                kv.benchmark(folder,deployment,rows,arms,run)
            raw=read(folder/'latency.json')
            kv.validate_timing(raw,arms,rows,run,kv.timing_order(rows,arms))
            med=raw['median_seconds']
            stats=estimates(banks,kv.groups(rows),decision['winner'])
            selected=decision['winner']
            report.update(**stats,latency_sha256=sha(folder/'latency.json'),median_seconds=med,
                arms=arms,roles=dict(wheel=WHEEL,selected=selected,local=ALL),
                selected_over_wheel_seconds=med[selected]/med[WHEEL], selected_over_local_seconds=med[selected]/med[ALL],
                selection_sha256=identity['selected_sha256'])
        report.update(status='measured',attempt=token,process=proc,implementation_sha256=binding,
                      execution_file=str((folder/'execution.json').relative_to(ROOT)))
        bind_json(published,report,fresh)
        return read(published),banks
    finally:
        if deployment is not None:
            deployment.restore()


def freeze_choice(ctx,create):
    a,bank_a=run_session('search-a',ctx)
    b,bank_b=run_session('search-b',ctx)
    require(a['process']!=b['process'] and a['attempt']!=b['attempt'] and a['order_sha256']!=b['order_sha256'],
            'Search sessions must have distinct processes, attempt directories, and interleaving orders')
    scores=[{k:v['fid'] for k,v in z['scores'].items()} for z in (a,b)]
    choice=select(*scores)
    choice.update(protocol_sha256=sha(OUT/'protocol.json'),implementation_sha256=ctx[2],
        search_sha256=[sha(OUT/stage/'completion.json') for stage in ('search-a','search-b')],
        feature_sha256=[z['feature_sha256'] for z in (a,b)], generated_images=1200,
        reference_max_abs_diff=float(abs(bank_a['reference']-bank_b['reference']).max()))
    bind_json(OUT/'selection.json',choice,create)
    return read(OUT/'selection.json')


def run(stage):
    spec,rows=register()
    if stage=='register':
        print('Registered',sha(OUT/'protocol.json'))
        return
    smoke=gate()
    impl=implementation(spec,smoke)
    ctx=(spec,rows,impl)
    if stage=='bind':
        print('Bound',impl)
        return
    if stage in ('search-a','search-b'):
        if stage=='search-b':
            run_session('search-a',ctx)
        report,_=run_session(stage,ctx,generate=True)
        print(stage,{a:s['fid'] for a,s in report['scores'].items()})
        return
    choice=freeze_choice(ctx,create=(stage=='select'))
    if stage=='select':
        print('Selected',choice['winner'],choice['mean_fids'])
        return
    report,_=run_session('confirm',ctx,decision=choice,generate=(stage=='confirm'))
    decision=dict(status='measured',n=400,arms=report['arms'],selected=choice['winner'],
                  confirmation_sha256=sha(OUT/'confirm/completion.json'),selection_sha256=sha(OUT/'selection.json'),
                  implementation_sha256=impl,smoke_sha256=smoke['smoke_sha256'],new_final5000_images=0)
    bind_json(OUT/'completion.json',decision,stage=='confirm')
    if stage=='verify':
        bind_json(OUT/'verified.json',dict(completion_sha256=sha(OUT/'completion.json'),source_run=report['run'],
                  ordered_row_receipts_sha256=report['ordered_receipts_sha256'],feature_sha256=report['feature_sha256']),True)
    print({a:s['fid'] for a,s in report['scores'].items()},report['median_seconds'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['register','bind','search-a','search-b','select','confirm','verify'])
    stage=parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.driver.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(stage)
