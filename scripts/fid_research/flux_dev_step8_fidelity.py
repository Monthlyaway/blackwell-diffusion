"""Test whether ordinary eight-step FLUX.1-dev FID can screen the original five 50-step policies."""
import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np
from scipy.stats import rankdata
import torch

from blackwell_quant.evaluation import DEFAULT_ASSETS
from blackwell_quant.research import flux_dev
from compare_flux_supervisors import label, read
from direct_fid_query_cost import require, timing as original_time
import flux_cross_model_fid as cross
import flux_direction_stability as source
from flux_terminal_fit import close, timed
from pixart_scope_baselines400 import timing_order, validate_timing
from search_fid_features import ROOT, digest, fid_terms
from search_flux_gains import Campaign, exclusive, save, source_metadata
from single_image_io import atomic_save_png

ORIGIN=ROOT/'results/flux_dev/direct_fid_gains_v1'
OUT=ORIGIN.parent/'step8_fid_fidelity_v1'
NAMES=list(source.NAMES)
POINTS=list(source.POINTS)
CLOCK=['step8','step50']
STEPS={'step8':8,'step50':50}


def proof(path):
    return dict(path=str(path.relative_to(ROOT)),sha256=digest(path))


def panel():
    base=source.OUT/'protocol.json'
    require(digest(base)==source.PROTOCOL_SHA,'Changed original round-zero design')
    old=read(base)
    design=read(ORIGIN/'design.json')
    earlier=read(cross.OUT/'protocol.json')
    result=read(cross.OUT/'result.json')
    require(old['source_designs']['dev']==dict(path=str(ORIGIN.relative_to(ROOT)),design_sha256=digest(ORIGIN/'design.json'))
            and earlier['parent']==source.PROTOCOL_SHA and result['protocol']==digest(cross.OUT/'protocol.json')
            and earlier['fold_seed']==cross.FOLDS_SEED==436007 and earlier['arms']==NAMES
            and earlier['source']==digest(Path(cross.__file__)) and result['source']['dev']['round']==digest(ORIGIN/'rounds/0.json'),
            'Different historical source or fold seed')
    require((design['model'],design['train_base'],design['steps'],design['resolution'],design['guidance'],design['text_length'],design['batch_size'])
            ==('dev','official',50,1024,3.5,512,1) and design['source']==source_metadata('dev',None)
            and design['source']['official']['native_checkpoint_sha256']==digest(flux_dev.NATIVE_FILE)
            and all(digest(ROOT/k)==h for k,h in design['source_sha256'].items())
            and all(digest(flux_dev.BASE/k)==h for k,h in design['base_component_hashes'].items())
            and all(version(k)==v for k,v in design['package_versions'].items())
            and design['generator_tf32']==dict(matmul=False,cudnn=True)
            and design['feature_policy']['extractor_sha256']==digest(DEFAULT_ASSETS/'inception-2015-12-05.pt'),
            'Different official native source, generator or evaluator')
    banks,real,rows,audit=source.load_inputs('dev',old)
    categories=[r['category'] for r in rows]
    halves=next(source.category_splits(categories,1,cross.FOLDS_SEED))
    require([len(i) for i in halves]==[64,64] and set(halves[0]).isdisjoint(halves[1])
            and np.array_equal(np.sort(np.r_[halves[0],halves[1]]),np.arange(len(rows)))
            and all([rows[i]['id'] for i in ix]==f['ids'] for ix,f in zip(halves,result['assay'],strict=True)),
            'Different matched stratified halves')
    histories={}
    for name,p,bank in zip(NAMES,POINTS,banks,strict=True):
        folder=ORIGIN/'official/search'/label(p)
        cfg=read(folder/'config.json')
        expected=dict(model='flux_dev',execution_kind='native',execution_system='nunchaku_fused_flux_v2',denoising_steps=50,
                      encoder_provenance=design['source']['official']['encoder_provenance'],generation_batch_size=1,resolution=1024,
                      guidance=3.5,max_sequence_length=512,gains=list(p),control='official',design_sha256=audit['design'],sample_count=128)
        require(cfg==expected and bank.shape==real.shape==(128,2048),'Historical policy or feature dimensions changed')
        histories[name]=dict(files={k:digest(folder/k) for k in ('config.json','manifest.json','samples.jsonl','features.npz','fid.json')},
                             images_sha256=audit['generated'][name]['images'],generator_seconds=original_time(folder/'samples.jsonl',rows))
    encoder=design['source']['official']['encoder_provenance']['sha256']
    for row in rows:
        flux_dev.read_embeddings(row,encoder)
    groups=read(ORIGIN/'official/group_map.json')
    require(Counter(groups.values())=={0:152,1:152} and read(ORIGIN/'device.json')['capability']==[12,0]
            and '5090' in read(ORIGIN/'device.json')['gpu'],'Wrong historical family layout or device')
    inputs=[base,cross.OUT/'protocol.json',cross.OUT/'result.json',ORIGIN/'design.json',ORIGIN/'rounds/0.json',ORIGIN/'device.json',
            ORIGIN/'official/group_map.json',Path(design['search']['path']),ORIGIN/'search/real.npz']
    spec=dict(model='FLUX.1-dev',source=design['source'],base_components_sha256=design['base_component_hashes'],
              steps=STEPS,model_conditions=dict(resolution=1024,guidance=3.5,text_context=512,batch_size=1,transformer='Nunchaku V2 NVFP4 rank32',
                        attention=152,feedforward=152,generation_tf32=design['generator_tf32']),scorer=design['feature_policy'],n=128,
              inputs={str(p.relative_to(ROOT)):digest(p) for p in inputs},history_50=histories,ordered_rows_sha256=source.hash_rows(rows),
              real_sha256=audit['real_feature_sha256'],ordered_real_jpegs_sha256=audit['ordered_real_image_hashes'],
              ordered_embeddings_sha256=source.hash_rows([digest(flux_dev.embedding_path(r)) for r in rows]),
              arm_order=NAMES,gains={a:list(p) for a,p in zip(NAMES,POINTS,strict=True)},fold_seed=cross.FOLDS_SEED,
              fold_indices=[ix.tolist() for ix in halves],fold_ids=[[rows[i]['id'] for i in ix] for ix in halves],
              decision='Both fixed complementary category-stratified 64-row halves must have five-arm Spearman rho >= 0.5 and their own true 50-step FID minimum among their own bottom two 8-step FIDs. Lower is better. Use average ranks for Spearman; constant vector fails. Break shortlist/winner ties by registered source order, unit first.',
              sensitivity='Report full128 and both same-half rankings and all unit-centered signed FID differences. Additionally cross the two halves, and leave out each category in turn on the full panel. Sensitivities do not affect the gate.',
              timing=dict(warmup=3,repeats=10,rows=[r['id'] for r in rows[:13]],order=timing_order(rows[:13],CLOCK),
                          scope='Fresh interleaved unit 8/50 steps on one loaded official pipeline, original first 13 search prompts/seeds, complete ordinary batch-one call including cached embeddings, all denoising, VAE and PIL. Synchronize CUDA and exclude parameter setup, PNG writing and scoring.'),
              costs='Disclose the 640 new eight-step quality images and 640 reused fifty-step quality images, scoring costs, common fresh 13+13 timing calls and restarted or unresolved attempts. Compare sampler calls and empirical seconds for the original arms. No savings or deployment inference follows from this within-panel fidelity check.')
    path=OUT/'protocol.json'
    require(path.exists() or not any((OUT/f).exists() for f in ('implementation.json','execution.json','quality','latency.json','result.json')),
            'Register the decision before any eight-step generation')
    save(path,spec,immutable=True)
    return rows,design,dict(zip(NAMES,banks,strict=True)),real,spec


def configurations():
    """Derive the BF16 packed proj_up bytes for each native gain directly from the pinned weight file."""
    from nunchaku.models.transformers.transformer_flux_v2 import convert_flux_state_dict
    from safetensors import safe_open
    from flux_terminal_native import _tensor_hash
    families=read(ORIGIN/'official/group_map.json')
    witnesses={a:{} for a in NAMES}
    with safe_open(flux_dev.NATIVE_FILE,framework='pt',device='cpu') as ckpt:
        for k in ckpt.keys():
            if not k.endswith('.lora_up'):
                continue
            (target,original),=convert_flux_state_dict({k:ckpt.get_tensor(k)}).items()
            name=target.removesuffix('.proj_up')
            require(name in families and name not in witnesses[NAMES[0]] and original.dtype==torch.bfloat16,'Unexpected packed matrix')
            gains={p[families[name]] for p in POINTS}
            variants={v:_tensor_hash((original.float()*v).to(original.dtype)) for v in gains}
            for a,point in zip(NAMES,POINTS,strict=True):
                witnesses[a][name]=variants[point[families[name]]]
    require(all(set(w)==set(families) for w in witnesses.values()),'Incomplete official projection state')
    result={a:source.hash_rows(w) for a,w in witnesses.items()}
    require(len(set(result.values()))==len(NAMES),'Round-zero axes refer to duplicate packed weights')
    return result


def bind(spec):
    paths=[Path(__file__).resolve(),Path(cross.__file__),Path(source.__file__),
           *(Path(__file__).with_name(k) for k in ('flux_terminal_fit.py','flux_terminal_native.py','direct_fid_query_cost.py',
             'pixart_scope_baselines400.py','pixart_fid_kid_panel400.py','compare_flux_supervisors.py','search_flux_gains.py')),
           ROOT/'scripts/benchmark_frozen_runs.py',ROOT/'scripts/paired_fid_sensitivity.py']
    receipt=dict(protocol_sha256=digest(OUT/'protocol.json'),physical=configurations(),source_sha256={str(p.relative_to(ROOT)):digest(p) for p in paths},
                 original_generator=digest(ORIGIN/'design.json'),scope='One official pipeline, no hooks, same packed proj_up weights for 8 and 50 steps. The CPU reconstructs the five packed policies; the live GPU verifies each installed tensor.')
    path=OUT/'implementation.json'
    require(path.exists() or not any((OUT/k).exists() for k in ('execution.json','quality','timing_sessions','latency.json','completion.json')),
            'Bind before eight-step generation')
    save(path,receipt,immutable=True)
    return receipt


def compare(cheap,original):
    c,g=(np.asarray(x,dtype=float) for x in (cheap,original))
    require(c.shape==g.shape==(len(NAMES),) and np.isfinite(c).all() and np.isfinite(g).all(),'Expected five finite FIDs per fidelity')
    # Twice the centered average ranks are integers. Compare rho >= 1/2 exactly, including boundary ties.
    cr=(2*rankdata(c)-len(c)-1).astype(np.int64)
    gr=(2*rankdata(g)-len(g)-1).astype(np.int64)
    cross_product=int(cr@gr)
    norm_squared=int(cr@cr)*int(gr@gr)
    rho=float(cross_product/np.sqrt(norm_squared)) if norm_squared else None
    rank_gate=bool(norm_squared and cross_product>=0 and 4*cross_product**2>=norm_squared)
    shortlist=np.argsort(c,kind='stable')[:2].tolist()
    winner=int(np.argmin(g))
    cheap_best=shortlist[0]
    dc,dg=c-c[0],g-g[0]
    return dict(fid8=dict(zip(NAMES,c.tolist(),strict=True)),fid50=dict(zip(NAMES,g.tolist(),strict=True)),
                delta8=dict(zip(NAMES,dc.tolist(),strict=True)),delta50=dict(zip(NAMES,dg.tolist(),strict=True)),
                signed_agreement={a:bool(np.sign(x)==np.sign(y)) for a,x,y in zip(NAMES[1:],dc[1:],dg[1:],strict=True)},
                cheap_order=[NAMES[i] for i in np.argsort(c,kind='stable')],gold_order=[NAMES[i] for i in np.argsort(g,kind='stable')],
                cheap_top_two=[NAMES[i] for i in shortlist],gold_winner=NAMES[winner],spearman=rho,
                rho_at_least_half=rank_gate,gold_in_cheap_top_two=winner in shortlist,qualifies=rank_gate and winner in shortlist,
                gold_regret_of_cheap_min=float(g[cheap_best]-g.min()),gold_regret_of_cheap_top_two=float(g[shortlist].min()-g.min()))


def evaluate(cheap,gold,real,rows,spec):
    require(set(cheap)==set(gold)==set(NAMES) and all(x.shape==real.shape for x in [*cheap.values(),*gold.values()])
            and len(rows)==len(real),'Unpaired evaluation cohort')
    def scores(banks,ix):
        return [fid_terms(banks[a][ix],real[ix])['fid'] for a in NAMES]
    full=compare(scores(cheap,slice(None)),scores(gold,slice(None)))
    cs,gs=[],[]
    for ids in spec['fold_indices']:
        ix=np.asarray(ids)
        cs.append(scores(cheap,ix))
        gs.append(scores(gold,ix))
    matches=[compare(c,g) for c,g in zip(cs,gs,strict=True)]
    cats=np.array([r['category'] for r in rows])
    loo={str(cat):compare(scores(cheap,cats!=cat),scores(gold,cats!=cat)) for cat in np.unique(cats)}
    return dict(full128=full,folds=matches,screen_qualified=all(r['qualifies'] for r in matches),
                sensitivity=dict(opposite_folds=[compare(cs[i],gs[1-i]) for i in range(2)],leave_one_category_out=loo))


def install(exp,arm,expected):
    from flux_terminal_native import _tensor_hash
    exp.apply(POINTS[NAMES.index(arm)])
    require(source.hash_rows({n:_tensor_hash(p) for n,(_,p,_) in exp.layers.items()})==expected,'Installed physical gain bytes differ from checkpoint')


def quality(rows,arm,run,scorer,physical,live,sync):
    from flux_terminal_fit import feature_bank
    folder=OUT/'quality'/arm
    pngs,receipts=[],[]
    for row in rows:
        name=row['filename']
        png=folder/'images'/(name+'.png')
        path=folder/'rows'/(name+'.json')
        ident=dict(run=run,arm=arm,physical=physical,steps=8,id=row['id'],seed=row['seed'],row_sha256=source.hash_rows(row))
        if not path.is_file():
            require(live is not None,'Missing committed eight-step image')
            image=timed(folder/'attempts'/name,'image',run,lambda:live.image(row),sync)
            require(image.size==(1024,1024) and image.mode=='RGB','Unexpected generated PIL image')
            png.parent.mkdir(parents=True,exist_ok=True)
            atomic_save_png(image,png)
            n=len(list((folder/'attempts'/name).glob('image-*.json')))
            event=folder/'attempts'/name/('image-'+str(n-1)+'.json')
            save(path,dict(**ident,png_sha256=digest(png),generation_attempt=n-1,generation_sha256=digest(event)),immutable=True)
        saved=read(path)
        idx=saved['generation_attempt']
        event=folder/'attempts'/name/('image-'+str(idx)+'.json')
        e=read(event)
        require(saved==dict(**ident,png_sha256=digest(png),generation_attempt=idx,generation_sha256=digest(event))
                and e['kind']=='image' and e['run']==run and e['status']=='completed' and e['attempt']==idx,
                'Eight-step image checksum, seed, generation attempt or policy changed')
        pngs.append(png)
        receipts.append(digest(path))
        if live is not None and len(receipts)%32==0:
            print(f'eight-step {arm} {len(receipts)}/{len(rows)}',flush=True)
    receipt_sha=source.hash_rows(receipts)
    meta=dict(run=run,arm=arm,steps=8,physical=physical,ordered_image_receipts_sha256=receipt_sha)
    bank,sha=feature_bank(folder,pngs,rows,scorer,meta,run,live.evaluator if live is not None else None,sync)
    return bank,dict(feature_sha256=sha,ordered_image_receipts_sha256=receipt_sha,ordered_pngs_sha256=source.hash_rows([digest(p) for p in pngs]))


def latency(rows,run,live,sync):
    path=OUT/'latency.json'
    order=timing_order(rows,CLOCK)
    sessions=OUT/'timing_sessions'
    if not path.is_file():
        require(live is not None,'Missing fresh paired 8/50 timing receipt')
        sessions.mkdir(parents=True,exist_ok=True)
        index=len(list(sessions.iterdir()))
        folder=sessions/str(index)
        folder.mkdir(exist_ok=False)
        samples={k:[] for k in CLOCK}
        for i,row in enumerate(rows[:13]):
            for k in order[row['id']]:
                exclusive()
                live.design['steps']=STEPS[k]
                kind='warmup' if i<3 else 'timed'
                events=folder/k/row['filename']
                image=timed(events,kind,run,lambda:live.image(row),sync)
                require(image.mode=='RGB' and image.size==(1024,1024),'Invalid ordinary timing output')
                if i>=3:
                    sec=read(events/(kind+'-0.json'))['seconds']
                    samples[k].append(dict(id=row['id'],seed=row['seed'],seconds=sec))
                del image
        save(path,dict(run=run,session=index,order=order,warmup=3,timed=10,samples=samples,
                       median_seconds={k:median(s['seconds'] for s in vals) for k,vals in samples.items()}),immutable=True)
    result=read(path)
    validate_timing(result,CLOCK,rows,run,order)
    for i,row in enumerate(rows[:13]):
        kind='warmup' if i<3 else 'timed'
        for k in CLOCK:
            event=read(sessions/str(result['session'])/k/row['filename']/(kind+'-0.json'))
            require(event['run']==run and event['status']=='completed' and event['kind']==kind and event['attempt']==0
                    and np.isfinite(event['seconds']) and event['seconds']>0
                    and (i<3 or event['seconds']==result['samples'][k][i-3]['seconds']),'Mismatched raw timing sample')
    return result['median_seconds']


def accounting(rows,spec,clock,run):
    counts,seconds=Counter(),Counter()
    unknown=[]
    sha=[]
    permitted={r['filename'] for r in rows}
    clocknames={r['filename'] for r in rows[:13]}
    for root in (OUT/'quality',OUT/'timing_sessions'):
        for p in sorted(root.rglob('*.json')):
            parts=p.relative_to(root).parts
            if root.name=='quality' and (len(parts)<2 or parts[1]!='attempts'):
                continue
            e=read(p)
            if root.name=='quality':
                tag='quality8' if e['kind']=='image' else 'score'
                require(parts[0] in NAMES and ((len(parts)==4 and parts[2] in permitted and tag=='quality8')
                            or (len(parts)==3 and e['kind']=='score')),'Unknown eight-step quality event')
            else:
                require(len(parts)==4 and parts[0].isdigit() and parts[1] in CLOCK and parts[2] in clocknames
                        and e['kind'] in ('warmup','timed'),'Unknown timing event')
                tag=e['kind']+'_'+parts[1]
            require(e['run']==run and p.name==e['kind']+'-'+str(e['attempt'])+'.json'
                    and e['status'] in ('started','completed'),'Unrelated attempt in measurement ledger')
            sha.append(digest(p))
            if e['status']=='started':
                unknown.append(str(p.relative_to(OUT)))
            else:
                require(np.isfinite(e['seconds']) and e['seconds']>0,'Unusable operation timing')
                counts[tag]+=1
                seconds[tag]+=e['seconds']
    n=len(rows)*len(NAMES)
    require(counts['quality8']>=n and counts['score']>=len(NAMES) and all(counts[k+'_step'+str(s)]>=m for s in (8,50)
            for k,m in [('warmup',3),('timed',10)]),'Incomplete generation, scoring or timing evidence')
    kept=dict(step8=n,step50=n,step8_timing=13,step50_timing=13)
    calls8=counts['quality8']+counts['warmup_step8']+counts['timed_step8']
    calls50=counts['warmup_step50']+counts['timed_step50']
    return dict(retained_images=kept,new_quality_images=n,reused_quality_images=n,new_timing_calls=26,
                new_completed_denoiser_calls=8*calls8+50*calls50,original_quality_denoiser_calls=n*50,
                new_committed_quality_denoiser_calls=n*8,new_committed_timing_denoiser_calls=13*(8+50),
                new_completed_operations=dict(counts),new_completed_wall_seconds=dict(seconds),
                original_quality_seconds=sum(r['generator_seconds'] for r in spec['history_50'].values()),
                unit_latency_ratio_step8_over_step50=clock['step8']/clock['step50'],unresolved_attempts=unknown,events_sha256=source.hash_rows(sha))


def execute(stage):
    rows,design,gold,real,spec=panel()
    impl=bind(spec)
    if stage=='prepare':
        return
    replay=stage=='verify' or (OUT/'result.json').is_file()
    if stage=='verify':
        require(all((OUT/f).is_file() for f in ('completion.json','result.json','latency.json','execution.json')),'Missing completed fidelity data')
    live=None
    sync=lambda:None
    old_device=read(ORIGIN/'device.json')
    if not replay:
        exclusive()
        require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name(),'Requires a single RTX 5090 SM120')
        torch.backends.cudnn.allow_tf32=design['generator_tf32']['cudnn']
        torch.backends.cuda.matmul.allow_tf32=design['generator_tf32']['matmul']
        device=dict(gpu=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
                    torch_cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
        require(device==old_device,'Historical accelerator or CUDA stack changed')
        live=Campaign(SimpleNamespace(model='dev',output=OUT),dict(design,steps=8),design['source'],'official')
        sync=torch.cuda.synchronize
    else:
        device=read(OUT/'execution.json')['device']
    require(device==old_device and digest(OUT/'official/group_map.json')==digest(ORIGIN/'official/group_map.json')
            and {k:os.environ.get(k) for k in spec['scorer']['blas_thread_environment']}==spec['scorer']['blas_thread_environment'],
            'Incompatible device, native family assignments or scoring libraries')
    execution=dict(device=device,implementation_sha256=digest(OUT/'implementation.json'),protocol_sha256=digest(OUT/'protocol.json'),
                   original_design_sha256=digest(ORIGIN/'design.json'),physical=impl['physical'],source=spec['source'],
                   ordered_rows_sha256=spec['ordered_rows_sha256'],embeddings=spec['ordered_embeddings_sha256'],
                   references=spec['real_sha256'],generation=spec['model_conditions'],feature_policy=spec['scorer'])
    save(OUT/'execution.json',execution,immutable=True)
    run=digest(OUT/'execution.json')
    banks,recs={},{}
    for arm in NAMES:
        if live is not None:
            install(live,arm,impl['physical'][arm])
        banks[arm],recs[arm]=quality(rows,arm,run,spec['scorer'],impl['physical'][arm],live,sync)
    if live is not None:
        install(live,'center',impl['physical']['center'])
    clock=latency(rows[:13],run,live,sync)
    results=evaluate(banks,gold,real,rows,spec)
    report=dict(n=len(rows),run=run,protocol_sha256=impl['protocol_sha256'],implementation_sha256=execution['implementation_sha256'],
                feature_sha256={k:r['feature_sha256'] for k,r in recs.items()},quality_receipts=recs,
                original_features_sha256={a:r['files']['features.npz'] for a,r in spec['history_50'].items()},real_sha256=spec['real_sha256'],
                median_seconds=clock,latency_sha256=digest(OUT/'latency.json'),cost=accounting(rows,spec,clock,run),**results)
    if replay:
        close(read(OUT/'result.json'),report)
    else:
        save(OUT/'result.json',report,immutable=True)
    save(OUT/'completion.json',dict(status='measured',n=len(rows),screen_qualified=report['screen_qualified'],run=run,
         result_sha256=digest(OUT/'result.json'),latency_sha256=report['latency_sha256'],new_quality_images=report['cost']['new_quality_images'],
         reused_quality_images=report['cost']['reused_quality_images'],new_timing_calls=26),immutable=True)
    print('screen_qualified',report['screen_qualified'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','run','verify'))
    stage=parser.parse_args().stage
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(stage)
