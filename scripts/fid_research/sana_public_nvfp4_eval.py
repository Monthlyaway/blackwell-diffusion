"""Matched ordinary FID400 and latency for a released third-party SANA NVFP4 checkpoint."""
import argparse
from collections import Counter
import csv
import fcntl
import hashlib
from importlib.metadata import distribution, version
from io import StringIO
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from atomic_metadata import atomic_write_text
from blackwell_quant.runtime import model_path, pipeline_class
from compare_flux_supervisors import read_feature
import download_sana_public_nvfp4 as release
import sana_joint400 as joint

scope, study = joint.scope, joint.parent
read, record, digest, require = joint.read, joint.record, joint.digest, joint.require
ROOT = scope.ROOT
OUT = ROOT / 'results/sana/public_nvfp4_baseline_v1'
PUBLIC = 'public_nvfp4'
CONTROLS = ('bf16', 'bf16_text_kv', 'baseline', 'image_fid')
ARMS = [PUBLIC, *CONTROLS]
LABELS = {PUBLIC:'Public SVDQ NVFP4', 'bf16':'BF16', 'bf16_text_kv':'BF16 text K/V',
          'baseline':'Native SVD32', 'image_fid':'FID-selected K'}


def freeze(path, value):
    if path.exists():
        require(read(path) == value, f'Changed binding at {path}')
    else:
        record(path, value, immutable=True)


def release_identity():
    receipt = read(OUT/'weights.json')
    require(receipt['repo'] == release.REPO and receipt['revision'] == release.REV and
            set(receipt['files']) == set(release.FILES), 'Wrong release or file set')
    scope_evidence=receipt['scope']
    expected={'blocks':20,'rank':32,'microscale_group_size':16,'packed_groups':140,'pag_disabled_active_groups':120,
              'pag_only_groups':20,'cross_attention_kv':'BF16','outer_loaded':'BF16'}
    require(all(scope_evidence[k]==v for k,v in expected.items()) and
            receipt['comparison']['effective_ff_width']=={'local':5632,'public_native':5632}, 'Unmatched release precision or coverage')
    for filename,sha in receipt['source_sha256'].items():
        require(digest(ROOT/filename)==sha, f'Weight inspection source changed at {filename}')
    files = {}
    for name, (size, sha) in release.FILES.items():
        release.verify(release.MODELDIR/name)
        item = receipt['files'][name]
        require((item['bytes'],item['sha256']) == (size,sha), f'Wrong receipt for {name}')
        files[name] = sha
    return study.objhash(dict(repo=release.REPO, revision=release.REV, files=files))


def wheel_sources():
    dist = distribution('nunchaku')
    require(dist.version == '1.0.2+torch2.7', 'Different Nunchaku release')
    paths = [p for p in dist.files if str(p) in ('nunchaku/models/transformers/transformer_sana.py',
             'nunchaku/models/transformers/utils.py','nunchaku/utils.py') or
             (str(p).startswith('nunchaku/_C.') and str(p).endswith('.so'))]
    require(len(paths)==4, 'Incomplete Nunchaku directory-loader or extension fingerprint')
    return {str(p):digest(dist.locate_file(p)) for p in paths}


def prepare():
    manifest = scope.PARENT/'confirm400.json'
    rows = read(manifest)
    end = read(joint.OUT/'completion.json')
    donor = read(joint.OUT/'confirmation.json')
    sel = read(joint.OUT/'selection.json')
    execution = read(joint.OUT/'execution.json')
    spec = read(scope.OUT/'protocol.json')
    impl = read(scope.PARENT/'fid_implementation.json')
    require(end['status']=='measured' and end['n']==donor['n']==len(rows)==400 and
            end['confirmation_sha256']==digest(joint.OUT/'confirmation.json') and
            end['run']==donor['run']==digest(joint.OUT/'execution.json') and
            end['selection_sha256']==execution['selection_sha256']==digest(joint.OUT/'selection.json') and
            end['latency_sha256']==donor['latency_sha256']==digest(joint.OUT/'latency.json') and
            spec['scorer']==impl['scorer']==study.policy() and
            digest(manifest)==donor['manifest_sha256']==sel['manifest_sha256']==spec['manifest_sha256'] and
            study.objhash(rows)==sel['ordered_rows_sha256']==execution['ordered_rows_sha256'] and
            sorted(Counter(r['category'] for r in rows).values())==[40]*10 and
            len({r['id'] for r in rows})==len({r['filename'] for r in rows})==400 and
            all(sel['roles'][a]==a for a in CONTROLS) and sel['gains']['image_fid']==[1.,0.] and
            spec['parent_implementation_sha256']==digest(scope.PARENT/'fid_implementation.json'),
            'Unmatched completed SANA development cohort, scorers or selected physical controls')
    settings = {k:spec['settings'][k] for k in ('resolution','steps','guidance','batch_size')}
    require(settings==dict(resolution=1024,steps=20,guidance=4.5,batch_size=1), 'Unmatched generation settings')
    binding = {k:execution[k] for k in ('gpu','references_sha256','embeddings_sha256')}
    require(binding['references_sha256']==spec['real_sha256']==study.objhash([digest(Path(r['reference_image'])) for r in rows]) and
            binding['embeddings_sha256']==joint.masked.embedding_hash(rows),'Different reference JPEGs or cached embeddings')
    for name, expected in impl['model_files_sha256'].items():
        require(digest(model_path('sana')/name)==expected, f'Changed local SANA component {name}')
    require(study.state_fingerprint(ROOT/read(study.CONFIG)['state_dir'])==impl['state_fingerprint'], 'Different custom packed weights')
    physical = {PUBLIC:release_identity(), **{a:sel['physical'][a] for a in CONTROLS}}
    require(all(physical[a]==execution['physical'][a] for a in CONTROLS) and len(set(physical.values()))==len(ARMS),
            'Repeated or unmatched physical control')
    donor_selection = {**sel,'arms':list(CONTROLS)}
    coverage = {a:sel['coverage'][a] for a in CONTROLS}
    coverage[PUBLIC] = dict(logical_linear_or_pointwise=200, native_logical_projections=160, bf16_text_kv=40,
                            native_fused_gemms_per_block=6, blocks=20, pag=False,
                            mlp_ratio=2.5, configured_inner_width=5600, padded_execution_width=5632,
                            custom_mlp_ratio=2.5145, custom_inner_width=5632,
                            comparison='Whole released checkpoint and fused runtime. Its native self-attention disables the released nonzero output bias. See weights.json for the elementwise local comparison.')
    protocol = dict(model='SANA-1.6B', panel='previously evaluated joint400 development cohort', n=400,
                    arms=ARMS, settings=settings, gen_tf32=spec['gen_tf32'], scorer=spec['scorer'], physical=physical,
                    repo=release.REPO, revision=release.REV, weights_sha256=digest(OUT/'weights.json'),
                    ordered_rows_sha256=study.objhash(rows), manifest_sha256=digest(manifest), **binding,
                    donor_completion_sha256=digest(joint.OUT/'completion.json'), coverage=coverage,
                    selection='Fixed whole-checkpoint comparison. All arms reported regardless of score.',
                    quality='Only public weights generate 400 new ordinary images. Reuse four matched ordinary donor feature banks.',
                    comparison='Each control minus public FID. Ten paired category-balanced delete-groups and approximate t(9) sensitivity intervals.',
                    timing='One new shuffled interleaved session, same first 13 cached prompts per arm, 3 warmups and 10 synchronized samples. Cached embedding to PIL, excludes load/arm switch and disk output.')
    freeze(OUT/'protocol.json', protocol)
    files = [Path(__file__),Path(joint.__file__),Path(scope.__file__),Path(study.__file__),Path(joint.shared.__file__),
             Path(release.__file__),ROOT/'src/blackwell_quant/runtime.py',ROOT/'scripts/fid_research/pixart_kv_fid_search.py',
             ROOT/'scripts/search_fid_features.py']
    ex = dict(protocol_sha256=digest(OUT/'protocol.json'), wheel_files=wheel_sources(),
              nunchaku=version('nunchaku'), torch=str(torch.__version__), diffusers=version('diffusers'),
              source_sha256={str(p.resolve().relative_to(ROOT)):digest(p) for p in files},
              physical=physical, ordered_rows_sha256=protocol['ordered_rows_sha256'], **binding)
    freeze(OUT/'execution.json',ex)
    return rows,protocol,donor_selection,impl,donor


def load_public():
    from nunchaku import NunchakuSanaTransformer2DModel
    from nunchaku.models.transformers.transformer_sana import NunchakuSanaTransformerBlocks
    transformer = NunchakuSanaTransformer2DModel.from_pretrained(
        str(release.MODELDIR), precision='fp4',torch_dtype=torch.bfloat16,device='cuda',pag_layers=[],local_files_only=True)
    pipe = pipeline_class('sana').from_pretrained(model_path('sana'), transformer=transformer,
            text_encoder=None,tokenizer=None,variant='bf16',torch_dtype=torch.bfloat16,local_files_only=True).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    require(len(transformer.transformer_blocks)==1 and isinstance(transformer.transformer_blocks[0],NunchakuSanaTransformerBlocks)
            and transformer.dtype==transformer.transformer_blocks[0].dtype==pipe.vae.dtype==torch.bfloat16 and
            transformer.config.num_layers==20 and transformer.config.mlp_ratio==2.5 and
            type(pipe.scheduler).__name__=='DPMSolverMultistepScheduler', 'Unexpected external model or pipeline')
    transformer.eval().requires_grad_(False)
    pipe.vae.eval().requires_grad_(False)
    return pipe


class Deployment:
    def __init__(self, public, controls=None):
        self.public, self.controls, self.current = public, controls, None

    def activate(self, arm):
        require(arm in ARMS,'Unknown SANA arm')
        if arm != PUBLIC:
            self.controls.activate(arm)
        self.current=arm

    def image(self,arm,row):
        require(self.current==arm, 'Wrong active checkpoint')
        if arm == PUBLIC:
            return study.generate_one(self.public,'sana',row,1024,20)
        return self.controls.image(arm,row)


def kernel_summary(names):
    kernels = Counter(name for name in names if 'gemm_w4a4_fp4_kernel' in name)
    int4 = [name for name in names if 'gemm_w4a4_kernel' in name]
    litela = sum(count for name,count in kernels.items() if 'EpilogueLiteLA' in name)
    require(sum(kernels.values())==120 and litela==20 and not int4,
            f'First denoising call has {sum(kernels.values())} native FP4 GEMMs, {litela} FP4 LiteLA projections, {len(int4)} INT4 GEMMs; expected 120, 20, 0')
    return dict(fp4_gemm_launches=120,fp4_litela_launches=20,int4_gemm_launches=0,fp4_kernel_counts=dict(sorted(kernels.items())))


def smoke_worker(row,run):
    from torch.profiler import profile, ProfilerActivity
    print('Loading pinned public transformer',flush=True)
    pipe = load_public()
    block = pipe.transformer.transformer_blocks[0]
    item = torch.load(ROOT/'artifacts/embeddings/sana'/(study.encoder_cache_key(row)+'.pt'),map_location='cpu',weights_only=True)
    kwargs = item['kwargs']
    cfg_mask = torch.cat([kwargs['negative_prompt_attention_mask'],kwargs['prompt_attention_mask']]).bool()
    cfg_text = torch.cat([kwargs['negative_prompt_embeds'],kwargs['prompt_embeds']])
    require(tuple(cfg_mask.shape)==(2,300) and tuple(cfg_text.shape)==(2,300,2304) and (cfg_mask.sum(1)>0).all()
            and not torch.equal(cfg_text[0],cfg_text[1]), 'Missing cached CFG branches')
    calls, predictions, trace = [], [], {}
    profiler = profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA])

    def conditioning(_, args, inputs):
        require(torch.equal(args[0][0],args[0][1]) and
                torch.equal(inputs['encoder_hidden_states'].cpu(),cfg_text) and
                torch.equal(inputs['encoder_attention_mask'].cpu().bool(),cfg_mask), 'CFG input does not match the cached negative/positive pair')

    def enter(_,args):
        x,_,cond,mask,t,h,w = args
        require(x.dtype==cond.dtype==torch.bfloat16 and x.shape==(2,1024,2240) and (h,w)==(32,32) and
                tuple(cond.shape)==(*cfg_mask.shape,2240) and torch.equal((mask[:,0]>-9000).cpu(),cfg_mask)
                and all(v.isfinite().all().item() for v in (x,cond,t)), 'Incorrect native CFG branches, shape or nonfinite input')
        if not calls:
            print('Entering first complete 20-block native denoising call',flush=True)
            profiler.start()

    def leave(_,args,output):
        if not calls:
            torch.cuda.synchronize()
            profiler.stop()
            names=[e.name for e in profiler.events() if e.device_type==torch.autograd.DeviceType.CUDA]
            trace.update(kernel_summary(names))
        require(output.shape==args[0].shape and output.dtype==torch.bfloat16 and output.isfinite().all().item(),
                'Nonfinite or malformed native block output')
        calls.append(float(output.float().abs().amax()))

    def prediction(_,args,output):
        value=output[0]
        require(value.shape==(2,32,32,32) and value.isfinite().all().item(), 'Nonfinite denoising prediction')
        predictions.append(float(value.float().abs().amax()))

    handles=[pipe.transformer.register_forward_pre_hook(conditioning,with_kwargs=True),
             block.register_forward_pre_hook(enter),block.register_forward_hook(leave),
             pipe.transformer.register_forward_hook(prediction)]
    try:
        image=study.generate_one(pipe,'sana',row,1024,20)
    finally:
        for handle in handles:
            handle.remove()
    pixels=np.asarray(image)
    require(len(calls)==len(predictions)==20 and image.mode=='RGB' and pixels.shape==(1024,1024,3)
            and pixels.dtype==np.uint8 and (np.ptp(pixels,axis=(0,1))>0).all(), 'Incomplete native trajectory or constant RGB')
    record(OUT/'smoke.json',dict(status='passed',run=run,id=row['id'],seed=row['seed'],calls=len(calls),
           cfg_active_tokens=cfg_mask.sum(1).tolist(),block_absmax=calls,prediction_absmax=predictions,
           rgb_min=pixels.min((0,1)).tolist(),rgb_max=pixels.max((0,1)).tolist(),
           rgb_bytes_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),**trace),immutable=True)


def checked_smoke(row,run):
    proof=read(OUT/'smoke.json')
    require((proof['status'],proof['run'],proof['id'],proof['seed'],proof['calls'])==('passed',run,row['id'],row['seed'],20),
            'Missing matched native smoke')
    names=[name for name,n in proof['fp4_kernel_counts'].items() for _ in range(n)]
    require(all(proof[k]==v for k,v in kernel_summary(names).items()) and len(proof['cfg_active_tokens'])==2 and
            all(0<c<=300 for c in proof['cfg_active_tokens']) and len(proof['rgb_min'])==len(proof['rgb_max'])==3 and
            all(len(proof[k])==20 and np.isfinite(proof[k]).all() for k in ('block_absmax','prediction_absmax')) and
            all(0<=lo<hi<=255 for lo,hi in zip(proof['rgb_min'],proof['rgb_max'],strict=True)), 'Invalid native smoke evidence')
    return digest(OUT/'smoke.json')


def smoke(row,run):
    if not (OUT/'smoke.json').exists():
        log=OUT/'smoke.log'
        with log.open('wb') as stream:
            child=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'_smoke_worker'],
                                 stdout=stream,stderr=subprocess.STDOUT)
        if child.returncode:
            record(OUT/'smoke_failure.json',dict(status='smoke_failed',run=run,returncode=child.returncode,
                   log_sha256=digest(log),tail=log.read_text(errors='replace').splitlines()[-25:]))
            raise RuntimeError(f'Public checkpoint smoke exit {child.returncode}; see {log}')
    return checked_smoke(row,run)


def donor_bank(arm, rows, protocol, donor, real):
    proof=donor['sources'][arm]
    path=ROOT/proof['feature']
    folder=path.parent.parent
    source=path.stem
    expected=(scope.OUT/'ordinary',arm) if arm in scope.NEW else (scope.PARENT/'confirm400','k0_v0' if arm=='baseline' else 'k4_v0')
    require((folder,source)==expected, 'Unexpected donor path or arm')
    execution_path=(scope.OUT if arm in scope.NEW else folder)/'execution.json'
    execution=read(execution_path)
    require(proof['run']==digest(execution_path) and protocol['physical'][arm]==execution['physical'][source] and
            all(execution[k]==protocol[k] for k in ('ordered_rows_sha256','references_sha256','embeddings_sha256')), 'Donor lineage mismatch')
    png_hashes=[digest(folder/'images'/source/(r['filename']+'.png')) for r in rows]
    features,_=read_feature(path,rows,proof['sha256'],dict(protocol['scorer'],run=proof['run'],source=source,image_hashes=png_hashes))
    ref=path.parent/'reference.npz'
    jpeg_hashes=[digest(Path(r['reference_image'])) for r in rows]
    old,_=read_feature(ref,rows,donor['reference_sources'][str(ref.relative_to(ROOT))],
                       dict(protocol['scorer'],run=proof['run'],source='reference',image_hashes=jpeg_hashes))
    require(features.dtype==np.float32 and np.array_equal(old,real), 'Different reference features or donor precision')
    return features


def comparison_rows(report):
    output=[]
    for arm in ARMS:
        terms=report['scores'][arm]
        c=report['contrasts'][arm+'_minus_'+PUBLIC] if arm!=PUBLIC else {}
        output.append(dict(arm=arm,label=LABELS[arm],fid=terms['fid'],median_seconds=report['median_seconds'][arm],
                           delta_vs_public=c.get('delta'),interval_low=(c.get('approximate_t95') or [None,None])[0],
                           interval_high=(c.get('approximate_t95') or [None,None])[1]))
    return output


def figures(report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=comparison_rows(report)
    stream=StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(data[0]))
    writer.writeheader()
    writer.writerows(data)
    atomic_write_text(OUT/'fid_latency.csv',stream.getvalue())
    fig,ax=plt.subplots(figsize=(6.3,3.8),layout='constrained')
    for row,marker in zip(data,('D','s','^','o','P'),strict=True):
        ax.scatter(row['median_seconds'],row['fid'],label=row['label'],marker=marker,s=58)
    ax.set(xlabel='Median latency (s/image)',ylabel='MJHQ Clean-FID400',title='SANA-1.6B · RTX 5090 · 1024 px · 20 steps')
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(OUT/'fid_latency.png',dpi=180)
    plt.close(fig)


def evaluate(stage):
    rows,protocol,sel,impl,donor=prepare()
    run=digest(OUT/'execution.json')
    if stage=='prepare':
        return
    if stage=='_smoke_worker':
        joint.shared.device_binding('public smoke',rows,{k:protocol[k] for k in ('gpu','references_sha256','embeddings_sha256')})
        smoke_worker(rows[0],run)
        return
    if stage=='smoke':
        return smoke(rows[0],run)
    smoke_sha=checked_smoke(rows[0],run)
    verify=stage=='verify' or (OUT/'confirmation.json').is_file()
    live=None
    if not verify:
        joint.shared.device_binding('public ordinary',rows,{k:protocol[k] for k in ('gpu','references_sha256','embeddings_sha256')})
        live=Deployment(load_public())
    fresh,observed=study.measure(OUT/'ordinary',rows,[PUBLIC],run,protocol['scorer'],live)
    if not verify and not (OUT/'latency.json').exists():
        from sana_masked_kv_proposal import load_proposals
        original=load_proposals()
        live.controls=scope.Deployment(sel,original,original,impl)
        require(live.controls.coverage=={a:protocol['coverage'][a] for a in CONTROLS}, 'Mismatched donor deployment')
        torch.cuda.empty_cache()
    require(not verify or (OUT/'latency.json').is_file(),'Missing matched timing receipt')
    seconds=study.benchmark(OUT,live,rows,ARMS,run)
    ref=fresh.pop('reference')
    banks={PUBLIC:fresh[PUBLIC],**{a:donor_bank(a,rows,protocol,donor,ref) for a in CONTROLS}}
    labels=study.groups(rows)
    summary=scope.statistics(banks,ref,labels)
    require(joint.masked.close_scores({a:donor['scores'][a] for a in CONTROLS},{a:summary['scores'][a] for a in CONTROLS}),
            'Recomputed control FIDs differ from the frozen donors')
    result=dict(n=400,new_images=400,run=run,smoke_sha256=smoke_sha,protocol_sha256=digest(OUT/'protocol.json'),
                physical=protocol['physical'],coverage=protocol['coverage'],group_assignments_sha256=study.objhash(labels.tolist()),
                manifest_sha256=protocol['manifest_sha256'],median_seconds=seconds,latency_sha256=digest(OUT/'latency.json'),
                ordinary=observed,donors={a:donor['sources'][a] for a in CONTROLS},**summary)
    path=OUT/'confirmation.json'
    if verify:
        previous=read(path)
        require(set(result)==set(previous) and all(previous[k]==v for k,v in result.items() if k not in (*summary,'ordinary')) and
                joint.masked.same_report(previous['ordinary'],observed) and joint.masked.close_scores(previous['scores'],summary['scores']) and
                set(previous['contrasts'])==set(summary['contrasts']), 'Changed FID, timing or source provenance')
        scope.upstream.check_contrast(summary['deleted_fids'],previous['deleted_fids'])
        for key,contrast in summary['contrasts'].items():
            saved=previous['contrasts'][key]
            require((saved['candidate'],saved['control'])==(contrast['candidate'],contrast['control']), 'Changed pair orientation')
            scope.upstream.check_contrast({k:v for k,v in contrast.items() if k not in ('candidate','control')},
                                          {k:v for k,v in saved.items() if k not in ('candidate','control')})
    else:
        record(path,result,immutable=True)
    if stage=='run':
        figures(read(path))
    receipt=dict(status='measured',n=400,run=run,confirmation_sha256=digest(path),latency_sha256=result['latency_sha256'],
                 table_sha256=digest(OUT/'fid_latency.csv'),figure_sha256=digest(OUT/'fid_latency.png'))
    if stage=='verify':
        require(read(OUT/'completion.json')==receipt,'Unpublished or changed public baseline')
    else:
        freeze(OUT/'completion.json',receipt)
    return read(path)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','smoke','run','verify','_smoke_worker'))
    stage=parser.parse_args().stage
    if stage=='_smoke_worker':
        evaluate(stage)
    else:
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/'.eval.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            evaluate(stage)
