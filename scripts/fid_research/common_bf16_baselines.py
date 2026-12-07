"""One sealed common-FID5000 full-transformer BF16 point per PixArt, SANA and FLUX schnell."""
import argparse
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
from importlib.metadata import version
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch

from atomic_metadata import atomic_write_text
from blackwell_quant.evaluation import ImageEvaluator
from blackwell_quant.runtime import ROOT, embedding_provenance, encode_manifest, generate_one, load_pipeline
import pixart_final_native_fid as pix
import pixart_kv_fid_search as images
import unified_sana_flux_final5000 as native
from search_fid_features import cache_features, digest, fid_terms
from search_flux_gains import save

read, require, proof, frozen = native.read, native.require, native.proof, native.frozen
PARENTS = dict(pixart=pix.OUT, sana=native.sana.OUT, flux=native.flux.OUT)
STEPS = dict(pixart=20, sana=20, flux=4)
TIMED = dict(pixart=native.flux.MANIFEST, **native.TIMED)
PANEL = '8855ebb89b493ec9279582936b744c522e935e348972731733ea15778c6a6a2f'
INCEPTION = 'f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4'
ARM = 'bf16'


def out(model):
    return PARENTS[model].parent/'common_bf16_final5000_v1'


def parent_spec(model):
    spec = read(PARENTS[model]/'protocol.json')
    return spec.get('design', spec)


def physical(model):
    spec = parent_spec(model)
    base = ROOT/'artifacts/models'/model
    source = ROOT/'results'/model/'search1024/bf16/config.json'
    cfg = read(source)
    expected = spec['control_configs']['bf16'] if model == 'pixart' else spec['bf16_source_sha256']
    require(digest(source) == expected and cfg['execution_kind'] == ARM and cfg['model'] == model
            and cfg['state_dir'] is None and cfg['native_checkpoint'] is None and cfg['state_fingerprint'] is None
            and (cfg['batch_size'],cfg['resolution'],cfg['denoising_steps']) == (1,1024,STEPS[model])
            and cfg['encoder_provenance'] == embedding_provenance(model), 'Full BF16 source or embeddings changed')
    for name, sha in cfg['runtime_sha256'].items():
        require(digest(ROOT/'src/blackwell_quant'/name) == sha, 'Changed runtime '+name)
    if model == 'pixart':
        weights = read(ROOT/'results/pixart/fid_kid_scope_baselines400_v1/implementation.json')['model_files']
    elif model == 'sana':
        weights = spec['source_assets']
    else:
        weights = {**read(native.flux.SEARCH/'design.json')['base_component_hashes'],
                   **{'transformer/'+k:v for k,v in spec['bf16_transformer_sha256'].items()}}
    for name, sha in weights.items():
        require(digest(base/name) == sha, 'Changed BF16 component '+str(base/name))
    return dict(execution_kind=ARM, source_config=proof(source), component_sha256=dict(weights, **{'model_index.json':digest(base/'model_index.json')}),
                encoder_sha256=cfg['encoder_provenance']['sha256'], encoder_override=cfg['encoder_provenance']['encoder_override'],
                scheduler=read(base/'scheduler/scheduler_config.json')['_class_name'],
                transformer_dtype='bfloat16', native_projections=0)


def plan(model):
    require(digest(native.COMMON) == native.POLICY and digest(native.flux.MANIFEST) == PANEL, 'Changed common protocol')
    rows = native.flux.final_rows()
    timed = read(TIMED[model])[:13]
    phys = physical(model)
    scorer = images.policy()
    require(scorer['weights'] == INCEPTION and scorer['mode'] == 'clean' and scorer['tf32'] is False and
            (scorer['device'],scorer['batch_size']) == ('cuda',8), 'Changed canonical Inception settings')
    files = [Path(__file__).resolve(), Path(images.__file__), Path(native.__file__), Path(pix.__file__),
             Path(pix.controls.__file__), Path(native.MODELS['sana'].__file__), Path(native.MODELS['flux'].__file__),
             Path(__file__).with_name('pixart_scope_baselines400.py'), ROOT/'scripts/search_fid_features.py',
             ROOT/'scripts/single_image_io.py', ROOT/'scripts/paired_fid_sensitivity.py',
             ROOT/'src/blackwell_quant/evaluation.py', ROOT/'scripts/benchmark_frozen_runs.py']
    files.extend(Path(__file__).with_name(name+'.py') for name in
                 ('pixart_fid_kid_panel400','confirm_pixart_terminal','pixart_bias_search','pixart_last_step_paired2000',
                  'compare_flux_supervisors','direct_fid_query_cost','sana_radius_supervisor','fit_stable_search',
                  'search_flux_gains','flux_dev_final5000'))
    data = dict(model=model,method=ARM,n=5000,steps=STEPS[model],resolution=1024,guidance=0. if model=='flux' else 4.5,
                max_sequence_length=256 if model=='flux' else None,batch_size=1,protocol_family=proof(native.COMMON),
                panel=proof(native.flux.MANIFEST),ordered_rows_sha256=native.flux.row_hash(rows),timing_manifest=proof(TIMED[model]),
                timing_rows=[{'id':r['id'],'filename':r['filename'],'seed':r['seed']} for r in timed],
                parent_protocol=proof(PARENTS[model]/'protocol.json'),physical=phys,
                implementation={str(f.relative_to(ROOT)):digest(f) for f in files}, scorer=scorer,
                feature_packages={k:version(k) for k in ('torch','torchvision','diffusers','transformers','clean-fid','numpy','scipy','pillow')},
                reference_archive=read(ROOT/'artifacts/data/image_assets.json')['files'][0]['sha256'],
                route='Wait for sealed parent. Inherit its complete authenticated BF16 arm if measured. After a closed gate generate one fixed BF16 arm.',
                endpoint='Clean empirical 2048D image FID against the same 5000 real JPEGs. No selection on this cohort. Original checkpoint, scheduler, cached embeddings, per-row CPU generator, one RGB PNG per seed.',
                timing='RTX 5090 batch one, three warmups and ten synchronized complete generator calls including cached embedding load, denoising, VAE and PIL. Exclude model loading, text encoding, PNG I/O and scoring.',
                generator_tf32=dict(matmul=False,cudnn=True))
    return data, rows, timed


def gate(model, timed):
    root = PARENTS[model]
    marker = root/'completion.json'
    if not marker.is_file():
        raise FileNotFoundError('Waiting for the registered final gate '+str(marker))
    end = read(marker)
    if model == 'pixart':
        with patch.object(pix, 'record', frozen):
            winner = pix.choose()
        require(end['selection_sha256'] == digest(root/'selection.json') and end['winner'] == winner, 'Changed PixArt choice')
        expected = ('measured',5000) if winner else ('not_advanced',0)
        require((end['status'],end['count']) == expected, 'PixArt BF16 route conflicts with parent')
        if not winner:
            require(not any((root/k).exists() for k in ('design.json','bf16','real.npz')), 'Closed PixArt parent contains final measurements')
    else:
        decision, scores = native.gate(model, parent_spec(model), timed)
        if end['status'] == 'measured':
            require(ARM in scores, 'Measured parent omitted its registered full BF16 arm')
        return end, decision
    return end, None


def check_clock(seconds, med):
    require(len(seconds) == 10 and all(type(v) in (float,int) and np.isfinite(v) and v>0 for v in seconds)
            and median(seconds) == med, 'Invalid ten-call BF16 latency')
    return list(seconds)


def relative(path):
    return str(path.relative_to(ROOT))


def finish(model, status, features, real, matrix, value, clock, seconds, traces):
    require(np.isfinite(value),'Nonfinite image FID')
    return dict(model=model,method=ARM,status=status,n=5000,steps=STEPS[model],resolution=1024,panel_sha256=PANEL,
                protocol_sha256=digest(out(model)/'protocol.json'),fid=float(value),seconds=seconds,
                timing_session=relative(clock)+'@'+digest(clock),timing_source=relative(clock),timing_sha256=digest(clock),
                feature_path=relative(features),features_sha256=digest(features),reference_path=relative(real),
                reference_sha256=digest(real),real_matrix_dtype='float32',real_matrix_sha256=native.array_hash(matrix),
                physical=read(out(model)/'protocol.json')['physical'],parent=proof(PARENTS[model]/'completion.json'),
                new_quality_images=0 if status=='inherited' else 5000,source=traces)


def image_paths(folder, rows):
    return [folder/(r['filename']+'.png') for r in rows]


def real_paths(rows):
    return [Path(r['reference_image']) for r in rows]


def read_bank(path,rows,expected,fields,paths):
    matrix = native.sana.picture_features(path,rows,expected,fields,paths)
    native.array_hash(matrix)
    return matrix


def pixart_embedding_hash(rows):
    # The terminal producer hashes concatenated raw digest bytes, unlike the SANA/FLUX JSON-list format.
    accum = hashlib.sha256()
    cache = ROOT/'artifacts/embeddings/pixart'
    for row in rows:
        accum.update(bytes.fromhex(digest(cache/(native.sana.encoder_cache_key(row)+'.pt'))))
    return accum.hexdigest()


def inherited(model, spec, rows, timed, end, decision):
    root = PARENTS[model]
    selection = digest(root/'selection.json')
    design = read(root/'design.json')
    if model == 'pixart':
        folder = root/ARM
        src = read(folder/'fid.json')
        config, clock = folder/'config.json', folder/'latency.json'
        run = digest(root/'design.json')
        ref = root/'real.npz'
        require(design['selection_sha256'] == selection and design['archive_sha256'] == spec['reference_archive']
                and design['embeddings_sha256'] == pixart_embedding_hash(rows) and design['model'] == model
                and design['scoring'] == spec['scorer'] and '5090' in design['gpu'] and design['winner'] == end['winner'],
                'Invalid inherited PixArt deployment')
        require(read(config) == dict(design_sha256=run,arm=ARM,state_fingerprint=None,execution_kind=ARM)
                and read(folder/'manifest.json') == rows and src['design_sha256'] == run and src['n']==5000,
                'Invalid inherited PixArt BF16 identity')
        real = read_bank(ref,rows,digest(ref),dict(spec['scorer'],source='MJHQ'),real_paths(rows))
        feature = folder/'features.npz'
        gen = read_bank(feature,rows,src['features_sha256'],dict(spec['scorer'],config_sha256=digest(config)),
                        image_paths(folder/'images',rows))
        native.quality_seconds(folder/'samples.jsonl',rows)
        latency = read(clock)
        require((latency['design_sha256'],latency['warmup'],latency['batch_size']) == (run,3,1),
                'Wrong PixArt timing source')
        seconds = check_clock(latency['seconds'],latency['median_seconds'])
        parent = end['controls'][ARM]
        value = fid_terms(gen,real)['fid']
        require(abs(value-src['fid']) < 1e-7 and parent['fid'] == src['fid'] and
                (parent['features_sha256'],parent['median_seconds']) == (digest(feature),median(seconds)),
                'Wrong PixArt parent BF16 measurement')
        traces = dict(config=proof(config),quality=proof(folder/'fid.json'),samples=proof(folder/'samples.jsonl'),
                      design=proof(root/'design.json'),selection=proof(root/'selection.json'))
    else:
        prior = parent_spec(model)
        native.check_design(model,root,rows,timed,prior,decision,[])
        ref = native.ref_path(model,root)
        report = read(root/'confirmation.json')
        real = read_bank(ref,rows,report['reference_sha256'],dict(prior['feature_policy'],source='real MJHQ'),real_paths(rows))
        kind,gains = native.role_info(model,ARM,decision)
        traces = native.read_arm(model,root,ARM,gains,kind,rows,timed,prior,design,real,digest(ref),selection,report['scores'][ARM])
        value = traces['fid']
        clock = ROOT/traces['timing_source']
        feature = ROOT/traces['feature_path']
        published = read(root/'latency.json')['measurements'][ARM]
        require(traces['samples'] == published['samples'] and traces['median_seconds'] == published['median_seconds'],
                'Inherited raw and published timing differ')
        seconds = check_clock([s['seconds'] for s in traces['samples']],traces['median_seconds'])
    return finish(model,'inherited',feature,ref,real,value,clock,seconds,traces)


class BF16Pipeline:
    def __init__(self,model):
        self.model = model
        self.pipe = load_pipeline(model)
        transformer = self.pipe.transformer
        require(all(p.dtype==torch.bfloat16 for p in transformer.parameters() if p.is_floating_point())
                and not any('nunchaku' in type(m).__module__ for m in transformer.modules()), 'Unexpected full BF16 transformer')
        self.pipe.transformer.eval()
        self.pipe.vae.eval()

    def activate(self,arm):
        require(arm==ARM,'Unexpected supplemental arm')

    def image(self,arm,row):
        self.activate(arm)
        return generate_one(self.pipe,self.model,row,1024,STEPS[self.model])


def execution(model,rows,timed):
    return dict(protocol_sha256=digest(out(model)/'protocol.json'),parent=proof(PARENTS[model]/'completion.json'),
                embeddings_sha256=native.embedding_hash(model,rows+timed),hardware='NVIDIA GeForce RTX 5090 (SM120)',
                steps=STEPS[model],batch=1,transformer_dtype='bfloat16',method=ARM)


def fresh(model,spec,rows,timed,generate):
    folder = out(model)
    if generate:
        native.flux.exclusive()
        require(torch.cuda.get_device_capability()==(12,0) and '5090' in torch.cuda.get_device_name(), 'Expected RTX 5090')
        torch.backends.cuda.matmul.allow_tf32 = spec['generator_tf32']['matmul']
        torch.backends.cudnn.allow_tf32 = spec['generator_tf32']['cudnn']
        torch.set_num_threads(4)
        encode_manifest(model,rows+timed,encoder_override=spec['physical']['encoder_override'])
    ex = execution(model,rows,timed)
    exfile = folder/'execution.json'
    if generate:
        if not exfile.exists():
            native.check_empty(folder,{'README.md','protocol.json','.lock'})
        save(exfile,ex,immutable=True)
    else:
        frozen(exfile,ex)
    run = digest(exfile)
    deployment = BF16Pipeline(model) if generate else None
    receipts = []
    for i,row in enumerate(rows,1):
        receipts.append(images.row_images(folder,row,[ARM],run,deployment))
        if generate and i%100 == 0:
            print(model,ARM,i,'/',len(rows),flush=True)
    clock = folder/'latency.json'
    if generate:
        images.benchmark(folder,deployment,timed,[ARM],run)
        del deployment
        gc.collect()
        torch.cuda.empty_cache()
    timing = read(clock)
    images.validate_timing(timing,[ARM],timed,run,images.timing_order(timed,[ARM]))
    seconds = check_clock([r['seconds'] for r in timing['samples'][ARM]],timing['median_seconds'][ARM])
    feature = folder/'features/bf16.npz'
    ref = folder/'features/reference.npz'
    pngs = image_paths(folder/'images'/ARM,rows)
    meta = dict(source=ARM,run=run,ordered_receipts_sha256=images.objhash(receipts))
    reference = dict(source='real MJHQ')
    if generate:
        ev = ImageEvaluator(device='cuda',batch_size=8)
        with images.score_precision():
            cache_features(ref,ev,rows,real_paths(rows),spec['scorer'],reference)
            cache_features(feature,ev,rows,pngs,spec['scorer'],meta)
    gen = read_bank(feature,rows,digest(feature),dict(spec['scorer'],**meta),pngs)
    real = read_bank(ref,rows,digest(ref),dict(spec['scorer'],**reference),real_paths(rows))
    return finish(model,'measured',feature,ref,real,fid_terms(gen,real)['fid'],clock,seconds,
                  dict(execution=proof(exfile),ordered_receipts_sha256=meta['ordered_receipts_sha256']))


def canonical_check(rows,result,scorer):
    root = ROOT/'results/pixart/masked_kv_final5000_v1'
    if not (root/'completion.json').is_file():
        return
    done = read(root/'completion.json')
    require(done['status']=='measured' and done['n']==len(rows)
            and done['confirmation_sha256']==digest(root/'confirmation.json'), 'Invalid completed canonical reference study')
    reference = root/'ordinary/features/reference.npz'
    sha = read(root/'confirmation.json')['feature_sha256']['reference']
    real = read_bank(reference,rows,sha,scorer,real_paths(rows))
    matrix_sha = native.array_hash(real)
    ordinary = result['fid']
    value = ordinary
    if matrix_sha != result['real_matrix_sha256']:
        from paired_fid_sensitivity import feature_data
        path = ROOT/result['feature_path']
        require(digest(path)==result['features_sha256'],'Generated bank changed during canonical rescore')
        ids,gen,_ = feature_data(path)
        require(ids.tolist()==[r['id'] for r in rows],'Canonical rescore row mixup')
        value = fid_terms(gen,real)['fid']
    return dict(ordinary_fid=ordinary,ordinary_real_matrix_sha256=result['real_matrix_sha256'],
                canonical_fid=value,canonical_real_matrix_sha256=matrix_sha,canonical_reference=proof(reference),
                canonical_completion=proof(root/'completion.json'),generated_features_sha256=result['features_sha256'])


def run(model,action):
    folder = out(model)
    if action == 'register':
        folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec,rows,timed = plan(model)
        path, marker = folder/'protocol.json', folder/'completion.json'
        if path.is_file():
            spec['registered_utc'] = read(path)['registered_utc']
        if action=='register':
            if not path.exists():
                spec['registered_utc'] = datetime.now(timezone.utc).isoformat()
                native.check_empty(folder,{'.lock','README.md'})
            save(path,spec,immutable=True)
            return
        frozen(path,spec)
        if action=='verify' and not marker.is_file():
            raise FileNotFoundError('Missing completed BF16 endpoint '+str(marker))
        end,decision = gate(model,timed)
        if action=='verify':
            require(all(p.is_file() for p in real_paths(rows)), 'Missing frozen reference JPEG')
        require(pix.controls.complete_references(rows)==spec['reference_archive'], 'Changed original MJHQ archive')
        if end['status']=='measured':
            native.check_empty(folder,{'.lock','README.md','protocol.json','completion.json','verified.sha256','canonical.json'})
            result = inherited(model,spec,rows,timed,end,decision)
        else:
            result = fresh(model,spec,rows,timed,generate=action=='run' and not marker.is_file())
        canonical = canonical_check(rows,result,spec['scorer'])
        if canonical is not None:
            save(folder/'canonical.json',canonical,immutable=True)
        else:
            require(not (folder/'canonical.json').exists(), 'Canonical completion disappeared')
        if action=='verify':
            frozen(marker,result)
            atomic_write_text(folder/'verified.sha256',digest(marker)+'  '+relative(marker)+'\n')
        else:
            save(marker,result,immutable=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('model',choices=list(PARENTS))
    cli.add_argument('action',choices=['register','run','verify'])
    args = cli.parse_args()
    run(args.model,args.action)
