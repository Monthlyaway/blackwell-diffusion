"""Full BF16 FLUX.1-dev on the common MJHQ5000 prompts and canonical Clean-FID reference."""
import argparse
import fcntl
import gc
from importlib.metadata import version
import os
from pathlib import Path

import numpy as np
import torch

from atomic_metadata import atomic_write_text
from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator
from blackwell_quant.research import flux_dev
from compare_flux_supervisors import read, read_feature
from flux_dev_bf16_256 import BF16, BF16Pipeline
from flux_dev_unified_final5000 import array_hash
from flux_final5000 import MANIFEST, final_rows
import pixart_kv_fid_search as images
from pixart_kv_final5000 import gaussian_scores
from search_fid_features import ROOT, cache_features, digest
from search_flux_gains import save, scoring_precision

OUT = ROOT / 'results/flux_dev/common_bf16_final5000_v1'
DEV = ROOT / 'results/flux_dev/direct_fid_gains_v1'
COMMON = ROOT / 'results/fid_protocol/unified_native_final5000'
PIXART = ROOT / 'results/pixart/masked_kv_final5000_v1'
COMMON_SHA = 'b179f1c6282c430397318ffa5f65333f42a19b3de7db7587bf1aed5d3a0ddcce'
INPUTS_SHA = '26ebc0e34b793b9d29bfc94b82520515e66240b9f7112aa0cd0859e828a09228'
DEV_SHA = 'dbf2cd5bdb622f12b72b23edc7c68653423a49cef51530ab15334a205f02d60a'
SCORER = DEFAULT_ASSETS / 'inception-2015-12-05.pt'


def require(value, message):
    if not value:
        raise ValueError(message)


def path_info(path):
    return dict(path=str(path.relative_to(ROOT)), sha256=digest(path))


def inputs():
    common, references = read(COMMON/'protocol.json'), read(COMMON/'reference_inputs.json')
    require(digest(COMMON/'protocol.json') == COMMON_SHA and digest(COMMON/'reference_inputs.json') == INPUTS_SHA,
            'Common FID policy or source reference fingerprint changed')
    rows = final_rows()
    ids = [r['id'] for r in rows]
    require(common['files']['final_manifest'] == path_info(MANIFEST) and references['manifest'] == digest(MANIFEST)
            and references['n'] == len(rows) == 5000 and references['ordered_ids_sha256'] == images.objhash(ids),
            'Different common final5000 population')
    study = read(DEV/'design.json')
    require(digest(DEV/'design.json') == DEV_SHA and all(digest(ROOT/p) == h for p,h in study['source_sha256'].items()),
            'Original dev generator or scoring implementation changed')
    require((study['steps'],study['guidance'],study['text_length'],study['resolution'],study['batch_size'])
            == (50,3.5,512,1024,1), 'Changed FLUX.1-dev schedule')
    source = flux_dev.provenance('bf16')
    original = study['source']['official']
    require(source['native_checkpoint_sha256'] is None and all(source[k] == original[k] for k in
            ('base_revision','base_receipt_sha256','encoder_provenance')), 'Different dev base or text encoders')
    timing_path = ROOT/'artifacts/data/search.json'
    timed = read(timing_path)[:13]
    require(digest(timing_path) == study['search']['sha256'] and len(timed) == 13
            and {r['id'] for r in timed}.isdisjoint(ids), 'Timing prompts must match native timing')
    versions = study['package_versions']
    require(all(version(k) == v for k,v in versions.items()), 'Runtime packages differ from native dev')
    files = read(flux_dev.BASE_RECEIPT)['files']
    shards = {k:v['sha256'] for k,v in files.items() if k.startswith('transformer/')}
    require(len([k for k in shards if k.endswith('.safetensors')]) == 3, 'Missing original BF16 transformer shards')
    physical = dict(repository='black-forest-labs/FLUX.1-dev',revision=source['base_revision'],
                    execution='diffusers.FluxTransformer2DModel',dtype='bfloat16',native_projections=0,
                    base_receipt=path_info(flux_dev.BASE_RECEIPT),transformer_sha256=shards,
                    base_components=study['base_component_hashes'],encoder=source['encoder_provenance']['sha256'],
                    scheduler='FlowMatchEulerDiscreteScheduler',shift=3.0,use_dynamic_shifting=True)
    helpers = [Path(__file__).resolve(), *(Path(__file__).with_name(f) for f in
               ['flux_dev_bf16_256.py','flux_dev_unified_final5000.py','flux_final5000.py','compare_flux_supervisors.py',
                'pixart_kv_fid_search.py','pixart_kv_final5000.py','pixart_scope_baselines400.py',
                'pixart_fid_kid_panel400.py','pixart_last_step_paired2000.py','pixart_terminal_gradient.py','search_gains.py']),
               ROOT/'scripts/benchmark_frozen_runs.py',ROOT/'scripts/paired_fid_sensitivity.py']
    plan = dict(model='flux_dev', method=BF16, n=len(rows), steps=50, resolution=1024, guidance=3.5,
                max_sequence_length=512, batch_size=1, panel_sha256=digest(MANIFEST),
                common_protocol=COMMON_SHA, reference_inputs=INPUTS_SHA, base_design=DEV_SHA,
                timing_rows_sha256=images.objhash(timed), physical=physical, generator_tf32=study['generator_tf32'],
                device=read(DEV/'device.json'), scorer=study['feature_policy'], package_versions=versions,
                code_sha256={str(p.relative_to(ROOT)):digest(p) for p in helpers},
                quality='All 5000 ordinary BF16 dev predictions on fixed paired prompts and seeds. One unconditional BF16 reference point; no selection by final scores.',
                reference='Reuse the completed PixArt common reference feature archive for the same 5000 ordered JPEGs.',
                timing='Separate BF16 session on the first 13 native dev search prompts. Three warmups then ten synchronized batch-one calls including cached embedding load and transfer, denoising, VAE and PIL.')
    return rows, timed, plan


def canonical_reference(rows, plan):
    """Access the shared reference only after its original completion is sealed."""
    end = read(PIXART/'completion.json')
    quality_path, run_path = PIXART/'confirmation.json', PIXART/'execution.json'
    require(end['status'] == 'measured' and end['n'] == len(rows) and end['confirmation_sha256'] == digest(quality_path)
            and end['run'] == digest(run_path), 'Incomplete common reference producer')
    origin = read(PIXART/'protocol.json')
    require(path_info(PIXART/'protocol.json') == read(COMMON/'protocol.json')['files']['pixart']
            and origin['final_manifest_sha256'] == plan['panel_sha256'] and read(run_path)['protocol_sha256'] == digest(PIXART/'protocol.json'),
            'Common reference came from a different protocol')
    report = read(quality_path)
    hashes = [digest(Path(r['reference_image'])) for r in rows]
    scorer = plan['scorer']
    require(images.objhash(hashes) == read(COMMON/'reference_inputs.json')['ordered_jpeg_sha256']
            and report['n'] == len(rows) and report['run'] == end['run']
            and origin['scorer']['weights'] == scorer['extractor_sha256']
            and origin['scorer']['extractor_sha256'] == digest(ROOT/'src/blackwell_quant/evaluation.py')
            and all(origin['scorer'][k] == scorer[k] for k in ('batch_size','device','tf32','mode')),
            'Canonical reference scorer or ordered JPEG bytes changed')
    path = PIXART/'ordinary/features/reference.npz'
    terms = dict(origin['scorer'],run=end['run'],source='reference',
                 ordered_receipts_sha256=report['ordered_receipts_sha256'],image_hashes=hashes)
    real,_ = read_feature(path,rows,report['feature_sha256']['reference'],terms)
    return real, dict(**path_info(path), matrix_sha256=array_hash(real), completion_sha256=digest(PIXART/'completion.json'))


def execution(rows, timed, plan):
    embeddings = [digest(flux_dev.embedding_path(r)) for r in rows + timed]
    return dict(protocol_sha256=digest(OUT/'protocol.json'), device=plan['device'], physical=plan['physical'],
                generator_tf32=plan['generator_tf32'], ordered_embedding_sha256=images.objhash(embeddings))


def validate_live_model(pipe, plan):
    require(type(pipe.transformer).__name__ == 'FluxTransformer2DModel'
            and type(pipe.scheduler).__name__ == plan['physical']['scheduler']
            and pipe.scheduler.config.shift == 3. and pipe.scheduler.config.use_dynamic_shifting
            and pipe.transformer.config.guidance_embeds and len(pipe.transformer.transformer_blocks) == 19
            and len(pipe.transformer.single_transformer_blocks) == 38
            and {p.dtype for p in pipe.transformer.parameters()} == {torch.bfloat16}
            and pipe._dev_encoder_sha256 == plan['physical']['encoder'], 'Installed pipeline differs from full BF16 dev')


def measure(rows, timed, plan):
    images.exclusive()
    actual = dict(gpu=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
                  torch_cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
    require(actual == plan['device'] and '5090' in actual['gpu'] and actual['capability'] == [12,0],
            'Require the registered RTX 5090 and CUDA runtime')
    for name, sha in {**plan['physical']['transformer_sha256'], **plan['physical']['base_components']}.items():
        require(digest(flux_dev.BASE/name) == sha, 'Changed dev model component '+name)
    require(digest(SCORER) == plan['scorer']['extractor_sha256'], 'Different Inception weights')
    require(all(os.environ.get(k) == v for k,v in plan['scorer']['blas_thread_environment'].items()),
            'Use the registered dev BLAS environment')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = plan['generator_tf32']['matmul']
    torch.backends.cudnn.allow_tf32 = plan['generator_tf32']['cudnn']
    flux_dev.encode_rows(rows + timed)
    save(OUT/'execution.json',execution(rows,timed,plan),immutable=True)
    run = digest(OUT/'execution.json')
    deployment = BF16Pipeline()
    validate_live_model(deployment.pipe, plan)
    receipts = []
    for i,row in enumerate(rows,1):
        receipts.append(images.row_images(OUT,row,[BF16],run,deployment))
        if i % 50 == 0:
            print('dev BF16 final', i, '/', len(rows),flush=True)
    images.benchmark(OUT,deployment,timed,[BF16],run)
    del deployment
    gc.collect()
    torch.cuda.empty_cache()
    paths = [OUT/'images'/BF16/(r['filename']+'.png') for r in rows]
    meta = dict(run=run,source=BF16,ordered_receipts_sha256=images.objhash(receipts))
    with scoring_precision():
        evaluator = ImageEvaluator(device='cuda',batch_size=plan['scorer']['batch_size'])
        cache_features(OUT/'bf16.npz',evaluator,rows,paths,plan['scorer'],meta)


def result(rows, timed, plan):
    require(read(OUT/'protocol.json') == plan and read(OUT/'execution.json') == execution(rows,timed,plan),
            'Different BF16 execution identity or source embeddings')
    real, reference = canonical_reference(rows,plan)
    run = digest(OUT/'execution.json')
    receipts = [images.row_images(OUT,row,[BF16],run) for row in rows]
    pngs = [read(OUT/'rows'/(r['filename']+'.json'))['images'][BF16] for r in rows]
    policy = dict(plan['scorer'],run=run,source=BF16,ordered_receipts_sha256=images.objhash(receipts),image_hashes=pngs)
    path = OUT/'bf16.npz'
    features,_ = read_feature(path,rows,digest(path),policy)
    require(features.dtype == real.dtype == np.float32, 'Require raw float32 clean Inception matrices')
    terms = gaussian_scores({BF16:features},real,slice(None))[BF16]
    require(np.isfinite(terms['fid']), 'Nonfinite BF16 final FID')
    clock = OUT/'latency.json'
    timing = read(clock)
    images.validate_timing(timing,[BF16],timed,run,images.timing_order(timed,[BF16]))
    return dict(model='flux_dev',status='measured',method=BF16,n=len(rows),steps=50,resolution=1024,
                panel_sha256=plan['panel_sha256'],protocol_sha256=digest(OUT/'protocol.json'),fid=terms['fid'],
                seconds=[s['seconds'] for s in timing['samples'][BF16]],
                timing_session='flux_dev/common_bf16_final5000_v1 dedicated BF16 block '+digest(clock),
                timing_source=str(clock.relative_to(ROOT)),timing_sha256=digest(clock),
                feature_path=str(path.relative_to(ROOT)),features_sha256=digest(path),
                real_matrix_sha256=reference['matrix_sha256'],real_matrix_dtype='float32',reference=reference,
                physical=plan['physical'],execution_sha256=run,ordered_receipts_sha256=images.objhash(receipts))


def run_stage(stage):
    rows,timed,plan = inputs()
    protocol,marker = OUT/'protocol.json',OUT/'completion.json'
    if stage == 'register':
        require(protocol.is_file() or not (OUT/'execution.json').exists(), 'Register before starting the BF16 endpoint')
        save(protocol,plan,immutable=True)
        return
    require(read(protocol) == plan, 'BF16 protocol differs from its registration')
    if stage == 'run' and not marker.exists():
        measure(rows,timed,plan)
    expected = result(rows,timed,plan)
    if stage == 'run' and not marker.exists():
        save(marker,expected,immutable=True)
    published = read(marker)
    require(abs(published['fid'] - expected['fid']) <= 1e-7 and published == dict(expected,fid=published['fid']),
            'BF16 completion disagrees with the frozen measurements')
    if stage == 'verify':
        atomic_write_text(OUT/'verified.sha256',digest(marker)+'  '+str(marker.relative_to(ROOT))+'\n')
    print('FLUX.1-dev BF16 FID',published['n'],published['fid'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','run','verify'))
    stage = parser.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_stage(stage)
