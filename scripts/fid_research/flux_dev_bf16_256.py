"""Matched full-precision FLUX.1-dev control for the ordinary native FID256 panel."""
import argparse
import fcntl
import gc
from importlib.metadata import version
import os
from pathlib import Path

import torch

import flux_dev_final5000 as native
import pixart_kv_fid_search as images
from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator
from blackwell_quant.research import flux_dev
from paired_fid_sensitivity import paired_sensitivity
from pixart_poll_winner import store_result
from search_fid_features import cache_features, digest, fid_terms
from search_flux_gains import BASE, ROOT, save, scoring_precision, split_rows

OUT = ROOT / 'results/flux_dev/bf16_confirm256_v1'
SOURCE = native.SEARCH
BF16 = 'bf16'
GROUPS, SEED = 8, 20261207


def protocol():
    study = native.read(SOURCE/'design.json')
    if (study['model'],study['controls'],study['steps'],study['text_length'],study['guidance'],
            study['resolution'],study['batch_size']) != ('dev',['official'],50,512,3.5,1024,1):
        raise ValueError('Unexpected independent dev deployment protocol')
    search, rows = split_rows(Path(study['search']['path']), 128, Path(study['confirm']['path']), 256)
    if any(study[k]['sha256'] != digest(Path(study[k]['path'])) or study[k]['selected_rows_sha256'] != native.row_hash(v)
           or study[k]['count'] != len(v) for k,v in [('confirm',rows),('search',search)]):
        raise ValueError('Original prompt/seed panels changed')
    proof = flux_dev.provenance('bf16')
    if any(proof[k] != study['source']['official'][k] for k in ('base_revision','base_receipt_sha256','encoder_provenance')):
        raise ValueError('BF16 base, text encoder, scheduler or VAE receipt differs')
    if any(digest(ROOT/name) != sig for name,sig in study['source_sha256'].items()):
        raise ValueError('Original generator or scorer code changed')
    plan = dict(model='FLUX.1-dev BF16', n=len(rows), source_design_sha256=digest(SOURCE/'design.json'),
                manifest=study['confirm']['sha256'], ordered_rows=native.row_hash(rows),
                timing_rows=native.row_hash(search[:13]), base_receipt_sha256=proof['base_receipt_sha256'],
                components=study['base_component_hashes'], feature_policy=study['feature_policy'],
                scope='Measure one BF16 diffusion transformer and reuse official native FID256 and latency. No candidate selection.',
                timing='Separate BF16 session on the original 13 search prompt/seed rows. Three warmups and ten synchronous batch-one calls; cached embeddings, denoising, VAE and PIL.',
                contrast='Official NVFP4 minus BF16 FID256; eight equal-size paired prompt/reference deletions, fixed seeds, t(7).',
                groups=GROUPS, seed=SEED, implementation={str(p.relative_to(ROOT)):digest(p) for p in
                    (Path(__file__).resolve(), Path(images.__file__), Path(native.__file__), ROOT/'scripts/paired_fid_sensitivity.py',
                     Path(images.__file__).with_name('pixart_scope_baselines400.py'))})
    return study, search, rows, plan


def verified_native(study, search, rows):
    confirmation = native.read(SOURCE/'confirmation.json')
    if confirmation['count'] != len(rows) or confirmation['selection_sha256'] != digest(SOURCE/'selection.json'):
        raise ValueError('Candidate and official controls belong to different runs')
    score = confirmation['controls']['official']
    real, real_sha = native.reference(SOURCE,study,'confirm',rows)
    features = native.verified_features(SOURCE,study,'confirm',BASE,rows,score,real,real_sha)
    clock = native.read(SOURCE/'latency.json')['measurements']['official']['baseline']
    secs = native.timing_value(clock,BASE,search)
    return real,features,dict(official_score=score, official_seconds=secs, ref_sha256=real_sha,
        confirmation_sha256=digest(SOURCE/'confirmation.json'), native_clock_sha256=digest(SOURCE/'latency.json'))


class BF16Pipeline:
    def __init__(self):
        self.pipe = flux_dev.load_pipeline('bf16')

    def activate(self, arm):
        if arm != BF16:
            raise ValueError('Only ordinary BF16 is generated here')

    def image(self, arm, row):
        return flux_dev.generate_one(self.pipe,row,resolution=1024,steps=50)


def receipt(features, official, real, src, sec, run, rows):
    """Reduce measured banks and synchronized timing into one immutable completion."""
    contrast = paired_sensitivity(official, features, real, GROUPS, SEED)
    scores = {BF16:fid_terms(features,real)['fid'], 'official':src['official_score']['fid']}
    if (abs(contrast['full']['control'] - scores[BF16]) > 1e-7
            or abs(contrast['full']['candidate'] - scores['official']) > 1e-7):
        raise ValueError('FID scores disagree with measured feature banks')
    return dict(status='measured',run=run,n=len(rows),scores=scores,reference_sha256=src['ref_sha256'],
                feature_sha256=digest(OUT/'bf16.npz'), clock_sha256=digest(OUT/'latency.json'),
                median_seconds={BF16:sec,'official':src['official_seconds']},
                speedup_over_bf16=sec/src['official_seconds'], official_minus_bf16=contrast, source=src)


def observed(study,search,rows,run):
    receipts = [images.row_images(OUT,r,[BF16],run) for r in rows]
    paths = [OUT/'images'/BF16/(r['filename']+'.png') for r in rows]
    metadata = dict(run=run,source=BF16,ordered_receipts_sha256=native.row_hash(receipts))
    feature_path = OUT/'bf16.npz'
    scores,provenance = native.read_feature(feature_path,rows,digest(feature_path),dict(study['feature_policy'],**metadata))
    if provenance['image_hashes'] != [digest(p) for p in paths]:
        raise ValueError('BF16 PNGs differ from the scored bank')
    clock = native.read(OUT/'latency.json')
    images.validate_timing(clock,[BF16],search,run,images.timing_order(search,[BF16]))
    return scores,clock['median_seconds'][BF16]


def validate(study,search,rows,plan):
    if native.read(OUT/'protocol.json') != plan:
        raise ValueError('BF16 protocol differs from original deployment')
    real,official,src = verified_native(study,search,rows)
    identity = native.read(OUT/'execution.json')
    if (identity['source'] != src or identity['protocol_sha256'] != digest(OUT/'protocol.json')
            or identity['device'] != native.read(SOURCE/'device.json')):
        raise ValueError('BF16 execution provenance differs from the native panel')
    run = digest(OUT/'execution.json')
    features,secs = observed(study,search,rows,run)
    return receipt(features,official,real,src,secs,run,rows)


def measure(study,search,rows):
    native.exclusive()
    device = dict(gpu=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
                  torch_cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
    if (device != native.read(SOURCE/'device.json') or '5090' not in device['gpu'] or device['capability'] != [12,0]
            or any(version(pkg) != v for pkg,v in study['package_versions'].items())
            or any(os.environ.get(k) != v for k,v in study['feature_policy']['blas_thread_environment'].items())
            or any(digest(flux_dev.BASE/k) != v for k,v in study['base_component_hashes'].items())
            or digest(DEFAULT_ASSETS/'inception-2015-12-05.pt') != study['feature_policy']['extractor_sha256']):
        raise ValueError('BF16 hardware, model components or scorer differ from native')
    torch.backends.cuda.matmul.allow_tf32 = study['generator_tf32']['matmul']
    torch.backends.cudnn.allow_tf32 = study['generator_tf32']['cudnn']
    torch.set_num_threads(4)
    _,_,src = verified_native(study,search,rows)
    flux_dev.encode_rows(rows + search[:13])
    save(OUT/'execution.json',dict(protocol_sha256=digest(OUT/'protocol.json'),device=device,
         source=src,embedding_set=native.row_hash([digest(flux_dev.embedding_path(r)) for r in rows+search[:13]])),immutable=True)
    run = digest(OUT/'execution.json')
    deployment = BF16Pipeline()
    receipts=[]
    for i,row in enumerate(rows,1):
        receipts.append(images.row_images(OUT,row,[BF16],run,deployment))
        if i % 16 == 0:
            print('BF16 confirm',i,'/',len(rows),flush=True)
    images.benchmark(OUT,deployment,search,[BF16],run)
    del deployment
    gc.collect()
    torch.cuda.empty_cache()
    evaluator=ImageEvaluator(device='cuda',batch_size=study['feature_policy']['batch_size'])
    paths=[OUT/'images'/BF16/(r['filename']+'.png') for r in rows]
    with scoring_precision():
        cache_features(OUT/'bf16.npz',evaluator,rows,paths,study['feature_policy'],
                       dict(run=run,source=BF16,ordered_receipts_sha256=native.row_hash(receipts)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','measure'])
    args=parser.parse_args()
    study,search,rows,plan=protocol()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(OUT/'protocol.json',plan,immutable=True)
        if args.stage=='prepare':
            print('Registered',OUT/'protocol.json')
            return
        if not (OUT/'completion.json').exists():
            measure(study,search,rows)
        result=validate(study,search,rows,plan)
        store_result(OUT/'completion.json',result)
        print('Independent FLUX.1-dev FID256',result['scores'],'seconds',result['median_seconds'],flush=True)


if __name__ == '__main__':
    main()
