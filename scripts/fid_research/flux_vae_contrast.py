"""Register physical FLUX output-convolution endpoints and score genuine decoded images."""
import argparse
import hashlib
import inspect
import json
import tempfile
from importlib.metadata import distribution, version
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, FluxPipeline
from diffusers.image_processor import VaeImageProcessor
from diffusers.models.autoencoders.vae import Decoder

from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator
from blackwell_quant.runtime import encoder_cache_key
import flux_photometry as photo
import flux_schnell_context_native as native
import flux_vae_contrast_physics as physical
from flux_context_gain import save, timestamp
from search_fid_features import cache_features
from verify_flux_prompt_gain import ROOT, digest, read, require

OUT=ROOT/'results/flux/vae_contrast_fid_v1'
MODEL=ROOT/'artifacts/models/flux'
ANCHOR=ROOT/'results/fid_protocol/real_fit2500'
BF16_SOURCE=ROOT/'results/flux/common_bf16_final5000_v1/protocol.json'
PANELS={'fit':photo.PANEL,'holdout':native.EXPLORE}
ROLE={'stock':'stock','teacher':'teacher','real':'real_corrected'}
FEATURE_WEIGHTS=DEFAULT_ASSETS/'inception-2015-12-05.pt'


def rows(stage):
    return read(PANELS[stage])


def rel(path):
    return str(Path(path).relative_to(ROOT))


def emb_path(row):
    return ROOT/'artifacts/embeddings/flux'/(encoder_cache_key(row)+'.pt')


def endpoint_file(key):
    return OUT/'weights'/(key+'.safetensors')


def registered_sources():
    directory=Path(__file__).resolve().parent
    paths=[directory/(name+'.py') for name in ('flux_vae_contrast','flux_vae_contrast_physics',
           'flux_vae_contrast_runtime','flux_vae_contrast_score','flux_schnell_context_native',
           'flux_dev_prompt_deployment','flux_context_gain','search_flux_gains','verify_deployment_table',
           'sana_budget_fid_math','verify_flux_prompt_gain')]
    paths += [ROOT/'scripts'/s for s in ('paired_fid_sensitivity.py','search_fid_features.py','single_image_io.py')]
    paths += [ROOT/'src/blackwell_quant'/s for s in ('runtime.py','evaluation.py','flux_fused.py')]
    paths += [photo.OUT/x for x in ('protocol.json','pixels.json','statistics.json')]
    paths += [ANCHOR/x for x in ('manifest.json','features.npz','protocol.json')]
    paths += [*PANELS.values(), FEATURE_WEIGHTS, MODEL/'vae/config.json', MODEL/'vae/diffusion_pytorch_model.safetensors',
              native.DESIGN, native.fit.OUT/'selection.json', native.OUT/'native_protocol.json', BF16_SOURCE]
    return {rel(p):digest(p) for p in paths}


def register():
    inputs=registered_sources()
    phot=read(photo.OUT/'pixels.json')
    require(phot['protocol']==digest(photo.OUT/'protocol.json') and read(photo.OUT/'statistics.json')['pixels']
            ==digest(photo.OUT/'pixels.json') and [r['id'] for r in phot['measurements']]==[r['id'] for r in rows('fit')],
            'Changed measured color and contrast source')
    geom=physical.geometry(phot)
    source=MODEL/'vae/diffusion_pytorch_model.safetensors'
    design=read(native.DESIGN)
    require(digest(source)==design['base_component_hashes'][str(source.relative_to(MODEL))],
            'Different FLUX VAE')
    state=physical.endpoints(source,geom)
    physics={}
    for label,params in state.items():
        path=endpoint_file(label)
        physical.persist(path,params)
        tensors=physical.tensors_sha(params)
        ident=hashlib.sha256(json.dumps(tensors,sort_keys=True).encode()).hexdigest()
        physics[label]=dict(path=rel(path),file_sha256=digest(path),tensors=tensors,identity=ident,
                            changed_weight=int((params[physical.WEIGHT]!=state['stock'][physical.WEIGHT]).sum()),
                            changed_bias=int((params[physical.BIAS]!=state['stock'][physical.BIAS]).sum()))
    require(len({q['identity'] for q in physics.values()})==3,'A proposed endpoint aliases a physical BF16 weight')
    scorer=read(ANCHOR/'protocol.json')['scoring']
    require(digest(FEATURE_WEIGHTS)==scorer['weights_sha256'] and all(version(p)==v for p,v in scorer['packages'].items())
            and digest(ROOT/'src/blackwell_quant/evaluation.py')==scorer['evaluation_source_sha256']
            and (scorer['device'],scorer['threads'],scorer['batch_size'])==('cpu',3,8), 'Wrong real2500 scorer')
    conditions={}
    for stage,n in [('fit',128),('holdout',256)]:
        panel=rows(stage)
        require(len(panel)==len(set(r['id'] for r in panel))==n,'Invalid registered cohort')
        conditions[stage]=[dict(id=r['id'],seed=r['seed'],embedding=digest(emb_path(r)),
                                reference=digest(Path(r['reference_image']))) for r in panel]
    refrows=read(ANCHOR/'manifest.json')
    for key in ('id','prompt','reference_image'):
        sets=[{str(r[key]).casefold().strip() for r in rs} for rs in [rows('fit'),rows('holdout'),refrows]]
        require(all(sets[j].isdisjoint(sets[k]) for j,k in [(0,1),(1,2),(0,2)]),'Overlapping '+key)
    assert_phot=read(photo.OUT/'protocol.json')['rows']
    require(all(p['images']['real']['sha256']==c['reference'] and p['id']==c['id'] and p['seed']==c['seed']
                for p,c in zip(assert_phot,conditions['fit'],strict=True)), 'Photometric fit row mismatch')
    wheel=distribution('nunchaku')
    native_files=read(native.OUT/'native_protocol.json')['wheel']
    require(all(digest(Path(wheel.locate_file(p)))==sha for p,sha in native_files.items()),'Native extension changed')
    implementations={cls.__name__:digest(Path(inspect.getfile(cls))) for cls in
                     (AutoencoderKL,Decoder,VaeImageProcessor,FluxPipeline)}
    packages=design['package_versions']
    require(all(version(k)==v for k,v in packages.items()),'Runtime changed')
    bf16=read(BF16_SOURCE)['physical']
    require(all(bf16['component_sha256'][k]==v for k,v in design['base_component_hashes'].items()) and
            bf16['encoder_sha256']==design['source']['official']['encoder_provenance']['sha256'], 'Different BF16 base')
    p=OUT/'protocol.json'
    timestamp(p,'registered_utc',dict(sources=inputs,geometry=geom,alpha=geom['alpha'],physics=physics,
        conditions=conditions,native_checkpoint=design['source']['official']['native_checkpoint_sha256'],
        custom_rank32=design['source']['custom'],native_wheel=native_files,bf16=bf16,
        diffusers_implementation=implementations,packages=packages,generator_tf32=design['generator_tf32'],scorer=scorer,
        correction='Only vae.decoder.conv_out weight (3,128,3,3) and bias (3) change. Compute FP64 from canonical BF16 bytes then round once to BF16. Frozen files install in place. Scaling is before the standard clamp, code quantization and PIL. There is no per-image scaling, new inference operator or decoder hook in deployed images.',
        training='Fresh original custom rank32 unit-gain native four-step trajectories at 1024. Capture the actual full VAE input at the decoder prehook, preserving BF16 values and strides. Re-decode stock with the ordinary VAE and verify exact ordinary PIL RGB for every row. Re-decode the other two physical endpoints from the same row latent. Pick minimum actual hard 128-image Gaussian FID against fixed independent real2500. Exact ties choose stock then smaller absolute alpha, then label. Secondary report on matched real128.',
        confirmation='When stock wins, close. Otherwise apply its single selected decoder endpoint unchanged in independent ordinary 256-prompt paired runs for both BF16 and custom NVFP4. Alternate stock/selected call order by row within each precision. Both use original fully ordinary four-step pipeline. Score with 256 matched JPEGs. Paired 8-group deletion seed 20261206 with shared groups for stock vs selected in each precision and difference in differences.',
        timing='First 13 historical 256 prompts, 3 warmup/10 sync timed per precision per arm, cached embeddings through PIL. Each endpoint installed before any calls on a fresh single resident model. Native stock then selected; BF16 selected then stock. No switch, hook, PNG encoding or Inception evaluation in timing. Both quality and speed are development measurements on this historical cohort.'))
    return digest(p)


def feature_banks(stage):
    from flux_vae_contrast_runtime import collect_sources
    protocol=register()
    sources=collect_sources(stage)
    panel=rows(stage)
    folder=OUT/stage
    info=read(OUT/'protocol.json')['scorer']
    torch.set_num_threads(info['threads'])
    evaluator=ImageEvaluator(device='cpu',batch_size=info['batch_size'])
    roles=list(sources['rows'][0]['images'])
    matrices={}
    for key in roles:
        paths=[ROOT/r['images'][key]['path'] for r in sources['rows']]
        matrices[key]=cache_features(folder/'features'/(key+'.npz'),evaluator,panel,paths,info,
                                     dict(protocol=protocol,sources=digest(folder/'sources.json'),arm=key,
                                          manifest_sha256=digest(PANELS[stage]),real2500_manifest_sha256=info['manifest_sha256']))
        require(matrices[key].dtype==np.float32,'Expected unchanged float32 Clean-FID activations')
    target=folder/'banks.npz'
    ids=[r['id'] for r in panel]
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=folder,delete=False) as stream:
            tmp=Path(stream.name)
            try:
                np.savez(stream,ids=np.array(ids),**matrices)
                stream.close()
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)
    with np.load(target,allow_pickle=False) as f:
        require(set(f.files)=={'ids',*roles} and f['ids'].tolist()==ids and
                all(np.array_equal(f[k],matrices[k]) for k in roles),'Published activations changed')
    seal=dict(protocol=protocol,archive_sha256=digest(target),source_sha256=digest(folder/'sources.json'),n=len(ids),
              ids=ids,arm_files={k:digest(folder/'features'/(k+'.npz')) for k in roles})
    if stage=='holdout':
        seal['selection']=digest(OUT/'selection.json')
    save(folder/'banks.json',seal)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['register','feature-fit','feature-holdout'])
    args=parser.parse_args()
    if args.stage=='register':
        print(register())
    else:
        feature_banks(args.stage.split('-')[1])
