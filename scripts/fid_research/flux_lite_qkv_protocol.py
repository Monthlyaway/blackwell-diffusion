"""Register one native FLUX Lite QKV execution change and audit physical quantizer inputs."""
import hashlib
import json
from pathlib import Path
import struct

from flux_lite_public_native import ASSETS, PACKED, ROOT, WEIGHTS, cached_path
from flux_lite_kernel import OUT as PUBLIC, digest, read, require, save

OUT = ROOT/'results/flux/lite_shared_qkv_fid_v1'
LOCAL = ROOT/'artifacts/calibration/flux_lite_shared_qkv_fid_v1'
TRAIN = ROOT/'artifacts/data/search.json'
HOLD = ROOT/'artifacts/data/search_confirm256.json'


def seal(path, value):
    if path.exists():
        require(read(path) == value, f'Frozen artifact differs at {path}')
    else:
        save(path, value)


def triplets():
    for block, count in (('transformer_blocks', 19), ('single_transformer_blocks', 38)):
        for i in range(count):
            path = f'{block}.{i}.attn'
            yield path, ('to_q', 'to_k', 'to_v')
            if block == 'transformer_blocks':
                yield path, ('add_q_proj', 'add_k_proj', 'add_v_proj')


def audit():
    config = read(PACKED.parent/'config.json')['quantization_config']
    target = config['svdq_w4a4']
    require(config['compute_dtype'] == 'bfloat16' and target['rank'] == 64 and target['precision'] == 'nvfp4'
            and target['group_size'] == 16, 'Incorrect public quantizer')
    rows = []
    with PACKED.open('rb') as stream:
        n = struct.unpack('<Q', stream.read(8))[0]
        hdr = json.loads(stream.read(n))
        for path, names in triplets():
            bound = {}
            for name in names:
                prefix = path+'.'+name
                require(prefix in target['targets'], 'Wrong quantized target '+prefix)
                for key, fmt, shape in (('proj_down', 'BF16', [3072,64]), ('smooth_factor', 'BF16', [3072]),
                                        ('qweight', 'I8', [3072,1536]), ('wscales', 'F8_E4M3', [192,3072]),
                                        ('proj_up', 'BF16', [3072,64]), ('wcscales', 'BF16', [3072]),
                                        ('wtscale', 'BF16', [1]), ('bias', 'BF16', [3072])):
                    item = hdr[prefix+'.'+key]
                    require(item['dtype'] == fmt and item['shape'] == shape, 'Wrong layout '+prefix+'.'+key)
                    if key not in ('proj_down','smooth_factor'):
                        continue
                    lo, hi = item['data_offsets']
                    stream.seek(8+n+lo)
                    value = stream.read(hi-lo)
                    require(len(value) == hi-lo, 'Short checkpoint tensor')
                    sha = hashlib.sha256(value).hexdigest()
                    if key in bound:
                        require(sha == bound[key], 'Unequal shared input parameter '+prefix+'.'+key)
                    bound[key] = sha
            rows.append(dict(attn=path, names=list(names), common=bound))
    require(len(rows) == 76, 'Missing QKV group')
    return rows


def registration():
    train, hold = read(TRAIN), read(HOLD)
    require(len(train) == 128 and len(hold) == 256 and len({r['id'] for r in train+hold}) == 384,
            'Repeated or overlapping prompts')
    require(digest(PACKED) == WEIGHTS['lite'], 'Wrong Lite physical transformer archive')
    rows = []
    for r in train:
        emb = ROOT/'artifacts/embeddings/flux'/(hashlib.sha256(r['prompt'].encode()).hexdigest()[:24]+'.pt')
        enriched = dict(r, embedding_path=str(emb.relative_to(ROOT)), embedding_sha256=digest(emb))
        require(cached_path(enriched) == emb, 'Different public encoder path')
        rows.append(enriched)
    seal(OUT/'train_manifest.json', rows)
    seal(OUT/'input_audit.json', dict(checkpoint=WEIGHTS['lite'], config=digest(PACKED.parent/'config.json'), groups=audit()))
    upstream = ['intent.json','quality_design.json','clock_design.json','environment.json','lite_abi.json',
                'kernel_preflight.json','lite_noise.json','official_noise.json']
    public_files = [Path(__file__), Path(__file__).with_name('flux_lite_public_native.py'),
                    Path(__file__).with_name('flux_lite_public_comparison.py'), Path(__file__).with_name('flux_lite_kernel.py')]
    plan = dict(checkpoint=WEIGHTS['lite'], n_train=128, n_holdout=256, train_manifest=digest(OUT/'train_manifest.json'),
        train_source=digest(TRAIN), holdout_source=digest(HOLD), input_audit=digest(OUT/'input_audit.json'),
        train_real_sha256=[digest(Path(r['reference_image'])) for r in train],
        public={k:digest(PUBLIC/k) for k in upstream}, scripts={str(p.relative_to(ROOT)):digest(p) for p in public_files},
        hypothesis='Separate native low-rank DOWN reductions on the same input can produce distinct rank activations. '
                   'Share one physical FP4 activation, local scale and rank buffer across each of 76 Q/K/V triplets. '
                   'Preserve individual Q/K/V packed weights, biases, scales and UP, all other layers and scheduler.',
        smoke='On first training prompt observe separate, separate-repeat and shared physical four-step deployments. '
              'Record actual full-pipeline native quantize/GEMM counts for both graphs. During the separate arm capture '
              'one identical-input triple for each image, added text and joint path. On those tensors check quantized codes '
              'and scales bitwise across all siblings and one fresh common evaluation, compare rank differences '
              'and compare branch outputs against native repeat; diagnostics are outside the latency runs.',
        train='Generate separate and shared ordinary 1024x1024 RGB PNGs on exactly 128 train prompts in alternating '
              'order with identical seeds and BF16 conditioning. Clean CUDA Inception features, matched MJHQ JPEGs, '
              'unbiased Gaussian FID. Each of two arms times identical public end-to-end scope on train[:13] in '
              'alternating order with 3 warmups and 10 synchronized measured calls.',
        selection='Select shared only if actual FID128 strictly improves AND median shared/separate time <= 1.05; '
                  'else choose separate, publish raw clocks and stop. No tuning of sharing by layer or timestep.',
        holdout='For a shared selection use the 256 already frozen disjoint public ordinary prompts and historic '
                'verified separate Lite PNGs. Fresh shared native images only. Compute matched ordinary FID256, '
                'paired 8-group deletion t95 of shared minus separate with seed 20261206. The original public '
                'checkpoint comparison previously used this panel. No public Lite quality/timing outcome is used to fit.',
        implementation='Freeze all new runtime and scoring files before smoke and quality results. Publish CPU noise '
                       'agreement between original and Lite runtimes for all 128 train seeds; public preflight covers holdout.',
        settings=dict(steps=4,resolution=1024,guidance=0.,batch_size=1,sequence=256,raw_median_ratio_limit=1.05))
    seal(OUT/'protocol.json', plan)
    return digest(OUT/'protocol.json')


if __name__ == '__main__':
    print('Registered', registration())
