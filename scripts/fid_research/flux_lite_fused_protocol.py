"""Preregister a single packed GEMM per compatible Lite QKV, with ordinary-image FID selection."""
from pathlib import Path

from flux_lite_qkv_protocol import ASSETS, OUT as SHARED, PUBLIC, ROOT, digest, read, require, seal

OUT = ROOT / 'results/flux/lite_fused_qkv_fid_v1'
LOCAL = ROOT / 'artifacts/calibration/flux_lite_fused_qkv_fid_v1'


def registration():
    upstream = read(SHARED / 'protocol.json')
    rows = read(SHARED / 'train_manifest.json')
    hold = read(PUBLIC / 'quality_design.json')['rows']
    images = [digest(Path(row['reference_image'])) for row in rows]
    require(images == upstream['train_real_sha256'] and len(rows) == 128 and len(hold) == 256
            and len({r['id'] for r in rows + hold}) == 384, 'Changed ordinary train/holdout panel')
    shared_files = ('protocol.json', 'implementation.json', 'train_manifest.json', 'input_audit.json',
                    'official_noise.json', 'lite_noise.json', 'smoke.json')
    public_files = ('quality_design.json', 'clock_design.json', 'kernel_preflight.json', 'environment.json',
                    'lite_abi.json', 'intent.json', 'official_noise.json', 'lite_noise.json')
    shared_smoke = read(SHARED / 'smoke.json')['observations']['shared']['native']
    require(shared_smoke['gemm_w4a4'] == 1672 and shared_smoke['quantize_w4a4_act_fuse_lora'] == 1064,
            'Unexpected prior native shared-input trace')
    seal(OUT / 'protocol.json', dict(
        model='FLUX.1-schnell Nunchaku Lite published NVFP4/rank64', checkpoint=upstream['checkpoint'],
        shared={f:digest(SHARED / f) for f in shared_files}, public={f:digest(PUBLIC / f) for f in public_files},
        train_real_sha256=images, n_train=128, n_holdout=256,
        mechanism='76 existing QKV groups still execute 3 native GEMMs per shared input. Fuse tile-aligned '
                  'output rows in physical Q,K,V order with exactly one common signed FP4 quantize and rank64 DOWN. '
                  'No retraining, rerounding or calibration of physical values. Split the wide BF16 output as views.',
        eligible='Require same dtype, shape, rank, per-tensor scale bytes, common DOWN and input smooth bytes; '
                 'preserve full logical data including per-channel scales, local E4M3 groups, FP4 codes, bias and '
                 'UP. Audit all 76 groups before deployment. Only fuse verified groups. Stop if none qualify.',
        diagnostic='One physical ordinary fused graph trace across four steps including every eligible group, '
                   'plus a second ordinary trace on the same first prompt. In second trace, at each eligible '
                   'group first invocation compare the three sibling GEMMs on the identical codes/scales/rank '
                   'against the three wide BF16 segments word for word. Fail closed on an output mismatch.',
        train='One candidate, all eligible groups. Score native fresh ordinary 1024x1024 fused PNGs on 128 fixed '
              'MJHQ prompts against their real images, in 2048-dimensional Clean-FID space with unbiased '
              'covariance. The frozen separate/public incumbent and shared-input-only control reuse authenticated '
              'ordinary PNG and feature banks of the same checkpoint, generator, conditioning, noise and panels.',
        latency='In the same loaded session interleave separate, shared and fused, rotating that order one place '
                'left with each of 13 frozen prompts. Per arm 3 warmups + 10 measured runs; synchronized cached '
                'embedding through decoded PIL, including embedding load, excluding PNG compression/instrumentation. '
                'Measure speed as raw median latency. Reuse first 13 timed fused PNGs in train FID.',
        selection='Select fused only when fused FID128 is strictly lower than separate and fused/separate median '
                  'latency <= 1.05. Report speed ratio to both controls. No other candidates or tuned thresholds.',
        holdout='If selected, render fresh fused on 256 disjoint frozen public prompts. Compare with verified '
                'historical separate PNGs and report paired 8-group deletion t95 (seed 20261206). Include shared '
                'holdout if its earlier independent gate produced verified images. Do not generate any for this '
                'control. If separate wins training, publish the stop decision without new holdout images. '
                'This is a previously used public panel. Pairing does not remove cross-session sampler variance.',
        settings=dict(steps=4, resolution=1024, guidance=0., batch_size=1, sequence=256, raw_median_ratio_limit=1.05)))
    return digest(OUT / 'protocol.json')


def provenance():
    plan = read(OUT / 'protocol.json')
    require(all(digest(SHARED / k) == h for k,h in plan['shared'].items()) and
            all(digest(PUBLIC / k) == h for k,h in plan['public'].items()), 'Changed preregistered QKV inputs')


if __name__ == '__main__':
    print(registration())
