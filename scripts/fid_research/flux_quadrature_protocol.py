"""Preregister the original four-call FLUX.1-schnell terminal velocity quadrature."""
from pathlib import Path

from flux_lite_public_native import ROOT, ORIGINAL, WEIGHTS, cached_path
from flux_lite_qkv_protocol import OUT as SHARED, PUBLIC, read, require, digest, seal

OUT = ROOT / 'results/flux/terminal_quadrature_fid_v1'
LOCAL = ROOT / 'artifacts/calibration/flux_terminal_quadrature_fid_v1'
BF16 = ROOT / 'results/flux/common_bf16_final5000_v1/protocol.json'
TRAIN = SHARED / 'train_manifest.json'
HOLD = PUBLIC / 'quality_design.json'
ARMS = dict(stock=0., half_minus=-.5, half_plus=.5, minus=-1., plus=1.)
SCHEDULE = dict(timesteps=[1000.,750.,500.,250.], sigmas=[1.,.75,.5,.25,0.])


def rows(split):
    require(split in ('train','holdout'), 'Unknown split')
    source = read(TRAIN) if split == 'train' else read(HOLD)['rows']
    raw = read(ROOT / 'artifacts/data' / ('search.json' if split == 'train' else 'search_confirm256.json'))
    require(len(source) == len(raw) == (128 if split == 'train' else 256) and
            all(s == dict(r, embedding_path=str(cached_path(s).relative_to(ROOT)), embedding_sha256=digest(cached_path(s)))
                for s,r in zip(source,raw,strict=True)), 'Different conditioning, manifest or seed')
    return source


def register():
    tr, ho = rows('train'), rows('holdout')
    require(all(len({r[k] for r in tr+ho}) == 384 for k in ('id','prompt','filename')),
            'Overlap or duplicate between training and confirmation')
    require(read(HOLD)['official_checkpoint_sha256'] == WEIGHTS['official'] == digest(ORIGINAL),
            'Wrong original public Nunchaku checkpoint')
    paths = [TRAIN,HOLD,BF16,ROOT/'artifacts/data/search.json',ROOT/'artifacts/data/search_confirm256.json',
             SHARED/'official_noise.json', PUBLIC/'official_noise.json',
             ROOT/'results/flux/phase_local_error_v1/measurements.json']
    seal(OUT / 'protocol.json', dict(model='FLUX.1-schnell', native=WEIGHTS['official'],
        bf16=read(BF16)['physical']['component_sha256'], sources={str(f.relative_to(ROOT)):digest(f) for f in paths},
        panels=dict(train=128,holdout=256), image='1024x1024 RGB, CFG 0, batch1, 256 text tokens, cached BF16 conditioning',
        schedule=SCHEDULE, tf32=dict(matmul=False,cudnn=True), coefficients=ARMS, tie_order=list(ARMS),
        rationale='Existing matched generation and clean feature banks lack all four original native scheduler velocities. '
                  'Saved activation profiles sample internal layer inputs. Prior phase probe on other prompts measures '
                  'linear-layer errors, and the terminal weight suffix retains only the final velocity. Capture actual '
                  'original unit-checkpoint velocities and the resulting ordinary RGB before constructing the basis.',
        capture='Record all four BF16 model velocities, initial and terminal packed latents, tile-free per-step hashes, '
                'and stock ordinary PNG for each training prompt. Use a fresh stock Euler scheduler from the initial '
                'state and recorded velocities, verify every step, terminal latent and decoded RGB exactly. Use the '
                'original stock PNG as FID control, with one four-denoiser capture shared by all five decoded candidates.',
        geometry='At each training prompt compute the 4x4 channel/token mean velocity Gram, full-state RMS and '
                 'adjacent RMS/cosines. Project the pooled Gram onto the orthonormal 3D zero-sum time subspace. '
                 'Use its leading unit eigenvector; fix sign by the largest absolute coefficient. Compute corrections '
                 'as a sum of v0-v3, v1-v3, v2-v3 so constant velocity is bit-exact. Multiply direction by a '
                 'single scale so max training correction RMS / stock latent RMS equals 4% before BF16, capped at '
                 'L1 coefficient norm 0.5. Report every realized BF16 amplitude ratio on training; reject if above 4.5%.',
        objective='Use actual ordinary-prefix, VAE decoded and saved clean-image FID128 to choose signed alpha '
                  'in [0,-.5,+.5,-1,+1]. First minimum wins; do not extrapolate. Every nonzero candidate uses the '
                  'same closed-loop four Euler velocities as stock. Fixed absolute coefficients at deployment. '
                  'No test-set or teacher velocity fitting, additional denoiser evaluations, or encoder changes.',
        holdout='If alpha is nonzero compare fresh ordinary original NVFP4 stock/corrected, then BF16 stock/corrected, '
                'on the 256 frozen disjoint prompts. Each precision times stock and corrected in one session in '
                'alternating order on its first 13 ordinary prompt pairs with three warmups and ten measured calls. '
                'Pair prompt-deletion uncertainty (8 groups, seed 20261206); report within-precision differences, '
                'native timing ratios and the precision-by-correction interaction. Shared panels previously used in '
                'other studies. If train selects stock, stop. A transferable BF16 gain is evidence for scheduling.',
        real_train_sha256=[digest(Path(r['reference_image'])) for r in tr],
        real_holdout_sha256=[digest(Path(r['reference_image'])) for r in ho]))
    return digest(OUT / 'protocol.json')


def bound():
    plan = read(OUT/'protocol.json')
    require(all(digest(ROOT/k) == h for k,h in plan['sources'].items()), 'Changed frozen inputs')
    return plan


if __name__ == '__main__':
    print(register())
