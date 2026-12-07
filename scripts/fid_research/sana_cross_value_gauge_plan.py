"""Freeze the CPU SANA V/O projection diagnostic before reading response values."""
import os
from pathlib import Path

import sana_official_int4_audit as audit
import sana_public_channel_scale as prior
import sana_public_nvfp4_eval as stock

OUT = audit.OUT.parent/'cross_value_gauge_v1'
ROOT, require, digest, read = stock.ROOT, stock.require, stock.digest, stock.read
SPLITS = ['activations','heldout_activations']
ARMS = ['public','official','v_smooth','gauge','repack_one','repack_d']


def register():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Use CPU')
    source = read(prior.SOURCE)
    require(digest(prior.SOURCE)==prior.SOURCE_SHA,'Changed prior capture authentication')
    official = read(audit.OUT/'audit.json')['weights']
    models = {audit.release.DIRECTORY/audit.release.WEIGHT:official['files'][audit.release.WEIGHT]['sha256'],
              audit.fp4.LOCAL_MODEL:official['base_transformer_sha256'],prior.response.MODELDIR/'transformer_blocks.safetensors':
              source['source_sha256'][str((prior.response.MODELDIR/'transformer_blocks.safetensors').relative_to(ROOT))]}
    paths = {str(p.relative_to(ROOT)):s for p,s in models.items()}
    paths.update({p:s for p,s in source['source_sha256'].items() if any(p.startswith(f'artifacts/calibration/sana/{split}/') for split in SPLITS)
                  or p.startswith('artifacts/embeddings/sana/')})
    require(all(digest(ROOT/p)==s for p,s in paths.items()),'Different capture, embedding or model bytes')
    plan = dict(status='preregistered CPU diagnostic', inputs=paths, prior_capture_report_sha256=digest(prior.SOURCE),
        official_audit_sha256=digest(audit.OUT/'audit.json'), fit_prompt_ids=source['prompt_ids'][:8],
        heldout_prompt_ids=source['prompt_ids'][8:], design_sha256=digest(Path(__file__).resolve()), arms=ARMS,
        selection='No fitted activation hyperparameters. All 20 blocks. One release-derived V multiplier per channel fitted on weights; include every arm and both splits.',
        weight='Decode every logical weight. Compute official raw O and O diag(d) against BF16, separated main and rank; column-norm ratio vs 1/d and relative residual. Verify packed bytes by independent upstream packer.',
        scope='Cross-attention 20 heads x 112 contiguous channels. At fixed Q/K, attention commutes with V channel gains. Check real fixed-Q projections for both archived splits and compare teacher replay with archived GPU attended tokens.',
        rows='8 disjoint fit + 8 heldout BF16 prompts; all 20 calls. Select one recorded row from each CFG branch in every call by cyclic index (prompt+step) modulo archived branch count. Equal cell weighting; 320 tokens per split per block.',
        transforms='public and official original releases. v_smooth multiplies public V and runtime smooth by d without correcting rank down. gauge additionally divides public rank-down columns by d. repack_one and repack_d subtract the same public rank in teacher coordinates, divide main columns by 1 or d and requantize E2M1/group16 with nearest E4M3 group absmax/6 and original public row outer/smooth. BF16 V and down words transformed before replay; pack/unpack controls.',
        metrics='Full-matrix relative Frobenius. Projection output relative L2 against ordinary torch BF16 teacher on recorded O inputs with ideal V scaling. Separate signed static weight, activation quantizer and arithmetic residuals and squared interaction. Independent CPU SDPA on real Q, cached valid caption K and actual released or transformed V weights/bias. Report actual V output on fixed attention and teacher CPU vs archived BF16 attended inputs. No image FID or GPU timing.',
        promotion='Only a repack with lower heldout output error than both public stock and identical one-gauge repack warrants further native investigation. No gain sweep or GPU run in this study.')
    require((OUT/'protocol.json').exists() or not (OUT/'measurements.json').exists(),'Late registration')
    stock.freeze(OUT/'protocol.json',plan)
    return plan


if __name__=='__main__':
    register()
