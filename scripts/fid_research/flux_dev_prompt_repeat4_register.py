"""Freeze a single four-row FLUX-dev native repeat perturbation before measuring FID or routes."""
from datetime import datetime, timezone
from pathlib import Path

from atomic_metadata import atomic_write_text
from verify_flux_prompt_gain import digest, read, require
import json

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'results/flux_dev'
OUT = BASE/'prompt_gain_repeat4_v1'
DONOR = BASE/'prompt_gain_fid_v1'
PRIOR = BASE/'repeat_features4_v1'
SEARCH = BASE/'direct_fid_gains_v1'
SHARED = ROOT/'results/flux/prompt_gain_transfer_v1'
TRAIN = ROOT/'artifacts/data/search.json'
VALID = ROOT/'artifacts/data/search_confirm256.json'
REAL = ROOT/'results/fid_protocol/real_fit2500/features.npz'


def register():
    src = [TRAIN, VALID, REAL, Path(__file__), ROOT/'src/blackwell_quant/evaluation.py', SEARCH/'design.json',
           PRIOR/'input_audit.json', PRIOR/'result.json', SHARED/'routes.json',
           *[DONOR/p for p in ('selection.json','train_verification.json','protocol.json','train_sources.json','train_features.npz')],
           *[Path(__file__).with_name(s+'.py') for s in ('flux_prompt_response','sana_budget_fid_math',
             'flux_dev_repeat_features','flux_dev_repeat_inputs','flux_schnell_prompt_verify','verify_flux_prompt_gain')]]
    protocol = dict(sources={str(p.relative_to(ROOT)):digest(p) for p in src},
                    first_four=[r['id'] for r in read(TRAIN)[:4]],
                    design='Reconstruct the frozen pooled-CLIP dev fit with 128 prompt/seed pairs, four original folds, '
                           'native FF gain 1 vs 1.0625 and fixed real2500. Use the four pre-existing overlaps in manifest order. '
                           'Feature-extract the four original unit PNGs and the four historical same-seed smoke/native PNGs '
                           'as separate equal-size CPU batches of four under the identical clean Inception checkpoint, code and thread count. '
                           'Overwrite exactly the first four unit feature rows in two copies of the original bank, identically preserving '
                           'all other unit, all challenger, real, and CLIP rows. Fit unchanged flux_prompt_response.fit twice.',
                    tests='For each arm verify fitted labels, coefficients, OOF FID and mask against an independent row-factor SVD implementation. '
                          'Report smoke minus re-extracted original for all four individual full-bank symmetric replacement labels, and '
                          'summaries and sign changes for unaffected 124 labels; also compare forward/reverse shifts, OOF high assignments, '
                          'fold FID, selected rule, held-out adaptive and selected mask on existing 256 CLIP inputs only. '
                          'No held-out image loading or scoring. Descriptive finite-bank perturbation, no population CI. '
                          'The original published GPU-feature bank is a numerical bridge, not the primary comparator.')
    p = OUT/'protocol.json'
    OUT.mkdir(parents=True,exist_ok=True)
    if p.exists():
        require(read(p)['plan'] == protocol,'Different registered repeat study')
    else:
        require(not any(OUT.iterdir()),'Repeat study must be registered first')
        atomic_write_text(p,json.dumps(dict(registered_utc=datetime.now(timezone.utc).isoformat(),plan=protocol),
                                     allow_nan=False,indent=2)+'\n')
    return protocol


if __name__ == '__main__':
    register()
