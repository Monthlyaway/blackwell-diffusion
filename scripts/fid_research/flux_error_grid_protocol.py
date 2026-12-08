"""Freeze the disjoint calibration prompts, score panels and physical source for the time-grid study."""
from collections import Counter

from flux_lite_public_native import ROOT
from flux_lite_qkv_protocol import read, digest, require, seal
from flux_quadrature_protocol import BF16, TRAIN, HOLD, rows as quality_rows

OUT = ROOT / 'results/flux/error_grid_fid_v1'
LOCAL = ROOT / 'artifacts/calibration/flux_error_grid_fid_v1'
POOL = ROOT / 'results/fid_protocol/search400.json'
REAL = ROOT / 'results/fid_protocol/real_fit2500'
VERIFICATION = ROOT / 'results/fid_protocol/verification2000.json'
FINAL = ROOT / 'results/fid_protocol/final5000.json'
INPUTS = (TRAIN, HOLD, BF16, REAL/'protocol.json', REAL/'manifest.json', REAL/'features.npz',
          VERIFICATION, FINAL,
          ROOT/'results/flux/phase_local_error_v1/measurements.json',
          ROOT/'results/flux/terminal_quadrature_fid_v1/protocol.json',
          ROOT/'artifacts/models/flux/scheduler/scheduler_config.json', POOL, OUT/'design.md')


def normalized(text):
    return ' '.join(text.casefold().split())


def register():
    from blackwell_quant.runtime import encoder_cache_key
    tr, held = quality_rows('train'), quality_rows('holdout')
    excluded = tr + held + read(REAL/'manifest.json') + read(VERIFICATION) + read(FINAL)
    forbidden = {normalized(r['prompt']) for r in excluded}
    ids = {r['id'] for r in excluded}
    pool = read(POOL)
    manifest = OUT/'calibration.json'
    if manifest.exists():
        # Cache expansion cannot substitute an earlier row for one already registered.
        selected = read(manifest)
    else:
        selected, count = [], Counter()
        for row in pool:
            emb = ROOT/'artifacts/embeddings/flux'/(encoder_cache_key(row)+'.pt')
            if (count[row['category']] < 2 and row['id'] not in ids
                    and normalized(row['prompt']) not in forbidden and emb.is_file()):
                selected.append(dict(row, embedding_path=str(emb.relative_to(ROOT)), embedding_sha256=digest(emb)))
                count[row['category']] += 1
    originals = {r['id']: r for r in pool}
    for row in selected:
        donor = originals[row['id']]
        path = ROOT/'artifacts/embeddings/flux'/(encoder_cache_key(row)+'.pt')
        require(row == dict(donor, embedding_path=str(path.relative_to(ROOT)), embedding_sha256=digest(path))
                and row['id'] not in ids and normalized(row['prompt']) not in forbidden, 'Changed calibration source')
    counts = Counter(r['category'] for r in selected)
    require(len(selected) == len({r['id'] for r in selected}) == len({normalized(r['prompt']) for r in selected}) == 20
            and len(counts) == 10 and set(counts.values()) == {2}, 'Expected two disjoint prompts in ten categories')
    seal(manifest, selected)
    source = read(ROOT/'results/flux/terminal_quadrature_fid_v1/protocol.json')
    require(source['bf16'] == read(BF16)['physical']['component_sha256'], 'Different BF16 teacher')
    signature = dict(assets={str(p.relative_to(ROOT)):digest(p) for p in (*INPUTS, manifest)},
                     original_nvfp4=source['native'], bf16=source['bf16'], calibration=20, train=128, holdout=256,
                     fit_real=2500, width_bounds=[.1875,.3125], alphas={'stock':0.,'half':.5,'full':1.},
                     tie_order=['stock','half','full'], delete_groups=8, deletion_seed=20261206)
    seal(OUT/'protocol.json',signature)
    return digest(OUT/'protocol.json')


if __name__ == '__main__':
    print(register())
