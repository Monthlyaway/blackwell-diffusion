"""Freeze the FID objective, optimizer comparison and fresh panels for full-trajectory calibration."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from audit_next_round_data import lexical
from pixart_kv_fid_panel import DATA, OUT as GRID, sample_unseen, training_sources
from pixart_last_step_fit import CONFIG, read
from pixart_last_step_paired2000 import objhash
from pixart_terminal_gradient import digest, record

OUT = GRID.parent / 'trajectory_gain_fid_v1'
SIZES = {'fit':40, 'search':100, 'confirm':400}
RADII = [0.25, 0.5]


def prepare():
    plan, paths, blocked = training_sources()
    additional = [GRID/'confirm800.json', GRID.parent/'oof_step_ordinary400_v1/manifest.json',
                  GRID.parent/'tied_scale_confirm400_v1/manifest.json']
    for path in additional:
        paths[path] = digest(path)
        blocked.extend(read(path))
    metadata = DATA/'sources/mjhq/meta_data.json'
    archive = DATA/'sources/mjhq/mjhq30k_imgs.zip'
    if digest(metadata) != plan['metadata_sha256'] or digest(archive) != plan['archive_sha256']:
        raise ValueError('MJHQ source differs from the registered corpus')
    selection = read(GRID/'selection.json')
    if selection['gains'] != [0.5, 0.5] or selection['n'] != 200:
        raise ValueError('Missing original five-point FID optimization')
    panels = {}
    with ZipFile(archive) as bundle:
        pool = iter(sample_unseen(read(metadata), bundle, blocked))
        for role, n in SIZES.items():
            rows = [dict(next(pool), split='trajectory_gain_' + role) for _ in range(n)]
            if sorted(Counter(r['category'] for r in rows).values()) != [n//10]*10:
                raise ValueError('Unbalanced trajectory panel')
            for r in rows:
                path = Path(r['reference_image'])
                data = bundle.read(f"{r['category']}/{r['filename']}.jpg")
                if path.is_file():
                    if path.read_bytes() != data:
                        raise ValueError('Reference image changed')
                else:
                    path.parent.mkdir(exist_ok=True, parents=True)
                    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                        tmp.write(data)
                    Path(tmp.name).replace(path)
            record(OUT/(role+'.json'),rows,immutable=True)
            panels[role] = dict(n=n, manifest=digest(OUT/(role+'.json')),
                                images=objhash([digest(Path(r['reference_image'])) for r in rows]))
    selection_path = GRID/'selection.json'
    spec = dict(model='PixArt-Σ',config=digest(CONFIG),grid_selection=digest(selection_path),
                calibration=digest(GRID.parent/'text_kv_fid_v1/calibration/completion.json'),
                center=selection['gains'], panels=panels, source_sha256=digest(Path(__file__)),
                excluded={str(p.relative_to(OUT.parents[2])):v for p,v in paths.items()},
                real2500=digest(GRID.parents[1]/'fid_protocol/real_fit2500/real_fit2500.json'),
                settings=read(GRID/'protocol.json')['settings'], scorer=read(GRID/'protocol.json')['scorer'],
                objective='Empirical clean FID between all 40 ordinary-resolution fixed-reduction native generations and '
                          '2500 distinct real training features. Both gradient estimators share the same 40 image cotangents.',
                update='Differentiate two gains scaling the existing, frozen BF16 K/V up-matrix corrections. Full adjoint '
                       'includes the 20 denoiser evaluations and complete multistep scheduler history. Terminal truncation '
                       'uses the final evaluation only. Activation quantization, BF16 casting and pixel rounding use '
                       'straight-through approximations. Normalize each two-vector by its max absolute component and descend.',
                radii=RADII, search='On 100 new prompts measure baseline (0,0), center, and both lengths along each gradient. '
                        'Fixed reduction for all search generations. For each optimizer separately, choose the first minimum '
                        'matched FID100 in center, radius .25, radius .5 order. Aliased physical arms generated once. '
                        'The original (0,0) is an external comparison and is ineligible unless proposed by the update.',
                confirm='Freeze full- and terminal-gradient winners. On 400 new prompts compare both, grid center, '
                        'original SVD32 and BF16-protected text K/V SVD32 in ordinary deployment. Always evaluate. '
                        'Primary paired difference full minus grid center, secondary full minus terminal and both reference baselines. '
                        'Ten category-balanced paired deletion groups; separate interleaved 3 warmup/10 timed ordinary calls per arm.',
                pilot='One of the 40 fit rows. Verify identical 1024 RGB/latent on two fixed-order physical forwards, '
                      'stage shapes, nonzero finite full gradient, scheduler replay, all 20 gradient contributions and GPU memory. '
                      'N=1 pilot uses a linear readout of clean features only for integration; it supplies no training gradient.')
    path = OUT/'protocol.json'
    if path.exists():
        if read(path)['spec'] != spec:
            raise ValueError('Full-trajectory protocol changed')
    else:
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),spec=spec,
               grid_confirm_scored=(GRID/'confirmation.json').exists()),immutable=True)
    return spec


def load():
    spec = read(OUT/'protocol.json')['spec']
    if (spec['source_sha256'] != digest(Path(__file__)) or spec['grid_selection'] != digest(GRID/'selection.json')
            or spec['config'] != digest(CONFIG) or spec['radii'] != RADII):
        raise ValueError('Trajectory protocol or starting configuration changed')
    panels = {}
    for role,n in SIZES.items():
        path = OUT/(role+'.json')
        rows = read(path)
        if (len(rows) != n or digest(path) != spec['panels'][role]['manifest']
                or objhash([digest(Path(r['reference_image'])) for r in rows]) != spec['panels'][role]['images']):
            raise ValueError('Changed trajectory prompts or references')
        panels[role] = rows
    combined = sum(panels.values(),[])
    if len({r['id'] for r in combined}) != len(combined) or len({lexical(r['prompt']) for r in combined}) != len(combined):
        raise ValueError('Trajectory panels overlap')
    return spec,panels


if __name__ == '__main__':
    prepare()
    load()
