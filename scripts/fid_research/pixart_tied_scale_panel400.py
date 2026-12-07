"""Register a fresh 400-prompt ordinary-deployment confirmation of tied versus raw NVFP4 microscales."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from audit_next_round_data import lexical
from blackwell_quant.runtime import ROOT
from confirm_pixart_terminal import policy
from pixart_fid_kid_panel400 import OUT as PRIOR400, PANELS, PARENT
from pixart_last_step_fit import CONFIG, draw, read
from pixart_last_step_paired2000 import groups, objhash
from pixart_terminal_gradient import digest, record

OUT = PARENT.parent / 'tied_scale_confirm400_v1'
FITS = {k:PARENT.parent/n for k,n in [('raw','fullpanel_scale_fid400_v1'),('tied','tied_scale_fid400_v1')]}
SEED = 'pixart-tied-scales-ordinary-fresh400-v1/'


def register():
    old = read(PRIOR400/'protocol.json')['design']
    blocked = dict(old['excluded'])
    blocked[str((PRIOR400/'manifest.json').relative_to(ROOT))] = old['manifest_sha256']
    ids, texts = set(), set()
    for filename,h in blocked.items():
        p = ROOT/filename
        if digest(p)!=h:
            raise ValueError(f'Changed exclusion manifest {p}')
        other = read(p)
        ids.update(r['id'] for r in other)
        texts.update(lexical(r['prompt']) for r in other)
    pool = PANELS/'verification2000.json'
    all_rows = read(pool)
    registry = read(PANELS/'protocol.json')
    if (digest(pool)!=old['pool_sha256'] or registry['panels']['verification2000']!=dict(n=2000,sha256=digest(pool))
            or len(read(PRIOR400/'manifest.json'))!=400 or len(all_rows)!=2000):
        raise ValueError('Changed independent pool or FID/KID exclusion')
    available = [r for r in all_rows if r['id'] not in ids and lexical(r['prompt']) not in texts]
    if sorted(Counter(r['category'] for r in available).values())!=[80]*10:
        raise ValueError('Expected 800 unused prompts after all exclusions')
    rows = [available[i] for i in draw(available,SEED+'panel',40)]
    if (len({r['id'] for r in rows})!=400 or len({lexical(r['prompt']) for r in rows})!=400
            or any(r['split']!='verification2000' or r['id']!='mjhq:'+r['filename'] or Path(r['filename']).name!=r['filename'] for r in rows)):
        raise ValueError('Invalid confirmation manifest')
    labels = groups(rows)
    if any(sorted(Counter(r['category'] for r,l in zip(rows,labels,strict=True) if l==g).values())!=[4]*10 for g in range(10)):
        raise ValueError('Unbalanced paired deletion group')
    native = read(CONFIG)
    raw,tied = [read(FITS[k]/'design.json')['design'] for k in ('raw','tied')]
    if (tied['raw_protocol_sha256']!=digest(FITS['raw']/'design.json')
            or tied['prefix_protocol_sha256']!=raw['parent_sha256'] or raw['parent_sha256']!=digest(PARENT/'design.json')
            or tied['training_sha256']!=raw['fit_manifest_sha256'] or tied['development_sha256']!=raw['rerank_manifest_sha256']
            or raw['fit_manifest_sha256']!=digest(PARENT/'fit_manifest.json') or raw['rerank_manifest_sha256']!=digest(PARENT/'rerank_manifest.json')
            or any(tied[k]!=raw[k] for k in ('original_scale_sha256','settings','budgets'))
            or tied['training_real_sha256']!=raw['fit_real_sha256'] or tied['development_real_sha256']!=raw['rerank_real_sha256']):
        raise ValueError('Fitted scale families do not share the registered physical origin and training panels')
    path=OUT/'protocol.json'
    if not path.exists() and any((folder/f).exists() for folder in FITS.values() for f in
            ('fit_selection.json','selection.json','frozen_scales.safetensors','comparison160.json')):
        raise ValueError('Independent protocol must precede both fitted winners')
    record(OUT/'manifest.json',rows,immutable=True)
    spec=dict(n=400, sample_seed=SEED, reserved_pool_sha256=digest(pool), parent_panel_protocol_sha256=digest(PRIOR400/'protocol.json'),
        remaining_before_sampling=800,excluded=blocked,manifest_sha256=digest(OUT/'manifest.json'),ordered_ids_sha256=objhash([r['id'] for r in rows]),
        delete_labels_sha256=objhash(labels.tolist()),fit_protocol_sha256={k:digest(d/'design.json') for k,d in FITS.items()},
        original_scale_sha256=raw['original_scale_sha256'],settings=raw['settings'],budgets=raw['budgets'],native_config_sha256=digest(CONFIG),
        native_state_fingerprint=native['state_fingerprint'],scoring=policy(),
        gate='Freeze both winners at the first minimum of their registered actual FID400 grids. Run only if tied FID160 < '
             'SVD32 FID160 - 1e-6 and tied FID160 < raw FID160 - 1e-6. Otherwise publish the three development scores and skip before encoding or GPU use.',
        deployment='MJHQ prompt and seed, cached T5 embedding, original SVD32 native Nunchaku SM120 FF, 20 denoising calls, CFG 4.5, '
                   '1024 squared, batch 1. Each unique logical E4M3 tensor gets one ordinary uninstrumented trajectory per prompt. '
                   'Only the final FF at call 20 uses the selected packed wscales. Aliased physical tensors share generation, scores and timing.',
        generation_order='Use orders(rows, unique physical arms in SVD32/raw/tied order, namespace=tied-scale/generation). '
                         'Randomized cyclic orders in blocks within each category from the existing Latin schedule.',
        equivalence='Before measurement compare each distinct non-original installed policy to the physical replay on its own two captured '
                    'training prompts. Check native FF, final latent, decoded tensor and RGB. Training prompts are outside this 400.',
        primary='Ordinary tied minus SVD32 Clean-FID400, smaller is better. Report raw minus SVD32 and tied minus raw on identical prompts and reference images.',
        uncertainty='Ten category-balanced groups with four prompts per category per group. Remove the same prompt, candidate, control and real rows. '
                    'Paired delete-group t(9) intervals conditional on this fixed seed panel.',
        latency='Reuse the registered FID/KID alternating batch-1 ordinary benchmark. Three warmup plus ten timed prompts for each unique arm. '
                'CUDA synchronized runtime includes embedding lookup, 20 denoising calls, VAE and PIL, and native install/restore. '
                'One-time T5 encoding and image feature extraction are outside generation timing.',
        protocol_source_sha256=digest(Path(__file__)),schedule_source_sha256=digest(Path(__file__).with_name('pixart_fid_kid_panel400.py')))
    if path.exists() and read(path)['design']!=spec:
        raise ValueError('Frozen independent scale protocol changed')
    if not path.exists():
        record(path,dict(registered_utc=datetime.now(timezone.utc).isoformat(),design=spec),immutable=True)
    return rows,labels,spec


if __name__=='__main__':
    register()
