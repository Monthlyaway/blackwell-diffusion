"""Freeze the text-calibration, FID search and independent confirmation panels for SANA K/V."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from audit_next_round_data import lexical
from pixart_kv_fid_panel import training_sources
from pixart_last_step_paired2000 import objhash
from prepare_data import official_seed
from promote_pixart import complete_references
from real_fit_reference import DATA, PANELS, read
from search_fid_features import ROOT, digest
from search_gains import record

OUT = ROOT / 'results/sana/masked_kv_fid_transfer_v1'
FILES = {'fit': 'calibration.json', 'diagnostic': 'calibration_diagnostic.json',
         'search': 'search128.json', 'confirm': 'confirm400.json'}
COUNTS = {'fit': 250, 'diagnostic': 60, 'search': 128, 'confirm': 400}
INITIAL_GAINS = [[0., 0.], [.5, .5], [1., 1.], [1., 0.], [0., 1.]]


def stratified(rows, salt, count):
    by_category = defaultdict(list)
    for row in sorted(rows, key=lambda r: sha256((salt + '/' + r['id']).encode()).digest()):
        by_category[row['category']].append(row)
    chosen = []
    active = [iter(v) for _, v in sorted(by_category.items())]
    while active:
        remaining = []
        for group in active:
            row = next(group, None)
            if row is not None:
                chosen.append(row)
                if len(chosen) == count:
                    return chosen
                remaining.append(group)
        active = remaining
    raise ValueError('Insufficient calibration prompts')


def unseen_confirm(metadata, excluded, archive):
    used_ids = {r['id'] for r in excluded}
    used_text = {lexical(r['prompt']) for r in excluded}

    def signature(category, name):
        f = archive.getinfo(category + '/' + name + '.jpg')
        return (f.CRC, f.file_size)

    used_images = {signature(r['category'], r['filename']) for r in excluded if r['id'].startswith('mjhq:')}
    pools = defaultdict(list)
    for name in sorted(metadata, key=lambda n: sha256(('sana-masked-kv-confirm400-v1/' + n).encode()).digest()):
        entry = metadata[name]
        category = entry['category']
        text = lexical(entry['prompt'])
        key = 'mjhq:' + name
        if len(pools[category]) >= 40 or key in used_ids or not text or text in used_text:
            continue
        sig = signature(category, name)
        if sig in used_images:
            continue
        path = DATA / 'mjhq_images' / category / (name + '.jpg')
        pools[category].append(dict(id=key, filename=name, prompt=entry['prompt'], category=category,
                                    source='MJHQ-30K', seed=official_seed(name), split='sana_masked_kv_confirm400',
                                    reference_image=str(path)))
        used_ids.add(key)
        used_text.add(text)
        used_images.add(sig)
    if len(pools) != 10 or any(len(v) != 40 for v in pools.values()):
        raise ValueError('Incomplete held-out category quotas')
    return [r for ordered in zip(*(v for _, v in sorted(pools.items())), strict=True) for r in ordered]


def validate_rows(panels, final):
    rows = sum((panels[k] for k in FILES), [])
    if any(len(panels[k]) != n for k, n in COUNTS.items()):
        raise ValueError('Wrong panel size')
    for field, norm in [('id', str), ('prompt', lexical)]:
        keys = {norm(r[field]) for r in rows}
        if len(keys) != len(rows) or keys & {norm(r[field]) for r in final}:
            raise ValueError('Overlapping row identities or prompt texts')
    if sorted(Counter(r['category'] for r in panels['confirm']).values()) != [40] * 10:
        raise ValueError('Unbalanced independent confirmation')


def prepare():
    certificate, sources, previous = training_sources()
    mixed = ROOT / 'results/pixart/masked_kv_fid_v1/confirm800.json'
    sources[mixed] = digest(mixed)
    previous.extend(read(mixed))
    inputs = read(DATA / 'search.json') + read(DATA / 'search_confirm256.json')
    # The older development images and scores are unused. Take each eligible text once.
    pool, seen = [], set()
    for row in inputs:
        t = lexical(row['prompt'])
        if t and t not in seen:
            seen.add(t)
            pool.append(row)
    diagnostic = stratified(pool, 'sana-kv-local-diagnostic', 60)
    held = {r['id'] for r in diagnostic}
    train = stratified([r for r in pool if r['id'] not in held], 'sana-kv-local-fit', 250)
    search = read(PANELS / 'search400.json')[:128]
    path = DATA / 'sources/mjhq/mjhq30k_imgs.zip'
    metadata = DATA / 'sources/mjhq/meta_data.json'
    if digest(metadata) != certificate['metadata_sha256']:
        raise ValueError('MJHQ metadata changed')
    with ZipFile(path) as archive:
        confirm = unseen_confirm(read(metadata), previous, archive)
    panels = dict(fit=train, diagnostic=diagnostic, search=search, confirm=confirm)
    validate_rows(panels, read(PANELS / 'final5000.json'))
    reference_archive = complete_references(search + confirm)
    if reference_archive != certificate['archive_sha256']:
        raise ValueError('MJHQ reference archive changed')
    for role, rows in panels.items():
        record(OUT / FILES[role], rows, immutable=True)
    config = ROOT / 'results/sana/search1024/svd_iter_r32/config.json'
    plan = dict(model='SANA-1.6B', stage_counts=COUNTS, row_files=FILES,
                source_manifests_sha256={str(p.relative_to(ROOT)): v for p, v in sources.items()},
                manifests={k: digest(OUT / f) for k, f in FILES.items()},
                reference_archive_sha256=reference_archive, metadata_sha256=certificate['metadata_sha256'],
                reference_hashes={k: objhash([digest(Path(r['reference_image'])) for r in panels[k]]) for k in ('search','confirm')},
                code_sha256=digest(Path(__file__)), source_config_sha256=digest(config),
                calibration='Text only from earlier development manifests. Use 250 fitting prompts and 60 disjoint diagnostics. '
                            'Freeze a masked ridge direction in each of 40 logical rank32 up matrices. Local MSE does not select gains.',
                initial_gains=INITIAL_GAINS, proposal_grid=[0., .25, .5, .75, 1.],
                optimizer='Measure matched clean FID128 for five deployments. Center the local feature surface on the measured half step. '
                          'Use the average of two measured parallel edge differences per axis to model the K and V feature slopes. '
                          'Evaluate exact plug-in FID on the predicted features at all 25 grid points. Render the physical proposal if new. '
                          'Select lowest actual image FID128 including baseline; ties prefer initial gain order, then the extra proposal.',
                search_reference='128 generated samples per candidate and their 128 matched MJHQ reference images',
                confirmation='400 unseen MJHQ prompts, 40 per category, same diffusion seeds across all physical arms. '
                             'Evaluate frozen winner and baseline once each in ordinary native deployment. '
                             'Ten paired, category-balanced delete groups; two-sided t(9) prompt-sensitivity interval. '
                             'Three warmups and ten timed batch-one calls per physical arm, excluding setting installation and PNG writing.',
                deployment=dict(steps=20, resolution=1024, guidance=4.5, batch_size=1, native_projections=200, rank=32),
                final_manifest_sha256=digest(PANELS / 'final5000.json'),
                promotion='Distinct packed weights, lower ordinary FID400, and median latency at most 1.05x base. '
                          'Freeze that decision before scoring it on the common 5000 rows; rerun baseline if a compatible source is unavailable.')
    record(OUT / 'design.json', plan, immutable=True)
    return search, confirm, plan


def load_panels():
    design = read(OUT / 'design.json')
    if (design['code_sha256'] != digest(Path(__file__)) or design['initial_gains'] != INITIAL_GAINS or
            any(digest(OUT / path) != design['manifests'][role] for role, path in FILES.items()) or
            digest(PANELS / 'final5000.json') != design['final_manifest_sha256']):
        raise ValueError('Frozen SANA design or panel changed')
    panels = {role: read(OUT / path) for role, path in FILES.items()}
    validate_rows(panels, read(PANELS / 'final5000.json'))
    return panels['search'], panels['confirm'], design


if __name__ == '__main__':
    prepare()
    load_panels()
