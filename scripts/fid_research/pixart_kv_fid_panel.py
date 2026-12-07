"""Reserve search and unseen ordinary-deployment panels for mask-aware PixArt K/V fitting."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from audit_next_round_data import lexical
from confirm_pixart_terminal import policy
from pixart_last_step_fit import CONFIG, read
from pixart_last_step_paired2000 import objhash
from pixart_terminal_gradient import record
from prepare_data import official_seed
from real_fit_reference import DATA, HISTORICAL, PANELS, REGISTERED
from search_fid_features import ROOT, digest


OUT = ROOT / 'results/pixart/masked_kv_fid_v1'
GAIN_PAIRS = [[0., 0.], [1., 0.], [0., 1.], [1., 1.], [.5, .5]]
PLAN = OUT / 'protocol.json'
SEARCH = OUT / 'search200.json'
CONFIRM = OUT / 'confirm800.json'


def training_sources():
    bank = PANELS / 'real_fit2500'
    cert = read(bank / 'protocol.json')
    registry = read(PANELS / 'protocol.json')
    paths = {DATA / (k + '.json'): registry['excluded_manifest_sha256'][k] for k in HISTORICAL}
    paths.update({PANELS / (k + '.json'): registry['panels'][k]['sha256'] for k in REGISTERED})
    paths[bank / 'manifest.json'] = cert['manifest_sha256']
    for path in sorted(DATA.glob('*_encode_exploration.json')):
        paths[path] = digest(path)
    excluded = []
    for path, signature in paths.items():
        if digest(path) != signature:
            raise ValueError(f'Exclusion source changed: {path}')
        excluded.extend(read(path))
    return cert, paths, excluded


def sample_unseen(meta, archive, excluded):
    ids = {r['id'] for r in excluded}
    prompts = {lexical(r['prompt']) for r in excluded}
    def fingerprint(member):
        info = archive.getinfo(member)
        return info.CRC, info.file_size
    images = {fingerprint(f"{r['category']}/{r['filename']}.jpg") for r in excluded if r['id'].startswith('mjhq:')}
    groups = defaultdict(list)
    for name in sorted(meta, key=lambda k: sha256(('pixart-kv-mask-confirm800-v1/' + k).encode()).digest()):
        text = lexical(meta[name]['prompt'])
        category = meta[name]['category']
        identifier = 'mjhq:' + name
        member = f'{category}/{name}.jpg'
        if len(groups[category]) == 80 or not text or identifier in ids or text in prompts:
            continue
        signature = fingerprint(member)
        if signature in images:
            continue
        path = DATA / 'mjhq_images' / member
        groups[category].append(dict(id=identifier, filename=name, prompt=meta[name]['prompt'], category=category,
                                     source='MJHQ-30K', seed=official_seed(name), split='masked_kv_confirm800',
                                     reference_image=str(path)))
        ids.add(identifier)
        prompts.add(text)
        images.add(signature)
    if len(groups) != 10 or any(len(group) != 80 for group in groups.values()):
        raise ValueError('Insufficient unique prompts for all ten categories')
    return [r for batch in zip(*(groups[k] for k in sorted(groups)), strict=True) for r in batch]


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    cert, sources, excluded = training_sources()
    archive_path = DATA / 'sources/mjhq/mjhq30k_imgs.zip'
    metadata = DATA / 'sources/mjhq/meta_data.json'
    if digest(archive_path) != cert['archive_sha256'] or digest(metadata) != cert['metadata_sha256']:
        raise ValueError('Pinned MJHQ source archive bytes changed')
    query = read(PANELS / 'search400.json')[:200]
    if len(query) != 200 or sorted(Counter(r['category'] for r in query).values()) != [20]*10:
        raise ValueError('Expected 200 balanced search prompts')
    with ZipFile(archive_path) as archive:
        confirm = sample_unseen(read(metadata), archive, excluded)
        for r in confirm:
            path = Path(r['reference_image'])
            content = archive.read(f"{r['category']}/{r['filename']}.jpg")
            if path.exists():
                if path.read_bytes() != content:
                    raise ValueError(f'Changed MJHQ reference {path}')
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                    tmp.write(content)
                Path(tmp.name).replace(path)
    record(SEARCH, query, immutable=True)
    record(CONFIRM, confirm, immutable=True)
    scope = ROOT / 'results/pixart/fid_kid_scope_baselines400_v1/completion.json'
    plan = dict(model='PixArt-Σ', candidates=GAIN_PAIRS, search_manifest_sha256=digest(SEARCH),
                confirm_manifest_sha256=digest(CONFIRM), source_config_sha256=digest(CONFIG), scorer=policy(),
                search_reference_ordered_sha256=objhash([digest(Path(r['reference_image'])) for r in query]),
                confirm_reference_ordered_sha256=objhash([digest(Path(r['reference_image'])) for r in confirm]),
                excluded={str(p.relative_to(ROOT)):v for p,v in sources.items()},
                metadata_sha256=cert['metadata_sha256'], archive_sha256=cert['archive_sha256'],
                panel_source_sha256=digest(Path(__file__)), motivating_experiment_sha256=digest(scope),
                settings=dict(resolution=1024, steps=20, guidance=4.5, batch=1, generation_matmul_tf32=False, generation_cudnn_tf32=True),
                fitting='Mask-aware rank32 K/V correction from calibration text only. Freeze both families before any image search.',
                search='Select first minimum ordinary clean FID200 on 200 matched MJHQ references. Five points scale the K/V family '
                       'updates in the existing BF16 up matrices, with both residual FP4 paths still active. All 280 projections use native NVFP4.',
                confirm='Evaluate the selected pure native point, unmodified pure native SVD32 and 224/280 native SVD32 with BF16 text K/V '
                        'on 800 new matched prompts. Run even when zero wins. Equal physical parameters share their generation.',
                uncertainty='Ten category-balanced delete groups, same row deletion in every arm and the reference, two-sided t(9) '
                            'paired prompt sensitivity on the fixed generation seeds; intervals are unadjusted.',
                primary='Selected all-native weights minus original all-native SVD32 FID800.',
                secondary='Selected weights minus BF16 text K/V protected SVD32; paired FID800 and separately measured deployment latency.',
                timing='Interleaved ordinary deployment, same 3 warmup and 10 timed prompt/seed rows per unique physical configuration.')
    record(PLAN, plan, immutable=True)
    return plan, query, confirm


def register():
    if not PLAN.exists():
        return prepare()
    plan = read(PLAN)
    if (plan['panel_source_sha256'] != digest(Path(__file__)) or plan['search_manifest_sha256'] != digest(SEARCH)
            or plan['confirm_manifest_sha256'] != digest(CONFIRM) or plan['source_config_sha256'] != digest(CONFIG)
            or plan['candidates'] != GAIN_PAIRS or plan['scorer'] != policy()):
        raise ValueError('K/V search or independent protocol changed')
    return plan, read(SEARCH), read(CONFIRM)


if __name__ == '__main__':
    prepare()
