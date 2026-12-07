"""Register a previously unused, balanced MJHQ400 for the time-dependent PixArt K experiment."""
from collections import Counter, defaultdict
from hashlib import sha256
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from audit_next_round_data import lexical
from confirm_pixart_terminal import policy
from pixart_kv_fid_panel import training_sources
from pixart_last_step_fit import read
from pixart_last_step_paired2000 import objhash
from pixart_terminal_gradient import record
from prepare_data import official_seed
from real_fit_reference import DATA, PANELS
from search_fid_features import ROOT, digest

OUT = ROOT / 'results/pixart/time_contrast_fid_v1'
MANIFEST = OUT / 'fresh400.json'
PROTOCOL = OUT / 'confirm_protocol.json'
CACHE_LOCK = OUT / 'cached_exclusion.json'
ARCHIVE = DATA / 'sources/mjhq/mjhq30k_imgs.zip'
METADATA = DATA / 'sources/mjhq/meta_data.json'
NAMESPACE = 'pixart-time-contrast-k-confirm400-v1/'
DESIGN = '3ab6d87bcf68108dac29d095cce81b75a36ac3970872559f608c7fb4a509ce21'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def prior_panels():
    cert, sources, _ = training_sources()
    final = read(PANELS / 'unified_native_final5000/protocol.json')['files']['final_manifest']
    require(sources[ROOT / final['path']] == final['sha256'], 'Unregistered common final panel')
    paths = set(sources)
    for folder, dirs, files in os.walk(OUT.parent):
        dirs[:] = sorted(d for d in dirs if d not in {'rows', 'images', 'features', 'weights', OUT.name}
                         and 'final5000' not in d and d != 'test5000')
        for name in files:
            if not re.fullmatch(r'(?:[\w.-]*manifest[\w.-]*|(?:fit|search|confirm|validation|training|screen|local)\d*)\.json', name):
                continue
            path = Path(folder) / name
            with path.open() as stream:
                if not stream.read(80).lstrip().startswith('['):
                    continue
            rows = read(path)
            if rows and all(isinstance(r, dict) and isinstance(r.get('id'), str) and isinstance(r.get('prompt'), str) for r in rows):
                paths.add(path)
    mandatory = ('trajectory_gain_fid_v1/fit.json', 'trajectory_gain_fid_v1/search.json', 'trajectory_gain_fid_v1/confirm.json',
                 'masked_kv_fid_v1/search200.json', 'masked_kv_fid_v1/confirm800.json', 'oof_step_ordinary400_v1/manifest.json',
                 'tied_scale_confirm400_v1/manifest.json','large_real_fid_kid_confirm400_v1/manifest.json')
    require(all(OUT.parent / s in paths for s in mandatory), 'Missing a previously registered validation or fit panel')
    return cert, {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def cache_key(prompt):
    return sha256(prompt.encode()).hexdigest()[:24]


def freeze_cache():
    if CACHE_LOCK.is_file():
        return read(CACHE_LOCK)
    cache = ROOT / 'artifacts/embeddings/pixart'
    keys = sorted(p.stem for p in cache.glob('*.pt') if re.fullmatch('[a-f0-9]{24}', p.stem))
    require(bool(keys), 'Empty PixArt embedding cache at cohort registration')
    record(CACHE_LOCK, keys, immutable=True)
    return keys


def sample(meta, archive, excluded, cached_keys, per_class=40):
    ids = {r['id'] for r in excluded}
    prompts = {lexical(r['prompt']) for r in excluded}
    keys = set(cached_keys)
    cache_hits = [name for name,x in meta.items() if cache_key(x['prompt']) in keys]
    ids.update('mjhq:'+name for name in cache_hits)
    prompts.update(lexical(meta[name]['prompt']) for name in cache_hits)

    def fingerprint(name):
        item = archive.getinfo(meta[name]['category']+'/'+name+'.jpg')
        return item.CRC, item.file_size

    seen = {fingerprint(i[5:]) for i in ids if i.startswith('mjhq:')}
    excluded_counts = dict(ids=len(ids), normalized_texts=len(prompts), cached_mjhq_names=len(cache_hits),
                           archived_image_fingerprints=len(seen))
    by_class = defaultdict(list)
    for name in sorted(meta, key=lambda n: sha256((NAMESPACE+n).encode()).digest()):
        category, prompt = meta[name]['category'], meta[name]['prompt']
        norm, identity = lexical(prompt), 'mjhq:'+name
        if len(by_class[category]) >= per_class or not norm or identity in ids or norm in prompts:
            continue
        signature = fingerprint(name)
        if signature in seen:
            continue
        ids.add(identity)
        prompts.add(norm)
        seen.add(signature)
        by_class[category].append(dict(id=identity, filename=name, prompt=prompt, category=category, source='MJHQ-30K',
                                       seed=official_seed(name), split='time_contrast_fresh400',
                                       reference_image=str(DATA / 'mjhq_images' / category / (name+'.jpg'))))
    require(len(by_class)==10 and all(len(v)==per_class for v in by_class.values()), 'Insufficient fresh prompts by category')
    rows = [r for group in zip(*(by_class[c] for c in sorted(by_class)), strict=True) for r in group]
    return rows, excluded_counts


def reference_hashes(archive, rows, extract):
    hashes = []
    for r in rows:
        member = r['category']+'/'+r['filename']+'.jpg'
        path = Path(r['reference_image'])
        require(path == DATA/'mjhq_images'/member, 'Unexpected reference path')
        source = archive.read(member)
        if extract and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as f:
                f.write(source)
            Path(f.name).replace(path)
        signature = sha256(source).hexdigest()
        require(path.is_file() and digest(path)==signature, f'MJHQ JPEG bytes changed at {path}')
        hashes.append(signature)
    require(len(set(hashes)) == len(rows), 'Duplicate reference JPEG')
    return hashes


def register():
    require(digest(OUT/'design.json') == DESIGN, 'Time contrast design changed')
    if PROTOCOL.is_file():
        plan = read(PROTOCOL)
        require(plan['panel_source_sha256']==digest(Path(__file__)) and plan['design_sha256']==DESIGN
                and plan['manifest_sha256']==digest(MANIFEST) and plan['cache_filenames_sha256']==digest(CACHE_LOCK)
                and plan['scorer']==policy(), 'Changed panel registration')
        require(all(digest(ROOT/p)==v for p,v in plan['prior_manifests'].items()), 'Prior manifest changed')
        require(digest(METADATA)==plan['metadata_sha256'] and digest(ARCHIVE)==plan['archive_sha256'],
                'Changed MJHQ source')
        rows = read(MANIFEST)
        with ZipFile(ARCHIVE) as archive:
            require(reference_hashes(archive,rows,False)==plan['ordered_jpeg_sha256'], 'Changed real image bytes')
        return plan, rows
    require(not (OUT/'fit/selection.json').exists() and not (OUT/'fit').exists(), 'Fit already started before panel registration')
    cert, sources = prior_panels()
    require(digest(METADATA)==cert['metadata_sha256'] and digest(ARCHIVE)==cert['archive_sha256'], 'Changed pinned MJHQ source')
    excluded = [r for p in sources for r in read(ROOT/p)]
    with ZipFile(ARCHIVE) as archive:
        rows, counts = sample(read(METADATA),archive,excluded,freeze_cache())
        hashes = reference_hashes(archive,rows,True)
    record(MANIFEST,rows,immutable=True)
    plan = dict(manifest_sha256=digest(MANIFEST), design_sha256=DESIGN, namespace=NAMESPACE,
                prior_manifests=sources, excluded_counts=counts, cache_filenames_sha256=digest(CACHE_LOCK),
                archive_sha256=cert['archive_sha256'], metadata_sha256=cert['metadata_sha256'],
                ordered_jpeg_sha256=hashes, ordered_reference_sha256=objhash(hashes), category_counts=dict(Counter(r['category'] for r in rows)),
                panel_source_sha256=digest(Path(__file__)), scorer=policy(), n=400,
                metric='Matched clean Inception FID on 400 paired prompts, using frozen official seeds and all 20 native steps.',
                gate='Require strictly lower FID than static full_0 and original SVD32 and median s/img at most 1.05 times each.',
                uncertainty='Ten balanced paired delete groups, four prompts per class per group, paired t(9) intervals.',
                timing='Three warmups and ten timed shared rows per arm, interleaved synchronized 1024px batch-1 pipelines.')
    record(PROTOCOL,plan,immutable=True)
    return plan, rows


if __name__ == '__main__':
    result, rows = register()
    print(len(rows), result['manifest_sha256'], result['excluded_counts'])
