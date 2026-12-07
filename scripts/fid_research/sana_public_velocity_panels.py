"""Authenticate the ordinary SANA velocity FID cohorts, real JPEGs, and embedding caches."""
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from audit_next_round_data import lexical
from blackwell_quant.runtime import ROOT, encode_manifest, encoder_cache_key
from pixart_last_step_paired2000 import groups, objhash
from search_fid_features import digest


FID = ROOT / 'results/fid_protocol'
SANA = ROOT / 'results/sana'
DATA = ROOT / 'artifacts/data'
CACHE = ROOT / 'artifacts/embeddings/sana'
ARCHIVE = DATA / 'sources/mjhq/mjhq30k_imgs.zip'
FOLDERS = {
    'search': FID / 'search400.json',
    'confirm': SANA / 'depth_fid_v1/confirm400.json',
    'calibration': DATA / 'calibration.json',
    'final5000': FID / 'final5000.json',
    'original_test5000': DATA / 'test5000.json',
    'previous_public_confirm400': SANA / 'masked_kv_fid_transfer_v1/confirm400.json',
}
REGISTRY = {
    FID/'protocol.json': 'd6d19bf13fb82e2e94e6e2efbb141976a213ddb0aad7eecb41c1a7e8b6bb6d3f',
    SANA/'depth_fid_v1/design.json': '96acd8445b6495bafe82317d1a42d7833494c22590b74546918bd50d9a86d00e',
    SANA/'depth_fid_v1/confirmation_protocol.json': '910c01833663f946891793a7ed28df0d2cdad60d583130db8cda246fd0245220',
    SANA/'public_nvfp4_baseline_v1/protocol.json': '0a433c3438e12104a466a544d8e8f9a6f8e254cf1d5a9f80d58c84a29b4c82ce',
    SANA/'public_velocity_v1/design.json': 'a38eb5880caa263e490bca5bbf1e4a00f8f8bdc26845e254b3a4e26f5bd3d7d8',
    SANA/'masked_kv_fid_transfer_v1/probes128/execution.json': '05f5f74f4e8a5016e2c3f21b78b5e9057336e68b34a8639ea4e94257505616fe',
}
ENCODER = 'eafb73aca45f77fcbb9119aed262f4f378f60c0bff710fdcc330cd2c173980c4'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def jpeg_hashes(rows, archive, *, deployed):
    """Read the exact archived bytes, checking every available local copy and every deployment source."""
    hashes = []
    for row in rows:
        name, category = row['filename'], row['category']
        member = f'{category}/{name}.jpg'
        local = Path(row['reference_image'])
        require(row['id'] == 'mjhq:'+name and row['source'] == 'MJHQ-30K' and Path(name).name == name
                and Path(category).name == category and local == DATA/'mjhq_images'/member,
                'Mismatched MJHQ identity or JPEG path')
        archived = sha256(archive.read(member)).hexdigest()
        if deployed or local.exists():
            require(local.is_file() and digest(local) == archived, 'Local JPEG differs from source at '+str(local))
        hashes.append(archived)
    return hashes


def identities(rows, images):
    return dict(id={r['id'] for r in rows}, lexical={lexical(r['prompt']) for r in rows},
                filename={r['filename'] for r in rows}, prompt_seed={(lexical(r['prompt']),r['seed']) for r in rows},
                reference_jpeg_sha256=set(images))


def no_overlap(first, second, key):
    counts = {k:len(values & second[k]) for k,values in first.items()}
    require(not any(counts.values()), f'Panel overlap {key} {counts}')
    return counts


def group_receipt(rows):
    counts = Counter(r['category'] for r in rows)
    require(len(rows) == 400 and sorted(counts.values()) == [40]*10, 'Expected 40 rows in each of ten categories')
    labels = groups(rows)
    require(all(Counter(r['category'] for r,g in zip(rows,labels,strict=True) if g==i) == {c:4 for c in counts}
                for i in range(10)), 'Deletion folds need four examples per category')
    return dict(n=len(rows), categories=dict(sorted(counts.items())), groups_sha256=objhash(labels.tolist()),
                group_sizes=[int((labels==i).sum()) for i in range(10)])


def encoder(*, verify_files=False):
    path = CACHE/'provenance.json'
    info = read(path)
    inner = {k:v for k,v in info.items() if k!='sha256'}
    require(info['sha256'] == ENCODER == sha256(json.dumps(inner,sort_keys=True).encode()).hexdigest()
            and info['model']=='sana' and info['dtype']=='bfloat16'
            and all(info[p] == version(p) for p in ('transformers','diffusers')), 'SANA embedding provenance changed')
    if verify_files:
        for role,source in info['components'].items():
            root = ROOT/'artifacts/models/sana'/role
            require(Path(source['source'])==root, 'Different encoder model directory')
            for name,expected in source['files'].items():
                part = root/name
                require(part.stat().st_size==expected['bytes'] and digest(part)==expected['sha256'], 'Changed SANA encoder component '+name)
    return info


def embeddings(rows, *, encode=False):
    """Return the ordered SHA of complete per-row files. Only an explicit GPU stage may fill missing rows."""
    provenance = encoder()
    if encode:
        require(torch.cuda.is_available(), 'Missing CUDA GPU in live embedding stage')
        encode_manifest('sana',rows)
    hashes = []
    for row in rows:
        p = CACHE/(encoder_cache_key(row)+'.pt')
        if not p.is_file():
            raise FileNotFoundError(f'Missing SANA embedding for {row["id"]}: {p}')
        item = torch.load(p, map_location='cpu', weights_only=True, mmap=True)
        require(item['model']=='sana' and item['prompt']==row['prompt'] and
                item['encoder_provenance_sha256']==provenance['sha256'], 'Unmatched SANA embedding '+row['id'])
        vals = item['kwargs']
        required = {'prompt_embeds','negative_prompt_embeds','prompt_attention_mask','negative_prompt_attention_mask'}
        require(set(vals)==required and all(vals[k].shape==(1,300,2304) and vals[k].dtype==torch.bfloat16 and torch.isfinite(vals[k]).all()
                for k in ('prompt_embeds','negative_prompt_embeds')) and
                all(vals[k].shape==(1,300) and vals[k].dtype==torch.int64 and (vals[k].sum()>0)
                    and ((vals[k]==0)|(vals[k]==1)).all() for k in ('prompt_attention_mask','negative_prompt_attention_mask')),
                'Invalid cached SANA conditioning or mask '+row['id'])
        hashes.append(digest(p))
    return objhash(hashes)


def load_panels():
    """Read manifests and reference images only. The returned receipt is independent of new cache entries."""
    require(all(digest(path)==signature for path,signature in REGISTRY.items()), 'Source panel registration changed')
    registry = read(FID/'protocol.json')
    depth = read(SANA/'depth_fid_v1/design.json')
    confirm_spec = read(SANA/'depth_fid_v1/confirmation_protocol.json')
    public = read(SANA/'public_nvfp4_baseline_v1/protocol.json')
    velocity = read(SANA/'public_velocity_v1/design.json')
    reference_archive = digest(ARCHIVE)
    require(reference_archive==depth['reference_archive'] and depth['final_manifest']==registry['panels']['final5000']['sha256'],
            'MJHQ archive or locked final registry changed')
    signs = dict(search=registry['panels']['search400']['sha256'], confirm=depth['manifests'][-1],
                 calibration=registry['excluded_manifest_sha256']['calibration'], final5000=registry['panels']['final5000']['sha256'],
                 original_test5000=registry['excluded_manifest_sha256']['test5000'], previous_public_confirm400=public['manifest_sha256'])
    cohorts = {}
    keys, proofs = {}, {}
    with ZipFile(ARCHIVE) as archive:
        for k,path in FOLDERS.items():
            require(digest(path)==signs[k], 'Registered manifest changed for '+k)
            rows = read(path)
            cohorts[k]=rows
            if k=='calibration':
                require(len(rows)==128 and all(r['source']=='qdiff-coco' and 'reference_image' not in r for r in rows),
                        'Expected prompt-only calibration inputs')
                hashes=[]
            else:
                hashes=jpeg_hashes(rows,archive,deployed=k in ('search','confirm'))
            keys[k]=identities(rows,hashes)
            proofs[k]=dict(manifest=str(path.relative_to(ROOT)), manifest_sha256=signs[k], n=len(rows),
                           ordered_rows_sha256=objhash(rows), references_sha256=objhash(hashes), reference_jpeg_count=len(hashes))
            if k in ('search','confirm'):
                require(all(len(v)==400 for v in keys[k].values()), 'Duplicate prompt, ID or reference image within '+k)
                proofs[k].update(group_receipt(rows))
    search,confirm=cohorts['search'],cohorts['confirm']
    labeled = {r['id']:r for r in cohorts['calibration']}
    captured = [labeled[q] for q in velocity['fit']+velocity['heldout']]
    require(len(set(r['id'] for r in captured))==len(captured)==16 and objhash(captured)==velocity['rows_sha256'],
            'Different velocity development captures')
    bounds = [(a,b) for a in ('search','confirm') for b in FOLDERS if b not in ('search','confirm')]
    bounds.append(('search','confirm'))
    overlap = {a+'/'+b:no_overlap(keys[a],keys[b],a+'/'+b) for a,b in bounds}
    previous = read(SANA/'masked_kv_fid_transfer_v1/probes128/execution.json')
    require(embeddings(search[:128])==previous['embeddings_sha256'] and objhash(search[:128])==previous['ordered_rows_sha256'],
            'Different original 128 cached search conditioning files')
    require(proofs['previous_public_confirm400']['references_sha256']==public['references_sha256'] and
            proofs['confirm']['references_sha256']==confirm_spec['references_sha256']==depth['reference_hashes'][-1] and
            all(proofs['confirm'][k]==confirm_spec[k] for k in ('manifest_sha256','ordered_rows_sha256','groups_sha256')),
            'Reference bytes, labels or row order differ from the earlier panel protocols')
    receipt=dict(panels=proofs, comparisons=overlap, reference_archive_sha256=reference_archive,
                 source_sha256={str(p.relative_to(ROOT)):v for p,v in REGISTRY.items()},
                 velocity_development_rows_sha256=objhash(captured), velocity_calibration_rows=len(captured),
                 encoder_sha256=encoder(verify_files=True)['sha256'],
                 original_search128_embeddings_sha256=previous['embeddings_sha256'],
                 embedding_policy='The original 128 SANA search embeddings are authenticated. Bind complete ordered stage hashes after encoding any missing rows; both independent search sessions must have identical conditioning.',
                 previous_use='Search reuses the registered development prompts. Confirmation shares the prior depth_fid_v1 registered prompt set and is disjoint from the earlier public-wheel FID400. QDiff calibration provides prompts and no real reference JPEGs.')
    return search,confirm,receipt
