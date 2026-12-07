"""Reserve a new balanced SANA CFG confirmation panel from previously unused MJHQ JPEGs."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np

from audit_next_round_data import lexical
from pixart_kv_fid_panel import DATA, training_sources
from prepare_data import official_seed
import sana_public_velocity_fid as donor

ROOT, read, digest, freeze, require = donor.ROOT, donor.read, donor.digest, donor.freeze, donor.require
OUT=donor.OUT.parent/'public_cfg_image_fid_v1'
SANA=OUT.parent
EXTRA=('masked_kv_fid_transfer_v1/calibration.json','masked_kv_fid_transfer_v1/calibration_diagnostic.json',
       'masked_kv_fid_transfer_v1/search128.json','masked_kv_fid_transfer_v1/confirm400.json',
       'depth_fid_v1/fit100.json','depth_fid_v1/line160.json','depth_fid_v1/confirm400.json',
       'public_bias_fid_v1/search80.json','deterministic_down_pilot16/manifest.json',
       'capture_activations_1024/manifest.json','capture_heldout_activations_1024/manifest.json')


def reserve(meta,archive,excluded,materialized,limit):
    deny={r['id'] for r in excluded}
    texts={lexical(r['prompt']) for r in excluded}
    used={r['filename'] for r in excluded if r['id'].startswith('mjhq:')} | set(materialized)
    texts.update(lexical(meta[k]['prompt']) for k in materialized)
    def fingerprint(name):
        entry=archive.getinfo(f"{meta[name]['category']}/{name}.jpg")
        return entry.file_size,entry.CRC
    pixels={fingerprint(name) for name in used}
    rows=defaultdict(list)
    for name in sorted(meta,key=lambda n:sha256(('sana-static-vs-step-cfg-did-v1/'+n).encode()).digest()):
        item=meta[name]
        cat=item['category']
        prompt=lexical(item['prompt'])
        ident='mjhq:'+name
        if len(rows[cat])>=limit or name in used or ident in deny or not prompt or prompt in texts:
            continue
        signature=fingerprint(name)
        if signature in pixels:
            continue
        pixels.add(signature)
        texts.add(prompt)
        path=OUT/'references'/cat/(name+'.jpg')
        rows[cat].append(dict(id=ident,filename=name,prompt=item['prompt'],source='MJHQ-30K',category=cat,
                              seed=official_seed(name),split='public_cfg_image_confirm400',reference_image=str(path)))
    require(len(rows)==10 and all(len(v)==limit for v in rows.values()),'Insufficient unseen category panel')
    return [r for batch in zip(*(rows[k] for k in sorted(rows)),strict=True) for r in batch]


def prepare():
    certificate,sources,excluded=training_sources()
    for name in EXTRA:
        p=SANA/name
        sources[p]=digest(p)
        excluded.extend(read(p))
    meta_path=DATA/'sources/mjhq/meta_data.json'
    archive_path=DATA/'sources/mjhq/mjhq30k_imgs.zip'
    require(digest(meta_path)==certificate['metadata_sha256'] and digest(archive_path)==certificate['archive_sha256'],
            'Different source archive or MJHQ text')
    meta=read(meta_path)
    names=sorted(meta)
    cache=OUT/'prior_reference_inventory.json'
    if not cache.exists():
        require(not (OUT/'protocol.json').exists(),'Missing frozen pre-registration JPEG inventory')
        prior={p.stem for p in (DATA/'mjhq_images').glob('*/*.jpg')}
        require(prior<=set(names),'Unidentified historical reference image')
        bits=np.packbits([n in prior for n in names]).tobytes().hex()
        freeze(cache,dict(metadata_sha256=certificate['metadata_sha256'],count=len(prior),sorted_metadata_names_bitmap=bits))
    prior=read(cache)
    bitmap=np.unpackbits(np.frombuffer(bytes.fromhex(prior['sorted_metadata_names_bitmap']),dtype=np.uint8))
    require(prior['metadata_sha256']==certificate['metadata_sha256'] and len(bitmap)==8*((len(names)+7)//8)
            and not bitmap[len(names):].any() and bitmap.sum()==prior['count'],'Changed pre-registration reference inventory')
    used=[k for k,flag in zip(names,bitmap[:len(names)],strict=True) if flag]
    with ZipFile(archive_path) as archive:
        rows=reserve(meta,archive,excluded,used,40)
        hashes=[]
        for r in rows:
            path=Path(r['reference_image'])
            raw=archive.read(r['category']+'/'+r['filename']+'.jpg')
            if path.is_file():
                require(path.read_bytes()==raw,'Changed frozen CFG reference JPEG')
            else:
                path.parent.mkdir(parents=True,exist_ok=True)
                with NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
                    tmp.write(raw)
                Path(tmp.name).replace(path)
            hashes.append(sha256(raw).hexdigest())
    search=read(ROOT/'results/fid_protocol/search400.json')
    require(len(set(hashes))==400 and len({r['id'] for r in rows})==len({lexical(r['prompt']) for r in rows})==400,
            'Repeated confirmation prompt or image')
    freeze(OUT/'confirm400.json',rows)
    exclusions={str(p.relative_to(ROOT)):h for p,h in sources.items()}
    proof=dict(exclusions=exclusions,prior_inventory_sha256=digest(cache),prior_materialized=prior['count'],
               excluded_manifest_ids=len({r['id'] for r in excluded}),union_lexical_prompts=len(
                   {lexical(r['prompt']) for r in excluded}|{lexical(meta[k]['prompt']) for k in used}),
               references_sha256=donor.objhash(hashes),metadata_sha256=certificate['metadata_sha256'],
               archive_sha256=certificate['archive_sha256'],manifest_sha256=digest(OUT/'confirm400.json'),
               ordered_rows_sha256=donor.objhash(rows),categories=dict(Counter(r['category'] for r in rows)),
               groups_sha256=donor.objhash(donor.study.groups(rows).tolist()),
               novelty='Exclude prior materialized MJHQ filenames with all their normalized prompts, archive CRC+size, and every listed calibration, search, validation, prior confirmation, training-reference and final manifest. Search reuses donor search400; no final scores or generated images accessed.')
    freeze(OUT/'panel_audit.json',proof)
    return search,rows,proof
