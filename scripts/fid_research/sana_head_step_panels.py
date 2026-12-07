"""Reserve independent calibration and confirmation rows for physical SANA weight step sizes."""
from collections import Counter
import fcntl
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import sana_paired_physical_panel as paired

ROOT, DATA = paired.ROOT, paired.history.DATA
OUT = paired.SANA / 'physical_head_step_fid_v1'
h = paired.history


def register():
    cert, pinned, _ = paired.training_sources()
    for name in ('paired_physical_head400_v1/confirm400.json', 'mjhq_channel_gradient_v1/train120.json',
                 'public_cfg_image_fid_v1/confirm400.json'):
        p = paired.SANA/name
        pinned[p] = h.digest(p)
    meta_path, archive = DATA/'meta_data.json', DATA/'mjhq30k_imgs.zip'
    h.check(h.digest(meta_path) == cert['metadata_sha256'] and h.digest(archive) == cert['archive_sha256'], 'Different source archive')
    meta = h.read(meta_path)
    item = OUT/'inventory.json'
    old = h.read(item) if item.exists() else None
    excluded, seen, manifests = h.inventory(ROOT, OUT, meta, pinned, old['manifests'] if old else None)
    names = sorted(meta)
    if old:
        bits = np.unpackbits(np.frombuffer(bytes.fromhex(old['extra_bitmap']), dtype=np.uint8))
        h.check(len(bits) == (len(names)+7)//8*8 and not bits[len(names):].any() and bits.sum() == old['count'],
                'Changed prior filename inventory')
        all_files = {n for n, bit in zip(names,bits[:len(names)],strict=True) if bit}
    else:
        all_files = paired.existing_names(ROOT,OUT,meta)
    record = dict(manifests=manifests, extra_bitmap=np.packbits([n in all_files for n in names]).tobytes().hex(), count=len(all_files))
    h.install(item, h.json_bytes(record))
    with ZipFile(archive) as z:
        rows,novelty = paired.reserve(meta,z,excluded,seen|all_files,60,OUT)
        photos = []
        for i,r in enumerate(rows):
            r['split'] = 'sana_head_step_fit200' if i<200 else 'sana_head_step_confirm400'
            raw = z.read(r['category']+'/'+r['filename']+'.jpg')
            photos.append(sha256(raw).hexdigest())
            h.install(Path(r['reference_image']),raw)
    h.check(len(set(photos))==600 and len({r['seed'] for r in rows})==600,'Duplicate new JPEG or seed')
    inputs = {}
    for name, partition in [('fit200',rows[:200]),('confirm400',rows[200:])]:
        h.check(sorted(Counter(r['category'] for r in partition).values())==[len(partition)//10]*10,'Unbalanced classes')
        output=OUT/(name+'.json')
        h.install(output,h.json_bytes(partition))
        inputs[name]=h.digest(output)
    sources=[OUT/'design.md',item,Path(__file__),Path(paired.__file__),Path(h.__file__),
             paired.SANA/'head_activation_transfer_v1/fresh.json',paired.MATCHED/'candidate_head.safetensors',
             paired.SANA/'public_velocity_v1/stock_head.safetensors',ROOT/'results/fid_protocol/final5000.json']
    plan=dict(manifests=inputs, novelty=novelty, reference_sha256=dict(fit200=photos[:200],confirm400=photos[200:]),
              archive=cert['archive_sha256'], sources={str(p.resolve().relative_to(ROOT)):h.digest(p) for p in sources},
              settings=dict(steps=20,guidance=4.5,resolution=1024,batch_size=1))
    h.install(OUT/'protocol.json',h.json_bytes(plan))
    return plan


if __name__=='__main__':
    with (OUT/'.panel.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        register()
