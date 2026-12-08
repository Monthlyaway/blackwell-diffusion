"""Reserve unseen MJHQ rows for a common-prefix comparison of two already fitted native SANA terminal heads."""
from collections import Counter,defaultdict
import fcntl
from hashlib import sha256
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import pixart_lattice_fid_panels as history
from pixart_kv_fid_panel import training_sources
from sana_cfg_image_panels import lexical, official_seed
from search_fid_features import ROOT,digest

SANA = ROOT/'results/sana'
OUT = SANA/'paired_physical_head400_v1'
MATCHED, ANCHORED = SANA/'physical_head_fid_v1',SANA/'anchored_physical_head_v1'
SALT = 'sana-frozen-paired-physical-head-fid400-v1/'
read, check, install, encode = history.read, history.check, history.install, history.json_bytes


def existing_names(root,out,meta):
    """Also exclude individually materialized calibration states, row receipts and generated images."""
    names = set()
    for base in (root/'artifacts',root/'results'):
        for path,dirs,files in os.walk(base):
            parent = Path(path)
            dirs[:] = [d for d in dirs if parent/d != out and d not in ('.git','__pycache__','site-packages','software','models')]
            names.update(stem for file in files if (stem:=file.split('.',1)[0]) in meta)
    return names


def snapshot(meta, paths, frozen):
    names = sorted(meta)
    exclusions, used, tracked = history.inventory(ROOT,OUT,meta,paths,None if frozen is None else frozen['manifests'])
    if frozen is None:
        all_files = existing_names(ROOT,OUT,meta)
        bits = np.packbits([n in all_files for n in names]).tobytes().hex()
        saved = dict(manifests=tracked,extra_or_materialized_names=bits,n=len(all_files))
    else:
        flags = np.unpackbits(np.frombuffer(bytes.fromhex(frozen['extra_or_materialized_names']),dtype=np.uint8))
        check(len(flags)==((len(names)+7)//8)*8 and not flags[len(names):].any() and flags.sum()==frozen['n'],'Invalid inventory')
        all_files = {n for n,f in zip(names,flags[:len(names)],strict=True) if f}
        saved = frozen
    return exclusions,used|all_files,saved


def reserve(meta,z,excluded,seen,per_cat,out,categories=10):
    def signature(n):
        entry = z.getinfo(f"{meta[n]['category']}/{n}.jpg")
        return entry.file_size,entry.CRC
    deny = set(excluded.filenames) | set(seen)
    known = deny.intersection(meta)
    texts = excluded.prompts | {lexical(meta[n]['prompt']) for n in known}
    ids = set(excluded.ids)
    seeds = excluded.seeds | {official_seed(n) for n in known}
    contents = {signature(n) for n in known}
    audit = dict(prior_known_names=len(known),prior_prompts=len(texts),prior_content_signatures=len(contents))
    by_cat = defaultdict(list)
    for n in sorted(meta,key=lambda name:sha256((SALT+name).encode()).digest()):
        val = meta[n]
        cat,text,seed = val['category'],lexical(val['prompt']),official_seed(n)
        if len(by_cat[cat])==per_cat or n in deny or 'mjhq:'+n in ids or not text or text in texts or seed in seeds:
            continue
        sig = signature(n)
        if sig in contents:
            continue
        texts.add(text)
        seeds.add(seed)
        contents.add(sig)
        by_cat[cat].append(dict(id='mjhq:'+n,filename=n,prompt=val['prompt'],source='MJHQ-30K',category=cat,seed=seed,
                          split='sana_paired_physical_head400',reference_image=str(out/'references'/cat/(n+'.jpg'))))
    check(len(by_cat)==categories and all(len(v)==per_cat for v in by_cat.values()),'Insufficient novel category rows')
    rows = [r for batch in zip(*(by_cat[k] for k in sorted(by_cat)),strict=True) for r in batch]
    return rows,audit


def register():
    cert,paths,_ = training_sources()
    old = read(SANA/'physical_head_distribution_v1/result.json')['source_sha256']
    for p in ('results/sana/mjhq_channel_gradient_v1/train120.json','results/sana/public_cfg_image_fid_v1/confirm400.json',
              'results/sana/masked_kv_fid_transfer_v1/confirm400.json','results/fid_protocol/real_fit2500/manifest.json',
              'results/fid_protocol/final5000.json'):
        paths[ROOT/p] = old[p]
    data = ROOT/'artifacts/data/sources/mjhq'
    meta_path, archive = data/'meta_data.json',data/'mjhq30k_imgs.zip'
    check(digest(meta_path)==cert['metadata_sha256'] and digest(archive)==cert['archive_sha256'], 'Changed MJHQ archive')
    meta = read(meta_path)
    snapfile = OUT/'prior_inventory.json'
    pending = not (OUT/'protocol.json').is_file()
    if not snapfile.exists():
        check(pending and not (MATCHED/'confirmation.json').exists() and not (OUT/'ordinary').exists(),
              'Inventory must be frozen before parent ordinary results or study output')
    excluded,materialized,snap = snapshot(meta,paths,read(snapfile) if snapfile.exists() else None)
    install(snapfile,encode(snap))
    with ZipFile(archive) as z:
        rows,novelty = reserve(meta,z,excluded,materialized,40,OUT)
        hashes = []
        for r in rows:
            raw = z.read(r['category']+'/'+r['filename']+'.jpg')
            hashes.append(sha256(raw).hexdigest())
            install(Path(r['reference_image']),raw)
    labels = history.groups(rows)
    check(len(set(hashes))==400 and all(sorted(Counter(r['category'] for r,g in zip(rows,labels,strict=True) if g==k).values())==[4]*10
                                      for k in range(10)),'Invalid source or balanced deletion groups')
    install(OUT/'confirm400.json',encode(rows))
    sources = [MATCHED/'selection.json',MATCHED/'candidate_head.safetensors',ANCHORED/'selection.json',ANCHORED/'selection.verified.sha256',
               ANCHORED/'candidate_head.safetensors',SANA/'public_velocity_v1/stock_head.safetensors',Path(__file__),Path(history.__file__),
               SANA/'physical_head_distribution_v1/result.json',SANA/'mjhq_channel_gradient_v1/capture_protocol.json']
    if pending:
        check(not (MATCHED/'confirmation.json').exists() and not (OUT/'capture.json').exists(),
              'Freeze primary and two physical endpoints before previous holdout results')
    plan=dict(sources={str(p.resolve().relative_to(ROOT)):digest(p) for p in sources},archive=cert['archive_sha256'],metadata=cert['metadata_sha256'],
              inventory=digest(snapfile),manifest=digest(OUT/'confirm400.json'),references=history.objhash(hashes),
              groups=history.objhash(labels.tolist()),novelty=novelty,selection_salt=SALT,n=400,
              settings=dict(steps=20,resolution=1024,guidance=4.5,batch_size=1,backend='public SANA-1.6B native NVFP4',generation_tf32_matmul=False),
              experiment='Each prompt receives one fresh released-stock native 20-step trajectory. Recover both branch inputs to the last BF16 proj_out, live velocity, solver history and latent. Demand identical physical stock head output, stock latent and decoded source RGB before accepting the row. Recompute the two frozen alternate BF16 heads on this exact prefix, then the same solver and DC-AE decode to distinct PNGs. Common-prefix quality is explicitly separate from independent ordinary deployments.',
              primary='Anchored-trained 520-vs-2500 head minus matched-FID120 head, using full 2048-dimensional generated vs matched real FID400 on the new panel.',
              secondary='Report all three FID400 scores and all pairwise differences, also relative to stock. Ten category-balanced deletions remove 4 prompts per category from all 3 arms and reference simultaneously. Paired t(9) interval, without multiple-testing adjustment. No weight refitting, winner selection, conditional stopping or inferential gate. No clock measured for the common-prefix replay.')
    install(OUT/'protocol.json',encode(plan))
    return rows,plan


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.panel.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        register()
