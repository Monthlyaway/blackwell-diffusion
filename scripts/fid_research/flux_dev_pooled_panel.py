"""Freeze the extra generated prompts for the second FLUX.1-dev direct-FID update."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
from pathlib import Path
from zipfile import ZipFile

from audit_next_round_data import lexical
from flux_direction_stability import ROOT, read
from search_fid_features import digest
from search_flux_gains import save

OUT = ROOT/'results/flux_dev/pooled_fid_v1'
SOURCE = OUT.parent/'direct_fid_gains_v1'
PANELS = ROOT/'results/fid_protocol'
SALT = 'flux-dev-pooled-fid-v1/extra128/'
BASE = (1., 1.)


def stable_key(row):
    return hashlib.sha256((SALT+row['id']).encode()).digest()


def extra_rows(pool, excluded, image_digest):
    ids={r['id'] for r in excluded}
    words={lexical(r['prompt']) for r in excluded}
    refs={image_digest(r) for r in excluded}
    classes=sorted({r['category'] for r in pool})
    if len(classes)!=10:
        raise ValueError('Expected all ten MJHQ categories')
    chosen=[]
    for i,category in enumerate(classes):
        target=13 if i<8 else 12
        count=0
        for r in sorted((r for r in pool if r['category']==category),key=stable_key):
            text=lexical(r['prompt'])
            sha=image_digest(r)
            if r['id'] in ids or text in words or sha in refs:
                continue
            chosen.append(r)
            ids.add(r['id'])
            words.add(text)
            refs.add(sha)
            count+=1
            if count==target:
                break
        if count!=target:
            raise ValueError(f'Too few disjoint prompts in {category}')
    return sorted(chosen,key=stable_key)


def register():
    initial=ROOT/'artifacts/data/search.json'
    confirm=ROOT/'artifacts/data/search_confirm256.json'
    pool=PANELS/'search400.json'
    final=PANELS/'final5000.json'
    real=PANELS/'real_fit2500/manifest.json'
    names=(initial,confirm,pool,final,real)
    plan=OUT/'protocol.json'
    source=read(SOURCE/'design.json')
    source_files={str(p.relative_to(ROOT)):digest(p) for p in names}
    manifest=OUT/'new_fit128.json'
    if plan.exists():
        saved=read(plan)
        if (saved['sources']!=source_files or saved['new_manifest']!=digest(manifest)
                or saved['search_design']!=digest(SOURCE/'design.json') or saved['intent']!=digest(OUT/'design_intent.json')):
            raise ValueError('Frozen inputs or plan changed')
        return saved
    if (SOURCE/'confirmation.json').exists() or (OUT/'challenger.json').exists():
        raise ValueError('New protocol must precede confirmation outcomes and the challenger')
    prior=read(initial)
    if len(prior)!=128 or source['search']['sha256']!=digest(initial) or source['confirm']['sha256']!=digest(confirm):
        raise ValueError('Unexpected original train or development rows')
    archive=read(ROOT/'artifacts/data/image_assets.json')['files'][0]
    if digest(Path(archive['path']))!=archive['sha256']:
        raise ValueError('MJHQ reference archive differs from its registered source')
    with ZipFile(archive['path']) as images:
        def image_digest(r):
            payload=images.read(f"{r['category']}/{r['filename']}.jpg")
            return hashlib.sha256(payload).hexdigest()
        chosen=extra_rows(read(pool),prior+read(confirm)+read(final)+read(real),image_digest)
    save(manifest,chosen,immutable=True)
    sig={p.parent.name:read(p)['fid'] for p in sorted((SOURCE/'official/search').glob('*/fid.json'))}
    data=dict(registered_utc=datetime.now(timezone.utc).isoformat(),intent=digest(OUT/'design_intent.json'),
              search_design=digest(SOURCE/'design.json'),sources=source_files,new_manifest=digest(manifest),
              real_features=digest(ROOT/read(PANELS/'real_fit2500/real_fit2500.json')['cache']),
              category_counts=dict(Counter(r['category'] for r in chosen)),available_scores_at_registration=sig,
              screen='Rescore each completed original search arm on 128 real native outputs against the same 2500 independent MJHQ references. Freeze the best non-unit adjustment; order ties by first original query.',
              fit='Compare official unit and frozen challenger. Each gets 128 new ordinary native images on the same prompts. Select challenger iff actual empirical FID on the 256 generated rows (128 original plus 128 new) versus 2500 references is strictly smaller. No backprop or added inference operations.',
              confirm='Compare selected weights, previously matched-FID winner and official unit on the same separate 256 prompts and seeds. Reuse identical complete physical banks; otherwise measure only missing candidate. Report paired differences, new image counts and native 3-warmup/10-call latencies.',
              extra_manifest='SHA256(salt + MJHQ id), sorted inside each category. First eight alphabetical classes contribute 13 rows each, remaining two contribute 12. Exclude id, canonical text and reference JPEG matches with original training, confirmation, independent real2500 and final5000.',
              salt=SALT,modification='304 existing native BF16 rank32 up factors of the released Nunchaku NVFP4 checkpoint. Same scheduler and 50 denoising steps.')
    save(plan,data,immutable=True)
    return data


if __name__=='__main__':
    print(register()['new_manifest'])
