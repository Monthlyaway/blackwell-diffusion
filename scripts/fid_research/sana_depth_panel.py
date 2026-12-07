"""Register a four-coordinate SANA update driven by native terminal-image FID finite differences."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import sana_masked_kv_panel as panels
from audit_next_round_data import lexical
from pixart_kv_fid_panel import training_sources
from pixart_last_step_paired2000 import objhash
from promote_pixart import complete_references
from real_fit_reference import DATA, PANELS, read
from search_fid_features import digest
from search_gains import record

OUT=panels.OUT.parent/'depth_fid_v1'
FILES=('fit100.json','line160.json','confirm400.json')
N=(100,160,400)


def validate(sets, excluded):
    all_rows=sum(sets,[])
    if tuple(map(len,sets))!=N:
        raise ValueError('Wrong depth FID panel sizes')
    for field, transform in [('id',str),('prompt',lexical)]:
        keys={transform(r[field]) for r in all_rows}
        if len(keys)!=len(all_rows) or keys & {transform(r[field]) for r in excluded}:
            raise ValueError('Depth panels overlap calibration, prior K/V data, final data, or each other')
    for rows,n in zip(sets,N,strict=True):
        if sorted(Counter(r['category'] for r in rows).values())!=[n//10]*10:
            raise ValueError('Each stage needs equal MJHQ category counts')


def load_panels():
    design=read(OUT/'design.json')
    if design['script']!=digest(Path(__file__)) or design['manifests']!=[digest(OUT/f) for f in FILES]:
        raise ValueError('Frozen depth FID panel changed')
    return *(read(OUT/f) for f in FILES),design


def prepare():
    OLD=panels.OUT
    if (OUT/'design.json').exists():
        return load_panels()
    if (OLD/'confirmation.json').exists():
        raise ValueError('Register the initialization rule before viewing parent FID400')
    cert,sources,previous=training_sources()
    old_search,old_confirm,parent=panels.load_panels()
    cross=OLD.parents[1]/'pixart/masked_kv_fid_v1/confirm800.json'
    extra=old_confirm+read(cross)
    oldfit=read(OLD/panels.FILES['fit'])+read(OLD/panels.FILES['diagnostic'])
    registered=read(PANELS/'search400.json')
    with ZipFile(DATA/'sources/mjhq/mjhq30k_imgs.zip') as archive:
        virgin=panels.unseen_confirm(read(DATA/'sources/mjhq/meta_data.json'),previous+extra,archive)
    sets=[registered[140:240],registered[240:400],virgin]
    validate(sets,oldfit+old_search+old_confirm+read(PANELS/'final5000.json')+read(DATA/'test5000.json'))
    archive_hash=complete_references(sum(sets,[]))
    if archive_hash!=cert['archive_sha256']:
        raise ValueError('Registered reference archive changed')
    for f,rows in zip(FILES,sets,strict=True):
        record(OUT/f,rows,immutable=True)
    plan=dict(model='SANA-1.6B',counts=list(N),script=digest(Path(__file__)),
              previous=dict(design=digest(OLD/'design.json'),search=digest(OLD/'selection.json'),
                            centered_search=digest(OLD.parent/'centered_key_fid_v1/selection.json'),
                            replay=digest(OLD.parent/'masked_attention_replay_v1/centered.json')),
              manifests=[digest(OUT/f) for f in FILES],reference_hashes=[objhash([digest(Path(r['reference_image'])) for r in rows]) for rows in sets],
              reference_archive=archive_hash, final_manifest=digest(PANELS/'final5000.json'),
              excluded={str(p.relative_to(panels.ROOT)):v for p,v in sources.items()},
              initialization='Use parent image-FID128 selected gains only if its earlier ordinary FID400 was lower than SVD32 '
              'and its median seconds were <=1.05 times SVD32. Otherwise start at SVD32, with K and V direction amplitudes both zero. '
              'That earlier FID400 is development data for this experiment. Keep the chosen scalar V fixed during optimization.',
              parameterization='Four K gains for contiguous blocks 0-4,5-9,10-14,15-19, each interpolating/extrapolating the same '
              'logical masked uncentered up direction as the parent. Fixed V. Round to physical BF16 Nunchaku up factors, native FP4 residual and rank32.',
              fit='Eight symmetric physical directions plus anchor. Hadamard rows ++++, +-+-, ++--, +--+ with radius h=.25. '
              'Estimate the gradient of measured matched FID100 as H.T @ (FID_plus-FID_minus)/(8*h). '
              'All fit and line measurements use the established deterministic low-rank down reduction with an identical anchor image repeat. '
              'All final timing and confirmation calls use ordinary original kernel reduction. Same 1024 px batch one, 20 steps, CFG4.5.',
              line='Normalize the negative four-coordinate gradient by largest absolute component. Uniform-only descent uses '
              'the negative sign of its mean over coordinates. Use zero if magnitude <=1e-12. Measure FID160 at anchor, '
              'uniform steps .125 and .25, grouped steps .125 and .25. Select actual minima in that tie order separately '
              'for each optimizer and globally. Physically identical weights share images.',
              confirm='On 400 fresh paired ordinary trajectories measure SVD32, initialization, uniform winner and grouped winner. '
              'Report paired t(9) intervals across ten category-balanced deleted groups and same-session 3+10 paired timing. '
              'Advance the globally FID160-selected point only if novel versus anchor and SVD32, and its FID400 is below both '
              'with median latency <=1.05x SVD32. No selection on common FID5000.',
              registration_status=dict(parent_FID128_available=True,parent_FID400_available=False,
              earlier_centered_FID128_available=True,depth_generation_started=False),
              source_selection=parent['source_config_sha256'])
    record(OUT/'design.json',plan,immutable=True)
    return load_panels()


if __name__=='__main__':
    prepare()
