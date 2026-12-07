"""Measure actual same-seed native repeats against the gain change on a fixed CPU-clean FID anchor."""
import json
from pathlib import Path

import numpy as np
import torch

from blackwell_quant.evaluation import ImageEvaluator
import flux_schnell_context_native as native
import flux_repeat_scale as history
from pixart_poll_winner import store_result
from sana_budget_fid_math import FixedReference
from sana_mjhq_channel_optimizer import save_bank
from verify_flux_prompt_gain import digest, read, require

ROOT, OUT = native.ROOT,native.ROOT/'results/flux/repeated_prompt_gain_fid_v1'
FIT = native.fit
KINDS = ('adaptive','forced','forced_repeat','archived_match','archived_opposite')


def location(path):
    return str(path.resolve().relative_to(ROOT))


def survey(rows):
    """Inventory every FLUX result directory that contains PNGs for this entire search panel."""
    src = read(FIT.DONOR['schnell']/'train_sources.json')
    expected = {a:[r['images'][a]['image_sha256'] for r in src['rows']] for a in ('unit','challenger')}
    result = []
    for path in sorted((ROOT/'results/flux').rglob(rows[0]['filename']+'.png')):
        folder = path.parent
        paths = [folder/(r['filename']+'.png') for r in rows]
        if not all(p.is_file() for p in paths):
            continue
        parent = folder.parent
        cfg, manifest, samples = (parent/name for name in ('config.json','manifest.json','samples.jsonl'))
        entry = dict(folder=location(folder),count=len(paths))
        if not all(p.exists() for p in (cfg,manifest,samples)):
            entry.update(eligible=False,reason='Missing independent ordinary run manifest, config or timing receipts')
        else:
            config = read(cfg)
            gains = config.get('gains')
            custom = read(native.DESIGN)['source']['custom']
            if cfg.resolve() == Path(custom['source_config']).resolve() and digest(cfg) == custom['source_sha256']:
                endpoint = 'unit'
            elif (config.get('design_sha256') == digest(native.DESIGN) and config.get('control') == 'custom'
                  and gains in ([1.,1.],[1.,1.0625])):
                endpoint = 'unit' if gains == [1.,1.] else 'challenger'
            else:
                endpoint = None
            entry.update(eligible=bool(endpoint),endpoint=endpoint,manifest_matches=read(manifest)==rows,
                         config=digest(cfg),sample_log=digest(samples))
            if endpoint:
                logs = [json.loads(s) for s in samples.read_text().splitlines()]
                require(entry['manifest_matches'] and [(r['filename'],r['seed']) for r in logs] ==
                        [(r['filename'],r['seed']) for r in rows] and all(r['seconds']>0 for r in logs),
                        'Different candidate native manifest or generation timing')
                orig = [ROOT/r['images'][endpoint]['image'] for r in src['rows']]
                hashes = [digest(p) for p in paths]
                same = [p.samefile(q) for p,q in zip(paths,orig,strict=True)]
                entry.update(same_files=sum(same),same_pngs=sum(a==b for a,b in zip(hashes,expected[endpoint],strict=True)),
                             distinct_render=not any(same) and not any(a==b for a,b in zip(hashes,expected[endpoint],strict=True)))
        result.append(entry)
    return result


def run():
    torch.set_num_threads(4)
    smoke = read(native.OUT/'native_smoke.json')
    panel = read(native.EXPLORE)
    native.check_clock(panel)
    design = read(native.DESIGN)
    rows = read(FIT.TRAIN)
    book = read(FIT.DONOR['schnell']/'holdout_sources.json')
    source = read(FIT.DONOR['schnell']/'train_sources.json')
    cpu = read(history.OUT/'repeat128.json')
    require(all(digest(ROOT/p) == sha for p,sha in cpu['source_sha256'].items()),'Changed prior repeat study')
    base_path = history.SEARCH/'custom/search'/history.label((1.,1.))
    paths = [ROOT/r['images']['unit']['image'] for r in source['rows']]
    anchor = ROOT/'artifacts/fid_features/flux_repeat_scale'/(history.label((1.,1.))+'.npz')
    require(digest(anchor) == cpu['measurements'][history.label((1.,1.))]['cache_sha256']
            and len(rows)==128 and [r['id'] for r in source['rows']]==[r['id'] for r in rows], 'Wrong fixed anchor')
    base,_ = history.archive(anchor,rows,paths,digest(base_path/'config.json'))
    real,_ = history.archive(history.CACHE/'real.npz',rows,[Path(r['reference_image']) for r in rows])
    extra, references, inputs = [],[],[]
    evaluator = ImageEvaluator(device='cpu',batch_size=8)
    require(digest(evaluator.assets/'inception-2015-12-05.pt') == design['feature_policy']['extractor_sha256'],
            'Wrong clean Inception weights')
    ids = [r['id'] for r in panel]
    for item in smoke['rows']:
        i = ids.index(item['id'])
        row,src = panel[i],book['rows'][i]
        require(row['id']==src['id'] and row['seed']==src['seed']==item['seed']
                and row['id'] not in {r['id'] for r in rows}, 'Unmatched smoke panel')
        match = item['forced_arm']
        opposite = 'challenger' if match=='unit' else 'unit'
        images = {k:dict(path=v['path'],sha256=v['sha256']) for k,v in item['images'].items()}
        for k,a in [('archived_match',match),('archived_opposite',opposite)]:
            images[k] = dict(path=src['images'][a]['image'],sha256=src['images'][a]['image_sha256'])
        reference = Path(row['reference_image'])
        require(digest(reference)==src['images']['reference']['image_sha256'] and item['readback_exact']
                and images['archived_match']['sha256']==item['archived'],'Wrong endpoint source')
        require(len({(ROOT/it['path']).resolve() for it in images.values()})==len(KINDS)
                and all(digest(ROOT/v['path'])==v['sha256'] for v in images.values()),'Overlapping paths or changed PNG')
        extra.extend(ROOT/images[k]['path'] for k in KINDS)
        references.append(reference)
        inputs.append(dict(id=row['id'],seed=row['seed'],match=match,images=images,reference=digest(reference)))
    new = evaluator.fid_features(extra).reshape(4,len(KINDS),2048)
    ref = np.vstack([real,evaluator.fid_features(references)])
    matrix=np.vstack([base,new.reshape(-1,2048)])
    bank = FixedReference(ref).bind(matrix)
    base_ids = np.r_[np.arange(len(base)),len(base)+np.arange(4)*len(KINDS)+KINDS.index('archived_match')]
    base_fid = bank.fid(base_ids)
    distances, replaced = [],{}
    for i in range(4):
        data = new[i].astype('float64')
        distances.append({a+'_vs_'+b:float(np.linalg.norm(data[j]-data[k]))
                for j,a in enumerate(KINDS) for k,b in enumerate(KINDS) if j<k})
    for j,k in enumerate(KINDS):
        ids = base_ids.copy()
        choices = len(base)+np.arange(4)*len(KINDS)+j
        one = []
        for i,c in enumerate(choices):
            separate = ids.copy()
            separate[len(base)+i]=c
            one.append(bank.fid(separate)-base_fid)
        ids[len(base):] = choices
        four = bank.fid(ids)
        replaced[k] = dict(fid132=four,delta=four-base_fid,individual_delta=one)
    OUT.mkdir(parents=True,exist_ok=True)
    save_bank(OUT/'diagnostic_features.npz',reference=ref,generated=matrix,ids=np.array([r['id'] for r in rows+inputs]))
    registry=survey(rows)
    store_result(OUT/'diagnostic.json',dict(n=132,repeat_rows=4,kind_order=list(KINDS),inputs=inputs,
            base_fid132=base_fid,comparisons=replaced,per_prompt_l2=distances,training_render_survey=registry,
            feature_archive=digest(OUT/'diagnostic_features.npz'),design=digest(native.DESIGN),
            clock=digest(native.OUT/'native_timing.json'),smoke=digest(native.OUT/'native_smoke.json'),
            historical_repeat=digest(history.OUT/'repeat128.json'),train_anchor_sha256=digest(anchor),
            feature_extractor=design['feature_policy']['extractor_sha256'],implementation=digest(Path(__file__)),
            scope='First two historical exploratory prompts routed to each gain. Three new same-session native '
                  'renders per row, one earlier matched endpoint and one earlier opposite. 128 fixed search unit '
                  'rows plus four matching exploratory positions, 132 matched JPEGs. CPU clean Inception, '
                  'four threads. These convenience rows and endpoint-specific repeat differences are descriptive.'))
    print(json.dumps(replaced,indent=2),flush=True)


if __name__=='__main__':
    run()
