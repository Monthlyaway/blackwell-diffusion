"""Propose from a feature chord, then select and confirm only on measured ordinary image FIDs."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

from blackwell_quant.evaluation import ImageEvaluator
from confirm_pixart_terminal import policy
from pixart_bias_search import score_precision
from pixart_last_step_paired2000 import groups
from pixart_poll_winner import store_result
from sana_cfg_image_fid import sample_scores
from sana_head_step_math import chord_minimum
from sana_mjhq_channel_optimizer import save_bank
from sana_null_value_repeat import confidence
from search_fid_features import fid_terms
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import digest, read, require

BASE = dict(stock=0., half=.5, full=1.)


def words(d, alpha):
    return d.word_ids(d.head_weights(alpha))


def identify(d, alpha):
    proposed = words(d, alpha)
    base = {name:words(d,a) for name,a in BASE.items()}
    require(len({v['weight'] for v in base.values()}) == 3 and
            all(v['bias'] == proposed['bias'] for v in base.values()), 'Base physical weights or fixed bias changed')
    return next((k for k,v in base.items() if v == proposed), 'probe'), proposed


def selected_arm(scores, alphas):
    require(set(scores) == set(alphas) and np.isfinite(list(scores.values())).all(), 'Invalid measured arm scores')
    return min(scores, key=lambda k:(scores[k],alphas[k]))


def images(d, stage, rows, roots, alphas):
    path = d.OUT/stage/'render.json'
    item = read(path)
    require(all(item[k] == v for k,v in roots.items()) and item['stage'] == stage
            and item['alphas'] == alphas and set(item['arms']) == set(alphas)
            and item['heads'] == {k:words(d,a) for k,a in alphas.items()}
            and item['rows_sha256'] == d.cap.objhash(rows) and item['schedule'] == read(d.OUT/'implementation.json')['timesteps']
            and item['skipped'] is (not alphas)
            and len(item['row_receipts']) == (len(rows) if alphas else 0), 'Different render stage or physical arms')
    if stage == 'fit/probe':
        require(item['proposal'] == digest(d.OUT/'proposal.json'), 'Different proposed physical step')
    if stage == 'confirm':
        require(item['selection'] == digest(d.OUT/'selection.json'), 'Different selected physical step')
    files, hashes = {}, {}
    for arm, records in item['arms'].items():
        require(len(records) == len(rows) and all(all(rec[k] == row[k] for k in ('id','filename','seed'))
                for rec,row in zip(records,rows,strict=True)), 'Unpaired native image rows')
        files[arm] = [d.ROOT/rec['path'] for rec in records]
        hashes[arm] = [rec['sha256'] for rec in records]
        split = 'confirm' if stage == 'confirm' else 'fit'
        require(len(set(files[arm])) == len(rows) and files[arm] == [d.png(split,arm,r) for r in rows],
                'Duplicate or incorrect native image paths')
    split = 'fit200' if stage.startswith('fit/') else 'confirm400'
    if stage != 'fit/probe':
        files['reference'] = [Path(row['reference_image']) for row in rows]
        hashes['reference'] = read(d.OUT/'protocol.json')['reference_sha256'][split]
    return files, hashes, digest(path)


def bank(d, stage, rows, roots, alphas, *, verify):
    files, hashes, render = images(d,stage,rows,roots,alphas)
    archive = d.OUT/stage/'features.npz'
    marker = d.OUT/stage/'extraction.json'
    ids = [r['id'] for r in rows]
    source = dict(**roots, render=render, scorer=policy(), ids=ids, images=hashes)
    require(source['scorer'] == read(d.OUT/'implementation.json')['scorer'], 'Different registered Inception scorer')
    if not marker.exists():
        require(not verify,'Missing previously scored physical bank '+stage)
        if files:
            require(all([digest(p) for p in paths] == hashes[name] for name,paths in files.items()),
                    'Real JPEG or native PNG changed before Inception extraction')
            rendered = read(d.OUT/stage/'render.json')
            for i,row in enumerate(rows):
                marker_path = d.local_marker(stage,row)
                require(digest(marker_path) == rendered['row_receipts'][i], 'Different native row receipt')
                rec = read(marker_path)
                require(rec['row'] == d.cap.objhash(row) and rec['images'] == {k:v[i] for k,v in rendered['arms'].items()},
                        'Different signed physical image source')
                for arm in alphas:
                    ref = rec['observation'] if arm == 'stock' else rec['alternates'][arm]
                    with Image.open(files[arm][i]) as image:
                        require(image.format == 'PNG' and d.cap.rgb_hash(image) == ref['rgb'], 'Different decoded native RGB')
            with score_precision():
                evaluator = ImageEvaluator(device='cuda',batch_size=8)
                data = {k:evaluator.fid_features(paths) for k,paths in files.items()}
            require(all(x.shape == (len(rows),2048) and x.dtype == np.float32 and np.isfinite(x).all()
                        for x in data.values()),'Invalid ordinary Inception features')
            save_bank(archive,ids=np.array(ids),**data)
        d.seal(marker, dict(**source, features=digest(archive) if files else None))
    require(read(marker) == dict(**source, features=digest(archive) if files else None), 'Different signed portable features')
    if not files:
        return {}, digest(marker)
    with np.load(archive,allow_pickle=False) as record:
        require(record['ids'].tolist() == ids and set(record.files) == {'ids',*files}, 'Unpaired portable features')
        data = {k:record[k] for k in files}
    require(all(x.shape == (len(rows),2048) and x.dtype == np.float32 and np.isfinite(x).all()
                for x in data.values()),'Different Inception width, precision or values')
    return data, digest(marker)


def scores(bank):
    real = bank['reference']
    values = {a:gaussian_fid(x,real) for a,x in bank.items() if a != 'reference'}
    require(all(abs(v-fid_terms(bank[a],real)['fid']) < 1e-7 for a,v in values.items()),
            'Independent image FID differs')
    return values


def propose(d, roots, *, verify):
    rows = d.rows('fit')
    require(len(rows) == 200, 'Expected 200 fit images')
    base, receipt = bank(d,'fit/base',rows,roots,BASE,verify=verify)
    fit = chord_minimum(base['stock'],base['full'],base['reference'])
    actual = scores(base)
    require(all(abs(actual[a]-fit[a+'_score']) < 1e-7 for a in ('stock','full')), 'Feature-chord endpoints differ')
    alias, head = identify(d,fit['alpha'])
    path = d.OUT/'proposal.json'
    require(not verify or path.is_file(), 'No frozen chord proposal')
    store_result(path,dict(**roots, base_render=digest(d.OUT/'fit/base/render.json'), base_extraction=receipt,
                           alpha=fit['alpha'],alias=alias,head_words=head,chord=fit,physical_fid200=actual,
                           half_actual_minus_chord=actual['half']-fit['half_score']))
    return rows, base, read(path)


def select(d, roots, *, verify):
    rows, base, proposal = propose(d,roots,verify=True)
    extras = {'probe':proposal['alpha']} if proposal['alias'] == 'probe' else {}
    new, receipt = bank(d,'fit/probe',rows,roots,extras,verify=verify)
    alphas = {**BASE,**extras}
    actual = scores({**base,**new})
    winner = selected_arm(actual,alphas)
    path = d.OUT/'selection.json'
    require(not verify or path.is_file(), 'No frozen selection')
    store_result(path,dict(**roots,proposal=digest(d.OUT/'proposal.json'),base_render=proposal['base_render'],
                 probe_render=digest(d.OUT/'fit/probe/render.json'),base_extraction=proposal['base_extraction'],
                 probe_extraction=receipt,scores=actual,winner=winner,alphas=alphas,alpha=alphas[winner],
                 head_words=words(d,alphas[winner]),fit_pngs=len(rows)*len(alphas),
                 probe_physical_fid=actual[proposal['alias']],probe_chord_fid=proposal['chord']['score'],
                 probe_actual_minus_chord=actual[proposal['alias']]-proposal['chord']['score'],
                 half_actual_minus_chord=proposal['half_actual_minus_chord']))
    return read(path)


def clock(item, rows, alphas, origin):
    arms = list(alphas)
    orders = [arms[i%len(arms):]+arms[:i%len(arms)] for i in range(13)]
    require(all(item[k] == v for k,v in origin.items()) and item['alphas'] == alphas
            and item['rows'] == [r['id'] for r in rows[:13]] and item['orders'] == orders,'Different ordinary clock design')
    for key,n in [('warmup_seconds',3),('seconds',10)]:
        require(set(item[key]) == set(arms) and all(len(raw) == n and np.isfinite(raw).all() and min(raw) > 0
                for raw in item[key].values()),'Invalid ordinary warmup or timed samples')
    return {a:median(item['seconds'][a]) for a in arms}


def statistics(banks, rows, selected):
    labels = groups(rows)
    cats = {r['category'] for r in rows}
    for i in range(10):
        counts = Counter(r['category'] for r,g in zip(rows,labels,strict=True) if g == i)
        require(set(counts) == cats and len(cats) == 10 and set(counts.values()) == {len(rows)//100},
                'Unbalanced categories in the delete group')
    arms = [a for a in banks if a != 'reference']
    table = sample_scores(banks,labels,arms)
    independent = scores(banks)
    require(all(abs(table[0][a]-independent[a]) < 1e-7 for a in arms),'Different FID400')
    paired = {}
    for control in ('stock','full'):
        values = [s[selected]-s[control] for s in table]
        paired['selected_minus_'+control] = confidence(values[0],values[1:])
    return dict(scores=table[0],selected_arm=selected,contrasts=paired,groups=labels.tolist())


def confirm(d, roots):
    selection = select(d,roots,verify=True)
    origin = dict(**roots,selection=digest(d.OUT/'selection.json'))
    path = d.OUT/'confirmation.json'
    if selection['winner'] == 'stock':
        store_result(path,dict(**origin,winner='stock',new_quality_images=0,new_ordinary_prefixes=0,measured_latency=None))
        return
    rows = d.rows('confirm')
    require(len(rows) == 400 and {r['id'] for r in rows}.isdisjoint(r['id'] for r in d.rows('fit')), 'Wrong confirm panel')
    selected = 'full' if selection['head_words'] == words(d,1.) else 'selected'
    alphas = dict(stock=0.,full=1.)
    if selected != 'full':
        alphas[selected] = selection['alpha']
    matrices, receipt = bank(d,'confirm',rows,roots,alphas,verify=False)
    raw_clock = read(d.OUT/'latency.json')
    require(not raw_clock['skipped'] and raw_clock['warmups'] == 3
            and raw_clock['heads'] == {a:words(d,v) for a,v in alphas.items()}, 'Different timed physical heads')
    timings = clock(raw_clock,rows,alphas,origin)
    store_result(path,dict(**origin,**statistics(matrices,rows,selected),winner=selection['winner'],alpha=selection['alpha'],
                 extraction=receipt,render=digest(d.OUT/'confirm/render.json'),clock=digest(d.OUT/'latency.json'),
                 clock_scope=raw_clock['scope'],median_seconds=timings,selected_over_stock=timings[selected]/timings['stock'],
                 selected_over_full=timings[selected]/timings['full'],new_quality_images=len(rows)*len(alphas),
                 new_ordinary_prefixes=len(rows),common_prefix_alternative_images=len(rows)*(len(alphas)-1)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('propose','select','confirm'))
    args = cli.parse_args()
    import sana_head_step_driver as driver
    with (driver.OUT/'.score.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        base = driver.roots()
        if args.stage == 'confirm':
            confirm(driver,base)
        else:
            {'propose':propose,'select':select}[args.stage](driver,base,verify=False)
