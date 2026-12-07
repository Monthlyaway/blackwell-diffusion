"""Recompute SANA physical-head image FID and the confirmation decision on CPU."""
import argparse
from collections import Counter

import numpy as np
from safetensors.torch import load_file

from pixart_last_step_paired2000 import groups
from sana_mjhq_channel_holdout_protocol import register as confirm_panel
from sana_offset_confirm import paired
from sana_physical_head_capture import LOCAL, OUT, ROOT, cap, digest, local, marker, read, require
from verify_deployment_table import gaussian_fid


def equal(a, b):
    np.testing.assert_allclose(a, b, atol=1e-7, rtol=0)


def verify(stage):
    protocol = read(OUT/'protocol.json')
    protocol_hash = digest(OUT/'protocol.json')
    for path, expected in protocol['sources'].items():
        require(digest(ROOT/path) == expected, f'Source changed: {path}')
    rows = read(cap.OUT/'train120.json')
    require(len(rows) == protocol['n'] == 120, 'Wrong training split')
    halves = Counter((r['category'], h) for r, h in zip(rows, protocol['halves'], strict=True))
    require(set(protocol['halves']) == {0, 1} and sorted(halves.values()) == [6]*20, 'Wrong split half allocations')
    if stage == 'protocol':
        return dict(protocol=protocol_hash, radius=protocol['radius']['rms_velocity'])
    smoke = read(OUT/'smoke.json')
    require(smoke['protocol'] == protocol_hash and smoke['row'] == digest(marker(rows[0]))
            and smoke['shape'] == [2, 1024, 2240] and smoke['native_calls'] == 20
            and smoke['probe']['changed_output_words'] > 0 and smoke['probe']['probe_gradient_frobenius'] > 0,
            'Smoke differs')
    audit = [read(marker(r)) for r in (rows[:1] if stage == 'smoke' else rows)]
    for r, rec in zip(rows[:len(audit)], audit, strict=True):
        require(rec['protocol'] == protocol_hash and rec['row'] == cap.objhash(r)
                and rec['tensors'] == digest(local(r, 'states')) and rec['png'] == digest(local(r, 'stock_png'))
                and rec['id'] == r['id'] and rec['seed'] == r['seed'] and rec['calls'] == 20,
                f"Changed capture row {r['id']}")
    if stage == 'smoke':
        return dict(smoke=smoke['id'], shape=smoke['shape'])
    caprec = read(OUT/'capture.json')
    stockfile = OUT/'stock_features.npz'
    require(caprec['protocol'] == protocol_hash and caprec['smoke'] == digest(OUT/'smoke.json')
            and caprec['features'] == digest(stockfile) and caprec['rows'] == [digest(marker(r)) for r in rows]
            and caprec['pngs'] == [r['png'] for r in audit], 'Mismatched stock bank')
    with np.load(stockfile, allow_pickle=False) as f:
        x, y = f['generated'], f['reference']
        require(f['ids'].tolist() == [r['id'] for r in rows] and x.shape == y.shape == (120, 2048), 'Wrong stock rows')
        delta = f['cpu_png'].astype(float)-x
        equal(caprec['cpu_gpu_max_absolute'], np.abs(delta).max(1))
        equal(caprec['cpu_gpu_relative_l2'], np.linalg.norm(delta, axis=1)/np.linalg.norm(x, axis=1))
    stock_score = gaussian_fid(x, y)
    equal(stock_score, caprec['fid'])
    if stage == 'capture':
        return dict(stock_fid120=stock_score)
    sel = read(OUT/'selection.json')
    prop = read(OUT/'proposal.json')
    headfile = OUT/'candidate_head.safetensors'
    dat = OUT/'selection_features.npz'
    require(prop['capture'] == digest(OUT/'capture.json') and prop['candidate'] == digest(headfile)
            and prop['words'] == cap.head.word_ids(load_file(str(headfile)))
            and prop['words']['bias'] == protocol['stock_head_words']['bias']
            and sel['protocol'] == prop['protocol'] == protocol_hash
            and sel['proposal'] == digest(OUT/'proposal.json') and sel['features'] == digest(dat)
            and sel['pngs'] == [digest(LOCAL/'candidate_png'/(r['filename']+'.png')) for r in rows],
            'Wrong scored physical head or candidate pixels')
    with np.load(dat, allow_pickle=False) as f:
        require(f['ids'].tolist() == [r['id'] for r in rows] and np.array_equal(f['stock'], x)
                and np.array_equal(f['reference'], y) and f['candidate'].shape == x.shape, 'Wrong training comparison')
        cand_score = gaussian_fid(f['candidate'], y)
    equal([stock_score, cand_score], [sel['scores']['stock'], sel['scores']['candidate']])
    selected = 'candidate' if cand_score < stock_score and prop['changed_weight_words'] else 'stock'
    require(sel['winner'] == selected, 'Wrong training winner')
    if stage == 'selection':
        return dict(stock_fid120=stock_score, candidate_fid120=cand_score, winner=selected)
    conf = read(OUT/'confirmation.json')
    require(conf['protocol'] == protocol_hash and conf['selection'] == digest(OUT/'selection.json'), 'Wrong fitting root')
    if selected == 'stock':
        require(conf['winner'] == 'stock' and conf['new_ordinary_pngs'] == 0, 'Wrong stop')
        return dict(stock_fid120=stock_score, candidate_fid120=cand_score, new_confirmation_images=0)
    panel, _ = confirm_panel()
    require(len(panel) == 400 and {r['id'] for r in panel}.isdisjoint(r['id'] for r in rows), 'Holdout overlap')
    folder = OUT/'confirm400'
    require(conf['new_ordinary_pngs'] == 800 and conf['clock'] == digest(folder/'latency.json')
            and conf['features'] == digest(folder/'features.npz'), 'Changed held-out sources')
    with np.load(folder/'features.npz', allow_pickle=False) as f:
        labels = groups(panel)
        require(f['ids'].tolist() == [r['id'] for r in panel] and np.array_equal(f['groups'], labels), 'Wrong held-out order')
        scores = paired(dict(stock=f['stock'], offset=f['candidate']), f['reference'], labels)
    equal([conf['scores']['stock'], conf['scores']['candidate']], [scores['scores']['stock'], scores['scores']['offset']])
    equal([conf['delta'], *conf['t95'], *conf['deleted']], [scores['delta'], *scores['t95'], *scores['deleted']])
    times = read(folder/'latency.json')
    for arm in ('stock', 'candidate'):
        bound = [digest(LOCAL/'confirm400'/arm/(r['filename']+'.png')) for r in panel]
        require(conf['images'][arm] == bound and len(times['seconds'][arm]) == 10 and times['warmups'] == 3,
                f'Wrong held-out evidence on arm {arm}')
        equal(conf['median_seconds'][arm], np.median(times['seconds'][arm]))
    ratio = conf['median_seconds']['candidate']/conf['median_seconds']['stock']
    equal(ratio, conf['latency_ratio'])
    require(conf['promoted'] == (scores['delta'] < 0 and ratio <= 1.05), 'Wrong decision')
    return dict(scores_fid400=conf['scores'], delta=scores['delta'], t95=conf['t95'], latency_ratio=ratio,
                promoted=conf['promoted'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['protocol', 'smoke', 'capture', 'selection', 'confirmation'])
    print(verify(parser.parse_args().stage))
