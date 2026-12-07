"""Recompute the ordinary SANA offset FID, deletion interval and timing from saved measurements."""
from pathlib import Path

import numpy as np

from pixart_last_step_paired2000 import groups
from sana_cfg_image_fid import contrast, sample_scores
from sana_mjhq_channel_holdout_protocol import register as confirm_panel
from sana_offset_mjhq import OUT, cap, digest, read, require


def verify():
    rows, _ = confirm_panel()
    result = read(OUT / 'confirmation.json')
    folder = OUT / 'confirm400'
    execution = read(folder / 'execution.json')
    run_hash = digest(folder / 'execution.json')
    row_ids = [row['id'] for row in rows]
    arms = ('stock', 'offset')
    require(execution['panel'] == digest(cap.midpoint.CONFIRM) and execution['ids'] == row_ids
            and result['new_confirm_images'] == 2 * len(rows) == 800
            and result['protocol'] == execution['protocol'] == digest(OUT / 'mjhq_protocol.json')
            and result['selection'] == execution['selection'] == digest(OUT / 'mjhq_selection.json')
            and result['implementation'] == execution['implementation'] == digest(Path(__file__).with_name('sana_offset_confirm.py')),
            'Mismatched terminal-offset experiment')
    require(set(row_ids).isdisjoint(read(OUT / 'mjhq_selection.json')['ids']), 'Training and confirmation overlap')
    for i, row in enumerate(rows):
        order = arms if i % 2 == 0 else arms[::-1]
        for arm in order:
            stem = folder / arm / row['filename']
            image = digest(stem.parent / (stem.name + '.png'))
            require(read(stem.parent / (stem.name + '.json')) == dict(run=run_hash, id=row['id'], seed=row['seed'],
                    arm=arm, order=list(order), png=image) and image == result['pngs'][arm][i], 'Changed held-out row')
    bank = folder / 'features.npz'
    labels = groups(rows)
    require(result['features'] == digest(bank), 'Changed feature archive')
    with np.load(bank, allow_pickle=False) as f:
        require(f['ids'].tolist() == row_ids and np.array_equal(labels, f['groups']), 'Different feature order')
        banks = {arm: f[arm] for arm in (*arms, 'reference')}
    require(all(a.shape == (400, 2048) and a.dtype == np.float32 and np.isfinite(a).all() for a in banks.values()),
            'Unexpected Inception features')
    table = sample_scores(banks, labels, arms)
    paired = contrast(table, {'offset': 1, 'stock': -1})
    np.testing.assert_allclose([table[0][arm] for arm in arms], [result['scores'][arm] for arm in arms], rtol=0, atol=1e-7)
    for key, field in [('value', 'delta'), ('t95', 't95'), ('deleted', 'deleted')]:
        np.testing.assert_allclose(paired[key], result[field], rtol=0, atol=1e-7)
    clock = folder / 'latency.json'
    timing = read(clock)
    require(result['clock'] == digest(clock) and timing['run'] == run_hash and timing['warmups'] == 3, 'Wrong clock')
    medians = {}
    for arm in arms:
        calls = np.asarray(timing['seconds'][arm])
        require(calls.shape == (10,) and np.all(np.isfinite(calls) & (calls > 0)), 'Incomplete raw calls')
        medians[arm] = float(np.median(calls))
        np.testing.assert_allclose(medians[arm], result['elapsed_median'][arm], rtol=0, atol=1e-12)
    ratio = medians['offset'] / medians['stock']
    np.testing.assert_allclose(ratio, result['latency_ratio'], rtol=0, atol=1e-12)
    require(result['promoted'] == (paired['value'] < 0 and ratio <= 1.05), 'Different advancement decision')
    return dict(scores=table[0], delta=paired['value'], t95=paired['t95'], median_seconds=medians,
                latency_ratio=ratio, promoted=result['promoted'])


if __name__ == '__main__':
    import json
    print(json.dumps(verify(), indent=2))
