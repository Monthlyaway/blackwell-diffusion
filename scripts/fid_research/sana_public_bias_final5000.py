"""Measure the third-party fused SANA release and any promoted FID-selected overlay on common MJHQ5000."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path

import numpy as np
from scipy.stats import t

from audit_next_round_data import lexical
from flux_final5000 import MANIFEST, final_rows
from pixart_kv_final5000 import gaussian_scores
from sana_depth_confirm import verify_numbers
import sana_public_bias_fid as fit


stock, study = fit.stock, fit.study
ROOT, digest, read, require = fit.ROOT, fit.digest, fit.read, fit.require
OUT = fit.OUT.parent/'public_bias_final5000_v1'
COMMON = ROOT/'results/fid_protocol/unified_native_final5000'
GATE_SHA = '4ad36bff82b5f931ec03a49a2cc72cd11e8bc89262a00328cfcde55fe44fc016'


def promotion(distinct, difference, ratio):
    require(np.isfinite(difference) and np.isfinite(ratio) and ratio > 0, 'Invalid FID400 or latency')
    return distinct and difference < 0 and ratio <= 1.05


def prepare():
    gate = read(OUT/'gate.json')
    require(digest(OUT/'gate.json') == GATE_SHA and not gate['confirmation_complete_at_registration']
            and gate['search80_selection_sha256'] == digest(fit.OUT/'selection.json'), 'Changed prospective gate')
    rows = final_rows()
    search, confirm, overlay, spec, _ = fit.register()
    calibration = read(ROOT/'artifacts/data/calibration.json')
    old = search + confirm + calibration
    for key, normalize in [('id', str), ('prompt', lexical)]:
        require({normalize(r[key]) for r in rows}.isdisjoint(normalize(r[key]) for r in old),
                'Final panel overlaps calibration or model selection')
    old_refs = {digest(Path(r['reference_image'])) for r in search+confirm}
    checksums = [digest(Path(r['reference_image'])) for r in rows]
    require(old_refs.isdisjoint(checksums), 'Final references overlap earlier image comparisons')
    common = read(COMMON/'protocol.json')
    reference = read(COMMON/'reference_inputs.json')
    require(common['files']['final_manifest']['sha256'] == digest(MANIFEST) == reference['manifest']
            and reference['n'] == len(rows) == 5000 and study.objhash(checksums) == reference['ordered_jpeg_sha256'],
            'Different final5000 population or reference JPEGs')
    labels = study.groups(rows)
    require(all(sorted(Counter(r['category'] for r,g in zip(rows,labels,strict=True) if g==i).values()) == [50]*10
                for i in range(10)), 'Unbalanced paired omissions')
    protocol = dict(n=len(rows), model='SANA-1.6B', resolution=1024, steps=20, guidance=4.5, batch=1,
                    common_protocol_sha256=digest(COMMON/'protocol.json'), manifest_sha256=digest(MANIFEST),
                    ordered_rows_sha256=study.objhash(rows), reference_sha256=study.objhash(checksums),
                    group_assignments_sha256=study.objhash(labels.tolist()), gate_sha256=GATE_SHA,
                    source_sha256={p.name:digest(p) for p in (Path(__file__),Path(fit.__file__),
                                       Path(stock.__file__),Path(__file__).with_name('pixart_kv_final5000.py'))},
                    fit_protocol_sha256=digest(fit.OUT/'protocol.json'), scorer=spec['scorer'],
                    gpu=spec['binding']['confirm']['gpu'],
                    timing='Three warmups then ten synchronized ordinary calls per physical arm, same batch-one seed schedule.',
                    uncertainty='Ten balanced paired delete groups of 500 images. With stock alone report its FID5000 and latency.')
    stock.freeze(OUT/'protocol.json',protocol)
    return rows, overlay, spec, protocol


def selected(spec):
    marker=fit.OUT/'verified.sha256'
    expected = digest(fit.OUT/'completion.json')+'  '+str((fit.OUT/'completion.json').relative_to(ROOT))
    require(marker.read_text().strip()==expected, 'Expected an independently reproduced FID400 gate')
    end, quality, selection = [read(fit.OUT/f) for f in ('completion.json','confirmation.json','selection.json')]
    winner=selection['selected']
    pair=quality['selected_minus_stock']['full']
    times=quality['median_seconds']
    d=pair['candidate']['fid']-pair['original']['fid']
    ratio=times[winner]/times['stock']
    require(end['confirmation_sha256']==digest(fit.OUT/'confirmation.json') and end['status']=='measured'
            and quality['n']==end['n']==400 and end['selection_sha256']==quality['selection_sha256']==digest(fit.OUT/'selection.json')
            and end['selected']==quality['selected']==winner and abs(d-pair['delta']['fid'])<1e-7
            and ratio==quality['selected_over_stock'] and all(quality['physical'][a]==spec['physical'][a] for a in times)
            and digest(ROOT/quality['latency_source'])==end['latency_sha256']==quality['latency_sha256'],
            'Expected matched ordinary FID and timing for the selected stock overlay')
    advance=promotion(spec['physical'][winner]!=spec['physical']['stock'],d,ratio)
    arms=['stock',winner] if advance else ['stock']
    decision=dict(advance=advance, winner=winner, arms=arms, physical={a:spec['physical'][a] for a in arms},
                  delta400=d, ratio400=ratio, selection_sha256=digest(fit.OUT/'selection.json'),
                  confirmation_sha256=end['confirmation_sha256'], completion_sha256=digest(fit.OUT/'completion.json'),
                  protocol_sha256=digest(OUT/'protocol.json'))
    stock.freeze(OUT/'decision.json',decision)
    return decision


def evaluate(stage):
    rows,overlay,spec,plan=prepare()
    if stage=='prepare':
        return
    decision=selected(spec)
    if stage=='gate':
        return
    replay=stage=='verify' or (OUT/'confirmation.json').is_file()
    arms=decision['arms']
    if not replay:
        study.encode_manifest('sana', rows)
    binding=dict(gpu=plan['gpu'],embeddings_sha256=fit.masked.embedding_hash(rows),references_sha256=plan['reference_sha256'])
    if not replay:
        stock.joint.shared.device_binding('public SANA final',rows,binding)
    deployment=None if replay else fit.Deployment(overlay,spec,winner=decision['winner'])
    stock.freeze(OUT/'execution.json',dict(protocol_sha256=digest(OUT/'protocol.json'),decision_sha256=digest(OUT/'decision.json'),
                                          arms=arms,physical=decision['physical'],**binding))
    run=digest(OUT/'execution.json')
    banks,receipt=study.measure(OUT/'ordinary',rows,arms,run,spec['scorer'],deployment)
    seconds=study.benchmark(OUT,deployment,rows,arms,run)
    real=banks.pop('reference')
    groups=study.groups(rows)
    scores=gaussian_scores(banks,real,slice(None))
    for a in arms:
        require(abs(scores[a]['fid']-receipt['scores'][a]['fid'])<1e-5, 'Feature-space and sample-space FID disagree')
    stats=dict(scores=scores)
    if decision['advance']:
        winner=decision['winner']
        omitted=[gaussian_scores(banks,real,groups!=i) for i in range(10)]
        delta=scores[winner]['fid']-scores['stock']['fid']
        drops=np.array([s[winner]['fid']-s['stock']['fid'] for s in omitted])
        se=float(np.sqrt(.9*np.square(drops-drops.mean()).sum()))
        margin=float(t.ppf(.975,9))*se
        stats.update(deleted=omitted,contrast=dict(delta=delta,delete_group_se=se,approximate_t95=[delta-margin,delta+margin]))
    result=dict(n=5000,run=run,arms=arms,physical=decision['physical'],median_seconds=seconds,
                feature_sha256=receipt['feature_sha256'],order_sha256=receipt['order_sha256'],
                rows_sha256=receipt['ordered_receipts_sha256'],latency_sha256=digest(OUT/'latency.json'),
                decision_sha256=digest(OUT/'decision.json'),statistics=stats)
    path=OUT/'confirmation.json'
    if replay:
        prior=read(path)
        verify_numbers(prior['statistics'],stats)
        result['statistics']=prior['statistics']
    stock.freeze(path,result)
    stock.freeze(OUT/'completion.json',dict(status='measured',n=5000,unique_arms=len(arms),run=run,
                                          confirmation_sha256=digest(path),latency_sha256=result['latency_sha256']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','gate','run','verify'))
    args=cli.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        evaluate(args.stage)
