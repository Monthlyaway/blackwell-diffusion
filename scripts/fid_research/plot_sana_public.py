"""Read the verified five-arm public Nunchaku SANA comparison and its paired timing session."""
from itertools import combinations

import numpy as np

from compare_flux_supervisors import read_feature
from sana_depth_confirm import verify_numbers
import sana_public_nvfp4_eval as stock

PANEL = 'sana_public400'
TITLE = 'SANA · released Nunchaku SVDQ and matched precision controls'
DISPLAY = {
    stock.PUBLIC: ('Released SVDQ', 'official', 160),
    'bf16': ('BF16', 'bf16', 0),
    'bf16_text_kv': ('BF16 text K/V', 'other', 160),
    'baseline': ('SVD32', 'svd', 200),
    'image_fid': ('FID-selected K', 'gain', 200),
}


def verified(plot, folder):
    path, marker = folder/'completion.json', folder/'verified.sha256'
    if not marker.is_file():
        return False
    plot.require(path.is_file() and marker.read_text().strip().split() == [plot.digest(path), plot.rel(path)],
                 'Verification marker differs from measured completion at ' + str(folder))
    return True


def collect(plot, points, intervals, pending):
    root = stock.OUT
    if not verified(plot, root):
        pending.append(dict(model='sana',study=root.name,missing=[plot.rel(root/'verified.sha256')]))
        return
    score, clock, specfile = (root/n for n in ('confirmation.json','latency.json','protocol.json'))
    end, report, times, spec, ex = (plot.read(root/n) for n in ('completion.json','confirmation.json','latency.json','protocol.json','execution.json'))
    manifest = stock.scope.PARENT/'confirm400.json'
    rows = plot.read(manifest)
    ids = [r['id'] for r in rows]
    run = plot.digest(root/'execution.json')
    arms = stock.ARMS
    plot.require(end['status']=='measured' and end['n']==report['n']==len(rows)==len(set(ids))==400
                 and report['manifest_sha256']==spec['manifest_sha256']==plot.digest(manifest)
                 and spec['ordered_rows_sha256']==ex['ordered_rows_sha256']==stock.study.objhash(rows)
                 and report['run']==end['run']==run and spec['arms']==arms and set(arms)==set(DISPLAY)
                 and report['protocol_sha256']==ex['protocol_sha256']==plot.digest(specfile)
                 and report['physical']==spec['physical']==ex['physical'] and len(set(ex['physical'].values()))==5
                 and report['coverage']==spec['coverage'] and spec['revision']==stock.release.REV
                 and spec['repo']==stock.release.REPO and spec['weights_sha256']==plot.digest(root/'weights.json')
                 and report['smoke_sha256']==stock.checked_smoke(rows[0],run)
                 and end['confirmation_sha256']==plot.digest(score)
                 and report['latency_sha256']==end['latency_sha256']==plot.digest(clock)
                 and end['table_sha256']==plot.digest(root/'fid_latency.csv') and end['figure_sha256']==plot.digest(root/'fid_latency.png'),
                 'Changed public SANA cohort, weights, session or verified measurements')
    stock.joint.masked.validate_timing(times,arms,rows,run,stock.joint.masked.timing_order(rows,arms))
    plot.require(times['median_seconds']==report['median_seconds'] and set(times['samples'])==set(arms),
                 'Expected single five-way public SANA timing session')
    donor = stock.joint.OUT
    selected = donor/'selection.json'
    donor_end = plot.read(donor/'completion.json')
    previous = plot.read(donor/'confirmation.json')
    plot.require(spec['donor_completion_sha256']==plot.digest(donor/'completion.json')
                 and donor_end['confirmation_sha256']==plot.digest(donor/'confirmation.json')
                 and previous['selection_sha256']==donor_end['selection_sha256']==plot.digest(selected)
                 and all(report['donors'][a]==previous['sources'][a] for a in stock.CONTROLS)
                 and set(report['donors'])==set(stock.CONTROLS), 'Mismatched SANA control source')
    ordinary = report['ordinary']
    plot.require(ordinary['n']==400 and ordinary['run']==run, 'Wrong public ordinary run')
    folder = root/'ordinary/features'
    real, _ = read_feature(folder/'reference.npz', rows, ordinary['feature_sha256']['reference'],
                           dict(spec['scorer'],run=run,source='reference',ordered_receipts_sha256=ordinary['ordered_receipts_sha256']))
    banks, ready = {}, []
    for a in arms:
        label, style, native = DISPLAY[a]
        coverage = spec['coverage'][a]
        if a == stock.PUBLIC:
            path = folder/(a+'.npz')
            sha = ordinary['feature_sha256'][a]
            provenance = dict(spec['scorer'],run=run,source=a,ordered_receipts_sha256=ordinary['ordered_receipts_sha256'])
            n, total = coverage['native_logical_projections'], coverage['logical_linear_or_pointwise']
            plot.require(coverage['bf16_text_kv']==40 and coverage['native_fused_gemms_per_block']==6 and coverage['blocks']==20,
                         'Invalid public SANA projection accounting')
        else:
            proof = report['donors'][a]
            path = plot.ROOT/proof['feature']
            sha = proof['sha256']
            provenance = dict(spec['scorer'],run=proof['run'],source=path.stem)
            n, total = coverage['native'], coverage['total']
        plot.require((n,total)==(native,200), 'Mismatched SANA native coverage at ' + a)
        banks[a], _ = read_feature(path,rows,sha,provenance)
        plot.require(banks[a].dtype==real.dtype==np.float32, 'Different SANA feature precision')
        parameters = dict(physical=spec['physical'][a], native_projections=n, total_projections=total,
                          release=spec['repo'] if a==stock.PUBLIC else None,
                          revision=spec['revision'] if a==stock.PUBLIC else None)
        arm = plot.Arm(path, sha, report['scores'][a]['fid'], dict(median_seconds=times['median_seconds'][a],samples=times['samples'][a]),
                       parameters,[a],a,label,style)
        row = plot.development_row('sana',PANEL,arm,400,ids,spec['manifest_sha256'],20,score,clock,
                                   selected if a=='image_fid' else specfile)
        ready.append(dict(row,feature_path=plot.rel(path),feature_sha256=sha,native_projection_count=n,
                          total_projection_count=total,speedup_vs_bf16=times['median_seconds']['bf16']/row['seconds']))
    labels = stock.study.groups(rows)
    replay = stock.scope.statistics(banks,real,labels)
    verify_numbers(report['scores'],replay['scores'])
    verify_numbers(report['deleted_fids'],replay['deleted_fids'])
    expected = {a+'_minus_'+b for b,a in combinations(arms,2)}
    plot.require(report['group_assignments_sha256']==stock.study.objhash(labels.tolist()) and
                 set(report['contrasts'])==set(replay['contrasts'])==expected, 'Incomplete public SANA pairwise contrasts')
    contrasts = []
    for key, current in replay['contrasts'].items():
        saved = report['contrasts'][key]
        for field in ('candidate','control'):
            plot.require(saved[field]==current[field], 'Reversed SANA contrast')
        verify_numbers({k:v for k,v in saved.items() if k not in ('candidate','control')},
                       {k:v for k,v in current.items() if k not in ('candidate','control')})
        contrasts.append(dict(model='sana',protocol=PANEL,contrast=key,candidate=saved['candidate'],baseline=saved['control'],
                          primary=(saved['candidate'],saved['control'])==('image_fid',stock.PUBLIC),difference=saved['delta'],
                          approximate_t95=saved['approximate_t95'],groups=10,group_hash=report['group_assignments_sha256'],
                          source=plot.rel(score),source_sha256=end['confirmation_sha256']))
    points.extend(ready)
    intervals.extend(contrasts)
    return contrasts


def markdown(plot, contrasts):
    if not contrasts:
        return []
    lines = ['## SANA released Nunchaku model on 400 development prompts', '',
             'The third-party released SVDQ model runs 160 of 200 logical projections in fused native NVFP4 and retains 40 BF16 text K/V projections. Its native self-attention constructor omits the nonzero output bias present in the released weights. The custom SVD32 and FID-selected K models run all 200 projections in native NVFP4. The BF16 text K/V control uses 160. All five single-image latency series come from one interleaved RTX 5090 session. [Weight and coverage audit](../../sana/public_nvfp4_baseline_v1/weights.md) · [Raw timing](../../sana/public_nvfp4_baseline_v1/latency.json)', '',
             '| Candidate minus control | ΔFID400 | Paired 95% interval |','| --- | ---: | ---: |']
    for c in sorted(contrasts,key=lambda x:not x['primary']):
        label = DISPLAY[c['candidate']][0]+' − '+DISPLAY[c['baseline']][0]
        if c['primary']:
            label = '**'+label+'**'
        lo,hi=c['approximate_t95']
        lines.append(f"| {label} | {c['difference']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines.append('')
    fold = stock.OUT.parent/'public_bias_fid_v1'
    if verified(plot, fold):
        completed, measured = plot.read(fold/'completion.json'), plot.read(fold/'confirmation.json')
        plot.require(completed['confirmation_sha256']==plot.digest(fold/'confirmation.json')
                     and measured['stock_completion_sha256']==plot.digest(stock.OUT/'completion.json')
                     and completed['selection_sha256']==plot.digest(fold/'selection.json')
                     and completed['selected']==measured['selected'], 'Changed bias-fold comparison')
        delta = measured['selected_minus_stock']['full']['delta']['fid']
        lines += [f"A separate four-candidate FID80 search selected the **{completed['selected']}** physical bias configuration. Its paired FID400 difference against the release is {delta:+.4f}. [Search](../../sana/public_bias_fid_v1/selection.json) · [Confirmation](../../sana/public_bias_fid_v1/confirmation.json)",'']
    return lines
