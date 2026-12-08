"""Publish scores for a newly generated SANA schedule and its separately generated, re-timed stock control."""
import numpy as np

from plot_common_native_final import matrix_sha
from plot_sana_fused_final import interval
from sana_masked_kv_final5000 import estimates
from sana_public_velocity_fid import verify_numbers as verify, objhash, require


def comparison(plot, metrics, root, donor_root, panel, arm, plan, cohort, labels, donor, stock_receipts,
               report, raw, settings, names, read_bank, *, score_file='confirmation.json'):
    ids = [r['id'] for r in cohort]
    roles = ['stock',arm]
    selection, score, clock = (root/file for file in ('decision.json',score_file,'latency.json'))
    score_hash, clock_hash = map(plot.digest, (score,clock))
    run = report['run']
    ordinary = report['ordinary']
    seconds = raw['median_seconds']
    banks, hashes, paths = {}, {}, {}
    real = None
    for key, folder, receipts, bank_hashes, generation in [
        ('stock', donor_root, stock_receipts, donor['feature_sha256'], donor['run']),
        (arm, root, ordinary['ordered_receipts_sha256'], ordinary['feature_sha256'], run),
    ]:
        ref, meta, _ = read_bank(plot, folder, cohort, bank_hashes, 'reference', plan['scorer'], generation, receipts)
        require(objhash(meta['image_hashes']) == plan['reference_sha256'] and (real is None or np.array_equal(real, ref)),
                'Different promoted and released stock reference features')
        real = ref
        banks[key], _, paths[key] = read_bank(plot, folder, cohort, bank_hashes, key, plan['scorer'], generation, receipts)
        hashes[key] = bank_hashes[key]
    ref_sha = matrix_sha(real)
    cache_key = '/'.join((panel,plot.digest(root/'protocol.json'),arm,hashes['stock'],hashes[arm],ref_sha,plan['group_assignments_sha256']))
    if cache_key not in metrics.values:
        metrics.values[cache_key] = estimates(banks, real, labels, dict(selected=arm,baseline='stock'))
    stats = metrics.values[cache_key]
    verify(stats, report['statistics'])
    verify(stats['scores']['stock'], donor['score'])
    require(abs(stats['scores'][arm]['fid'] - ordinary['scores'][arm]['fid']) < 1e-5, 'Different ordinary promoted FID')
    points, absolute = [], {}
    for role in roles:
        stock = role == 'stock'
        value = stats['scores'][role]['fid']
        se, bounds = interval(value, [v[role]['fid'] for v in stats['deleted_scores']])
        origin = donor_root/'confirmation.json' if stock else score
        params = dict(physical=settings[role]['physical'],schedule_physical=settings[role]['schedule_physical'],
                      transformer=plan['physical']['released'], generation_run=donor['run'] if stock else run, timing_run=raw['run'])
        params.update(settings[role])
        params.update(reference_array_sha256=ref_sha, native_projections=160, total_projections=200,
                      donor_completion_sha256=donor['stock_completion_sha256'], donor_execution_sha256=donor['run'],
                      donor_feature_sha256=hashes['stock'], generation_score_source=plot.rel(origin), generation_score_sha256=plot.digest(origin))
        config = plot.Arm(paths[role], hashes[role], value, dict(median_seconds=seconds[role],samples=raw['samples'][role]),
                          params, [role], role, names[role], 'official' if stock else 'gain')
        row = plot.development_row('sana',panel,config,len(ids),ids,plan['panel']['manifest_sha256'],20,score,clock,selection)
        points.append(dict(row,fid_t95_lo=bounds[0],fid_t95_hi=bounds[1],fid_delete_se=se,
                           native_projection_count=160,total_projection_count=200))
        absolute[role] = dict(fid=value,se=se,approximate_t95=bounds,seconds=seconds[role])
    delta = stats['contrasts']['selected_minus_baseline']
    pair = dict(model='sana',protocol=panel,contrast=arm+'_minus_stock',candidate=arm,baseline='stock',primary=True,
                difference=delta['delta'],approximate_t95=delta['approximate_t95'],se=delta['se'],groups=10,
                group_hash=plan['group_assignments_sha256'],source=plot.rel(score),source_sha256=score_hash)
    evidence = dict(panel=panel,status='measured',selected=arm,n=len(ids),new_final_images=len(ids),reused_stock_images=len(ids),
                    new_timed_calls=sum(len(v) for v in raw['samples'].values()),absolute=absolute,paired=pair,reference_array_sha256=ref_sha,
                    clock=plot.rel(clock),clock_sha256=clock_hash,donor_clock=donor['clock'],timing_ratio=report['timing_ratio'],
                    decision=plot.rel(selection),score=plot.rel(score),score_sha256=score_hash)
    return evidence, points, pair
