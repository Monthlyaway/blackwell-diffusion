"""Read the half-bias and zero-bias measurements from the rebuilt native SANA backend."""
import numpy as np

from compare_flux_supervisors import read_feature
from sana_depth_confirm import verify_numbers
import sana_public_nvfp4_eval as stock

PANEL = 'sana_exact_bias400'
TITLE = 'SANA · FID-selected self-attention bias on the rebuilt native kernel'


def collect(plot, points, paired):
    root = stock.OUT.parent / 'exact_bias_fid_v1'
    marker = root / 'completion.verified.sha256'
    if not marker.is_file():
        return
    end_path = root / 'completion.json'
    score = root / 'confirmation.json'
    selected = root / 'selection.json'
    clock = root / 'confirm400/latency.json'
    ex_path = root / 'confirm400/execution.json'
    end, result, choice, timing, ex = map(plot.read, (end_path, score, selected, clock, ex_path))
    run = plot.digest(ex_path)
    binding = plot.read(root / 'binding.json')
    design = plot.read(root / 'design.json')
    rows = plot.read(stock.scope.PARENT / 'confirm400.json')
    arms = ['zero', choice['selected']]
    plot.require(marker.read_text().split() == [plot.digest(end_path), plot.rel(end_path)] and
                 len(rows) == result['n'] == end['n'] == 400 and end['status'] == 'measured' and
                 end['confirmation_sha256'] == plot.digest(score) and
                 end['binding_sha256'] == result['binding_sha256'] == ex['binding_sha256'] == plot.digest(root / 'binding.json') and
                 end['stock_completion_sha256'] == result['stock_completion_sha256'] == plot.digest(stock.OUT / 'completion.json') and
                 end['selection_sha256'] == ex['selection_sha256'] == result['selection_sha256'] == plot.digest(selected) and
                 choice['selected'] == result['selected'] == end['selected'] == 'half' and choice['gain'] == .5 and
                 end['rebuilt_latency_sha256'] == result['rebuilt_timing']['sha256'] == plot.digest(clock) and
                 timing['median_seconds'] == result['rebuilt_timing']['median_seconds'] and
                 ex['arms'] == arms and result['physical'] == ex['physical'] == {k:binding['physical'][k] for k in arms} and
                 ex['ordered_rows_sha256'] == stock.study.objhash(rows) and ex['scorer'] == design['scorer'] and
                 design['manifest_sha256']['confirm'] == plot.digest(stock.scope.PARENT / 'confirm400.json'),
                 'Unmatched rebuilt SANA weights, confirmation, cohort or timing')
    stock.joint.masked.validate_timing(timing, arms, rows, run, stock.joint.masked.timing_order(rows, arms))
    ordinary = result['ordinary']
    plot.require(ordinary['run'] == run and ordinary['n'] == len(rows), 'Different rebuilt SANA feature bank')
    banks = {}
    built = []
    for key in ['reference', *arms]:
        path = root / 'confirm400/features' / (key + '.npz')
        sha = ordinary['feature_sha256'][key]
        banks[key], _ = read_feature(path, rows, sha, dict(ex['scorer'], run=run, source=key,
                                     ordered_receipts_sha256=ordinary['ordered_receipts_sha256']))
        if key == 'reference':
            continue
        label, style = ('Rebuilt, zero bias', 'svd') if key == 'zero' else ('FID-selected half bias', 'gain')
        params = dict(physical=ex['physical'][key], extension_sha256=binding['extension_sha256'],
                      bias_strength=design['roles'][key], native_projections=160, total_projections=200)
        arm = plot.Arm(path, sha, result['scores'][key]['fid'],
                       dict(samples=timing['samples'][key], median_seconds=timing['median_seconds'][key]),
                       params, [key], key, label, style)
        row = plot.development_row('sana', PANEL, arm, len(rows), [r['id'] for r in rows],
                                   design['manifest_sha256']['confirm'], 20, score, clock, selected)
        built.append(dict(row, feature_path=plot.rel(path), feature_sha256=sha, native_projection_count=160,
                          total_projection_count=200))
    real = banks.pop('reference')
    base = plot.read(stock.OUT / 'confirmation.json')['ordinary']
    released_ref, _ = read_feature(stock.OUT / 'ordinary/features/reference.npz', rows,
                                   base['feature_sha256']['reference'], dict(ex['scorer'], run=base['run'], source='reference',
                                   ordered_receipts_sha256=base['ordered_receipts_sha256']))
    plot.require(np.array_equal(released_ref, real), 'Different real reference features between SANA runtimes')
    labels = stock.study.groups(rows)
    stats = stock.scope.statistics(banks, real, labels)
    for key in arms:
        verify_numbers(result['scores'][key], stats['scores'][key])
        verify_numbers(result['deleted_fids'][key], stats['deleted_fids'][key])
    delta = result['contrasts']['half_minus_zero']
    current = stats['contrasts']['half_minus_zero']
    plot.require(delta['candidate'] == current['candidate'] == 'half' and delta['control'] == current['control'] == 'zero'
                 and result['group_assignments_sha256'] == stock.study.objhash(labels.tolist()), 'Different primary contrast')
    for key in ('delta', 'approximate_t95', 'delete_group_deltas'):
        verify_numbers({key:delta[key]}, {key:current[key]})
    points.extend(built)
    paired.append(dict(model='sana', protocol=PANEL, contrast='half_minus_zero', candidate='half', baseline='zero',
                       primary=True, difference=delta['delta'], approximate_t95=delta['approximate_t95'], groups=10,
                       source=plot.rel(score), source_sha256=plot.digest(score)))
    return delta


def markdown(delta):
    if delta is None:
        return []
    lo, hi = delta['approximate_t95']
    return [f"The half-strength self-attention bias selected by FID80 changed FID400 by {delta['delta']:+.4f} "
            f"against zero bias on the same rebuilt native backend (paired 95% interval [{lo:+.4f}, {hi:+.4f}]). "
            "Both rebuilt models share an interleaved timing session. The release has its own timing session. "
            "[Weights, speed and independent confirmation](../../sana/exact_bias_fid_v1/results.md)", '']
