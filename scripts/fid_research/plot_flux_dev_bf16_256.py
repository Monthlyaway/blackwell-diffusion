"""Use one measured BF16 deployment as the reference for both matched dev FID256 studies."""
import json
import math

import flux_dev_bf16_256 as bf

POOLED = 'flux_dev_pooled256'
PANEL_KEYS = ('count','quality_manifest_sha256','ids_sha256','steps','resolution')


def shared_rows(rows, model, protocol, panel):
    if not panel or model != 'flux_dev' or protocol != POOLED:
        return panel
    origins=[r for r in rows if (r['model'],r['protocol'],r['method']) == ('flux_dev','confirmation','bf16')]
    if not origins:
        return panel
    if len(origins)!=1 or any(r['method']=='bf16' for r in panel):
        raise ValueError('Duplicate BF16 source/marker on the ordinary dev panel')
    row=origins[0]
    ref=json.loads(row['parameters_json'])['reference_sha256']
    if (row['count']!=256 or any(any(r[k]!=row[k] for k in PANEL_KEYS)
                                  or json.loads(r['parameters_json']).get('reference_sha256')!=ref for r in panel)):
        raise ValueError('BF16 and pooled dev do not share the same independent cohort or reference')
    return [*panel,dict(row,protocol=protocol)]


def collect(plot,points,intervals,pending):
    done=bf.OUT/'completion.json'
    if not done.is_file():
        if (bf.OUT/'protocol.json').is_file():
            pending.append(dict(model='flux_dev',study=bf.OUT.name,missing=[plot.rel(done)]))
        return None
    study,search,rows,plan=bf.protocol()
    result=bf.validate(study,search,rows,plan)
    bf.store_result(done,result)  # Existing-file branch checks the persisted measurement without writing.
    native=[r for r in points if (r['model'],r['protocol'],r['method'])==('flux_dev','confirmation','official')]
    if (len(native)!=1 or native[0]['count']!=len(rows) or native[0]['quality_manifest_sha256']!=plan['manifest']
            or not math.isclose(native[0]['fid'],result['scores']['official'],abs_tol=1e-7)
            or native[0]['seconds']!=result['median_seconds']['official']
            or any((r['model'],r['protocol'],r['method'])==('flux_dev','confirmation','bf16') for r in points)):
        raise ValueError('Missing, mismatched or duplicated dev FID256 baseline')
    clock=bf.OUT/'latency.json'
    samples=plot.read(clock)['samples']['bf16']
    arm=plot.Arm(bf.OUT/'bf16.npz',result['feature_sha256'],result['scores']['bf16'],
                 dict(samples=samples,median_seconds=result['median_seconds']['bf16']),
                 dict(trajectory='ordinary',reference_sha256=result['reference_sha256'],duration_scope='separate BF16 session'),
                 ['bf16'],'bf16','BF16','bf16')
    points.append(plot.development_row('flux_dev','confirmation',arm,len(rows),[r['id'] for r in rows],
                  plan['manifest'],study['steps'],done,clock,bf.OUT/'protocol.json'))
    diff=result['official_minus_bf16']
    intervals.append(dict(protocol='confirmation',model='flux_dev',candidate='official',baseline='bf16',
        contrast='official_minus_bf16',primary=False,difference=diff['full']['difference'],
        approximate_t95=diff['approximate_t95'],groups=diff['groups'],group_hash=bf.native.row_hash(diff['omitted_indices']),
        source=plot.rel(done),source_sha256=plot.digest(done)))
    return result


def notes(result):
    if result is None:
        return []
    diff=result['official_minus_bf16']
    ci=diff['approximate_t95']
    return [f"FLUX.1-dev BF16 on the independent 256-prompt panel measured {result['scores']['bf16']:.4f} FID "
            f"and {result['median_seconds']['bf16']:.4f} s/image. Official NVFP4 minus BF16 was "
            f"{diff['full']['difference']:+.4f} FID (paired approximate 95% interval {ci[0]:+.4f}, {ci[1]:+.4f}); "
            f"the measured speedup was {result['speedup_over_bf16']:.3f}×. The ordinary FID256 panels share this "
            "one BF16 measurement. Both deployment timings used the same 13 prompts in separate sessions.", ""]
