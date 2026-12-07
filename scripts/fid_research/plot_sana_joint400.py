"""Read the matched SANA objective/scope study and its single five-way ordinary timing."""
import sana_joint400 as joint

PANEL='sana_joint400'
TITLE='SANA · local reconstruction and image FID choices with BF16 controls'
DISPLAY={'bf16':('BF16','bf16'),'bf16_text_kv':('BF16 text K/V','other'),'baseline':('SVD32','svd'),
         'local_mse':('Local MSE choice','stable'),'image_fid':('Image FID choice','gain')}


def collect(plot,points,intervals,pending):
    root=joint.OUT
    done=root/'completion.json'
    if not done.exists():
        pending.append(dict(model='sana',study=root.name,missing=[plot.rel(done)]))
        return
    end=plot.read(done)
    score, time, select=(root/name for name in ('confirmation.json','latency.json','selection.json'))
    manifest=joint.scope.PARENT/'confirm400.json'
    rows=plot.read(manifest)
    report,sel,ex=plot.read(score),plot.read(select),plot.read(root/'execution.json')
    if (len(rows)!=400 or end!={'status':'measured','n':400,'run':plot.digest(root/'execution.json'),'selection_sha256':plot.digest(select),
             'latency_sha256':plot.digest(time),'confirmation_sha256':plot.digest(score)} or
            report['latency_sha256']!=end['latency_sha256'] or report['selection_sha256']!=end['selection_sha256'] or
            report['run']!=end['run'] or report['manifest_sha256']!=sel['manifest_sha256'] or sel['manifest_sha256']!=plot.digest(manifest)
            or sel['ordered_rows_sha256']!=joint.parent.objhash(rows) or ex['physical']!=sel['physical']
            or report['coverage']!=sel['coverage'] or ex['arms']!=sel['arms']
            or report['donor_receipts']!={p.name:plot.digest(p/'completion.json') for p in (joint.scope.OUT,joint.objective.OUT)}):
        raise ValueError('Different SANA joint score, timing, cohort or donor bytes')
    clock=joint.check_timing(rows,sel)
    if report['median_seconds']!=clock['median_seconds']:
        raise ValueError('All SANA points must use the same interleaved timing')
    local=plot.read(joint.objective.OUT/'confirmation.json')
    scope=plot.read(joint.scope.OUT/'confirmation.json')
    for a in sel['arms']:
        cov=sel['coverage'][a]
        roles=[k for k,v in sel['roles'].items() if v==a]
        proof=report['sources'][a]
        if a in joint.scope.NEW:
            key=scope['roles'][a]
            src,physical,fid=scope['sources'][key],scope['physical'][key],scope['scores'][key]['fid']
        else:
            key=joint.DONORS[a]
            src,physical,fid=local['features'][key],local['physical'][key],local['scores'][key]['fid']
        speed=clock['median_seconds']['bf16']/clock['median_seconds'][a]
        if (proof!=src or physical!=sel['physical'][a] or abs(report['scores'][a]['fid']-fid)>1e-7
                or proof['sha256']!=plot.digest(plot.ROOT/proof['feature']) or speed!=report['speedup_vs_bf16'][a]):
            raise ValueError('SANA plotted feature, speed or physical identity differs')
        label,style=DISPLAY[a]
        arm=plot.Arm(plot.ROOT/proof['feature'],proof['sha256'],fid,
                     dict(median_seconds=clock['median_seconds'][a],samples=clock['samples'][a]),
                     dict(gains=sel['gains'].get(a),physical=physical,native_projections=cov['native'],total_projections=cov['total']),
                     roles,a,label,style)
        row=plot.development_row('sana',PANEL,arm,len(rows),[r['id'] for r in rows],sel['manifest_sha256'],20,score,time,select)
        points.append(dict(row,feature_path=proof['feature'],feature_sha256=proof['sha256'],
                           native_projection_count=cov['native'],total_projection_count=cov['total'],speedup_vs_bf16=speed))
    for key,c in report['contrasts'].items():
        intervals.append(dict(model='sana',protocol=PANEL,contrast=key,candidate=c['candidate'],baseline=c['control'],
             primary=c['candidate']==sel['roles']['image_fid'] and c['control']==sel['roles']['local_mse'],
             difference=c['delta'],approximate_t95=c['approximate_t95'],groups=10,
             group_hash=report['group_assignments_sha256'],source=plot.rel(score),source_sha256=end['confirmation_sha256']))
