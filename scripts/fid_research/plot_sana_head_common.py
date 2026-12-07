"""Put the promoted SANA head on the common reference with its separately timed stock donor."""
import json

import numpy as np

from pixart_kv_final5000 import gaussian_scores
from pixart_last_step_paired2000 import groups,objhash
from plot_sana_fused_final import FOLDERS,PUBLIC,interval,verified
from plot_sana_head_final import PANEL


def linked_arms(rows):
    """The incumbent and the re-timed stock must point to the same released image bank."""
    subset=[r for r in rows if (r['model'],r['protocol'])==('sana',PANEL)]
    if not subset:
        return {}
    head={r['method']:r for r in subset}
    release=[r for r in rows if (r['model'],r['protocol'],r['method'])==('sana',PUBLIC,'stock')]
    if len(head)!=len(subset) or len(head)!=2 or 'stock' not in head or len(release)!=1 or len(set(head)&{'static','late'})!=1:
        raise ValueError('Missing promoted SANA head or its released stock donor')
    source,=release
    stock=head['stock']
    terms=('count','steps','resolution','ids_sha256','quality_manifest_sha256')
    clock=('timing_source','timing_sha256')
    score=('score_source','score_sha256')
    def signature(row,keys):
        return tuple(row[k] for k in keys)
    released=json.loads(source['parameters_json'])
    retimed=json.loads(stock['parameters_json'])
    if (signature(source,(*terms,'feature_path','feature_sha256'))!=signature(stock,(*terms,'feature_path','feature_sha256')) or
            any(source[k]==stock[k] for k in (*clock,*score)) or
            any(signature(v,(*terms,*clock,*score))!=signature(stock,(*terms,*clock,*score)) for v in head.values()) or
            len({json.loads(v['parameters_json'])['reference_array_sha256'] for v in [source,*head.values()]})!=1 or
            (retimed['generation_run'],retimed['physical'])!=(released['run'],released['physical']) or
            any((v['count'],v['steps'],v['resolution'],v['calls'])!=(5000,20,1024,10) for v in head.values())):
        raise ValueError('Promoted SANA comparison has a different donor bank, reference, cohort or clock')
    return head


def published_rows(plot,rows):
    root=plot.RESULTS/'sana/public_velocity_final5000_v1'
    if not (root/'verified.sha256').is_file():
        plot.require(not any(r['protocol']==PANEL for r in rows),'Unverified SANA head points on the common final chart')
        return
    verified(plot,root)
    donor=root.parent/FOLDERS[PUBLIC]
    donor_sha=verified(plot,donor)
    end=plot.read(root/'completion.json')
    score_path=root/'confirmation.json'
    score=plot.read(score_path)
    clock=root/score['paired_timing']['clock']
    plan=plot.read(root/'protocol.json')
    selected=end['selected']
    head=linked_arms(rows)
    plot.require(set(head)=={'stock',selected} and end['status']=='measured' and end['n']==score['n']==5000 and
                 end['stock_completion_sha256']==score['stock_donor']['stock_completion_sha256']==donor_sha and
                 end['confirmation_sha256']==plot.digest(score_path) and selected==score['selected'] and
                 clock.resolve().is_relative_to((root/'timing').resolve()) and score['timing_sha256']==plot.digest(root/'timing.json')
                 and score['paired_timing']==plot.read(root/'timing.json') and end['latency_sha256']==plot.digest(clock),
                 'Missing verified promoted head or its original-wheel stock clock')
    for a,r in head.items():
        origin=donor if a=='stock' else root
        feature_sha=score['stock_donor']['feature_sha256']['stock'] if a=='stock' else score['ordinary']['feature_sha256'][a]
        fid=score['statistics']['scores'][a]['fid']
        _,bounds=interval(fid,[item[a]['fid'] for item in score['statistics']['deleted']])
        plot.require(r['feature_sha256']==feature_sha and r['feature_path']==plot.rel(origin/'ordinary/features'/(a+'.npz'))
                     and r['score_source']==plot.rel(score_path) and r['score_sha256']==end['confirmation_sha256']
                     and r['timing_source']==plot.rel(clock) and r['timing_sha256']==end['latency_sha256']
                     and r['quality_manifest_sha256']==plan['panel']['manifest_sha256'] and r['seconds']==score['median_seconds'][a]
                     and abs(r['fid']-fid)<1e-5 and np.allclose([r['fid_t95_lo'],r['fid_t95_hi']],bounds,rtol=0,atol=1e-7),
                     'Head row differs from its sealed donor, candidate, common manifest or timing evidence')


def common_stats(plot,metrics,rows,paired,cohort,canonical,canonical_sha,bank):
    """Return intervals on the displayed reference, including both absolute arm intervals."""
    head=linked_arms(rows)
    matches=[d for d in paired if (d['model'],d['protocol'])==('sana',PANEL)]
    if not head:
        plot.require(not matches,'Paired head result without a verified common population')
        return None
    selected,=set(head)-{'stock'}
    stock=head['stock']
    labels=groups(cohort)
    group_sha=objhash(labels.tolist())
    plot.require(len(matches)==1 and matches[0]['primary'] and
                 (matches[0]['candidate'],matches[0]['baseline'],matches[0]['group_hash'],matches[0]['groups'])==
                 (selected,'stock',group_sha,10) and matches[0]['source_sha256']==stock['score_sha256'],
                 'Missing source-matched common head comparison')
    pair=matches[0]
    delta=head[selected]['fid']-stock['fid']
    same=json.loads(stock['parameters_json'])['reference_array_sha256']==canonical_sha
    if same:
        plot.require(abs(delta-pair['difference'])<1e-5,'Common head delta differs on identical real features')
        absolute={a:[r['fid_t95_lo'],r['fid_t95_hi']] for a,r in head.items()}
        bounds=pair['approximate_t95']
        se=pair['se']
    else:
        key='/'.join(['sana-velocity-head-canonical-deletes-v1',canonical_sha,group_sha,stock['feature_sha256'],head[selected]['feature_sha256']])
        if key not in metrics.values:
            ids=[r['id'] for r in cohort]
            banks={a:bank(plot,r['feature_path'],r['feature_sha256'],ids)[1] for a,r in head.items()}
            metrics.values[key]=[{a:v['fid'] for a,v in gaussian_scores(banks,canonical,labels!=i).items()} for i in range(10)]
        deletes=metrics.values[key]
        absolute={a:interval(r['fid'],[s[a] for s in deletes])[1] for a,r in head.items()}
        se,bounds=interval(delta,[s[selected]-s['stock'] for s in deletes])
    return dict(absolute=absolute,paired=dict(pair,difference=delta,se=se,approximate_t95=bounds,
                reference='same_array' if same else 'common_array_recomputed'))
