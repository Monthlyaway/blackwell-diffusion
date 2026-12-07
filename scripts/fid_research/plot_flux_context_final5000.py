"""Read the ordinary four-step T5 confirmation and express its effects on the canonical final reference."""
import csv
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import t

import flux_schnell_context_final5000 as final
from plot_flux_context2000 import DISPLAY
from verify_deployment_table import lookup, verify

PANEL = 'flux_schnell_context5000'
TITLE = 'FLUX.1-schnell · online T5-conditioned gain on the common final 5,000'
CLOSED = ['protocol.json','implementation.json','decision.json','completion.json','README.md']
MEASURED = ['protocol.json','implementation.json','decision.json','source_route.json','execution.json','routes.json',
            'generation.json','latency.json','extraction.json','confirmation.json','completion.json','deployment_sources.csv','README.md']


def verified_gate(root):
    final.terminal.verify_values(final.read(root/'decision.json'),final.checked_2000())


def verified_quality():
    # A plot may verify existing archives, including resumed generations, without publishing
    # any producer receipt. FID matrix products may differ in their last digits across BLAS runs.
    def check_numeric(path,data):
        final.terminal.verify_values(final.read(path),data)
    with ExitStack() as stack:
        stack.enter_context(patch.object(final.fit,'save',final.unified.frozen))
        stack.enter_context(patch.object(final.native.native,'sealed',final.unified.frozen))
        stack.enter_context(patch.object(final,'store_result',check_numeric))
        rows,timed,spec = final.register()
        final.require(all(Path(r['reference_image']).is_file() for r in rows),'Missing final JPEGs')
        banks,route,sample = final.quality(rows,timed,spec,verify=True)
        return rows,route,sample,final.unified.array_hash(banks['reference'])


def check_pair(stats, control):
    a = 'adaptive'
    value = stats['paired'][a+'_minus_'+control]
    delta = stats['scores'][a]['fid']-stats['scores'][control]['fid']
    draws = [r[a]['fid']-r[control]['fid'] for r in stats['deleted_scores']]
    se = float(3*np.std(draws))
    radius = float(t.ppf(.975,9)*se)
    if (value['candidate']!=a or value['control']!=control or len(draws)!=10 or
            not np.allclose(draws,value['delete_group_deltas'],atol=1e-7,rtol=0) or
            not np.allclose([delta,se,delta-radius,delta+radius],
                            [value['delta'],value['se'],*value['approximate_t95']],atol=1e-7,rtol=0)):
        raise ValueError('Mismatched paired image FIDs and reference deletions')
    return value


def collect(plot,points,intervals,pending,rejected):
    root = plot.RESULTS/'flux/context_gain_final5000_v1'
    marker = root/'verified.sha256'
    parent = plot.RESULTS/'flux/context_gain_confirm2000_v1/verified.sha256'
    if not marker.is_file():
        missing = [plot.rel(p) for p in (parent,root/'decision.json',marker) if not p.is_file()]
        pending.append(dict(model='flux',study=root.name,missing=missing))
        return
    plot.require(parent.is_file(),'T5 final appeared before the independent ordinary FID2000 verification')
    done = plot.read(root/'completion.json')
    keys = CLOSED if done['status']=='closed' else MEASURED
    plot.require(marker.read_text()==''.join(plot.digest(root/k)+'  '+k+'\n' for k in keys),'Changed T5 final seal')
    choose = root/'decision.json'
    decision = plot.read(choose)
    verified_gate(root)
    audit = dict(status=done['status'],n=done['n'],source=plot.rel(marker),sha256=plot.digest(marker),
                 decision=plot.rel(choose),decision_sha256=plot.digest(choose),parent_fid2000=decision['fid2000'])
    plot.require(done['decision']==audit['decision_sha256'] and decision['parent_seal']==plot.digest(parent),
                 'Different qualification receipts for the final T5 deployment')
    if not decision['advance_final5000']:
        plot.require(done['status']=='closed' and done['n']==done['new_quality_images']==done['new_timing_calls']==0
                     and not any((root/p).exists() for p in ('ordinary','execution.json','confirmation.json','deployment_sources.csv')),
                     'Final images or measurements at a closed T5 gate')
        rejected.append(dict(model='flux',study=root.name,**audit))
        return audit
    rows,route,sample,reference_array = verified_quality()
    ids = [r['id'] for r in rows]
    manifest = plot.RESULTS/'fid_protocol/final5000.json'
    report_path = root/'confirmation.json'
    outcome = plot.read(report_path)
    stats = outcome['statistics']
    groups = final.terminal.objhash(final.terminal.groups(rows).tolist())
    sources = outcome['sources']
    fresh = route['fresh']
    plot.require(done['status']=='measured' and done['n']==sample['n']==outcome['n']==len(ids)==len(set(ids))==5000
                 and len(set(fresh))==len(fresh) and set(fresh) in ({'adaptive'},{'challenger','adaptive'})
                 and sample['sources']==sources and set(sources)==set(DISPLAY)|{'reference'}
                 and outcome['run']==sample['run']==plot.digest(root/'execution.json')
                 and outcome['decision']==audit['decision_sha256'] and outcome['groups']==groups
                 and outcome['high_gain_count']==sample['high_gain_count'] and 0<=sample['high_gain_count']<=len(ids)
                 and done['new_quality_images']==outcome['new_native_images']==5000*len(fresh)
                 and done['new_timing_calls']==39 and outcome['new_timed_calls']==30 and outcome['new_warmup_calls']==9
                 and outcome['extraction']==plot.digest(root/'extraction.json') and outcome['manifest']==plot.digest(manifest)
                 and done['confirmation']==plot.digest(report_path) and done['deployment_sources']==plot.digest(root/'deployment_sources.csv')
                 and outcome['latency']==plot.digest(root/'latency.json') and set(stats['scores'])==set(DISPLAY)
                 and set(stats['paired'])=={'adaptive_minus_'+a for a in final.prior.STATIC},
                 'Final T5 quality, choices or clock does not match its native source')
    with (root/'deployment_sources.csv').open(newline='') as stream:
        table = list(csv.DictReader(stream))
    plot.require(len(table)==4 and {r['method'] for r in table}==set(DISPLAY),'Expected all four native deployments')
    common = plot.read(plot.RESULTS/'flux/unified_native_final5000_v1/completion.json')['roles']['official']
    measured = []
    for row in table:
        arm = row['method']
        gen,real = sources[arm],sources['reference']
        key = 'raw/'+common['timing_arm']+'/samples' if arm=='official' else 'samples/'+arm
        clock = plot.ROOT/common['timing_source'] if arm=='official' else root/'latency.json'
        plot.require((row['model'],row['protocol'],row['count'],row['steps'],row['resolution'],row['calls'])
                     ==('flux',PANEL,'5000','4','1024','10') and row['manifest']==plot.rel(manifest)
                     and row['generated']==gen['path'] and row['generated_sha256']==gen['sha256']
                     and row['reference']==real['path'] and row['reference_sha256']==real['sha256']
                     and row['score_source']==plot.rel(report_path) and row['fid_key']=='statistics/scores/'+arm+'/fid'
                     and row['timing_source']==plot.rel(clock) and row['samples_key']==key
                     and (arm!='official' or row['timing_sha256']==common['timing_sha256']),
                     'T5 deployment index does not bind the indicated physical features or timing arm')
        fid,seconds = verify(row)
        params = dict(checkpoint='official' if arm=='official' else 'custom SVD32',native_fused_groups=304,
                      online_policy=arm=='adaptive',quality_source='fresh' if arm in fresh else 'inherited',
                      reference_array_sha256=reference_array,high_gain_count=sample['high_gain_count'] if arm=='adaptive' else None,
                      source_reference=real['path'],source_reference_sha256=real['sha256'],samples_key=key,
                      deployment_index=plot.rel(root/'deployment_sources.csv'),deployment_index_sha256=done['deployment_sources'])
        samples = lookup(plot.read(clock),key)
        label,style = DISPLAY[arm]
        model = plot.Arm(plot.ROOT/gen['path'],gen['sha256'],fid,dict(samples=samples,median_seconds=seconds),
                         params,[arm],arm,label,style)
        measured.append(plot.development_row('flux',PANEL,model,5000,ids,outcome['manifest'],4,report_path,clock,choose))
    pairs = []
    for arm in final.prior.STATIC:
        p = check_pair(stats,arm)
        pairs.append(dict(model='flux',protocol=PANEL,contrast='adaptive_minus_'+arm,candidate='adaptive',baseline=arm,
                          primary=arm=='challenger',difference=p['delta'],approximate_t95=p['approximate_t95'],groups=10,
                          group_hash=groups,source=plot.rel(report_path),source_sha256=done['confirmation']))
    points.extend(measured)
    intervals.extend(pairs)
    return dict(audit,high_gain_count=sample['high_gain_count'],fresh=fresh,sources=sources)


def common_contrasts(plot,metrics,rows,paired,cohort,reference,canonical_sha,read_bank):
    controls = final.prior.STATIC
    arms = {r['method']:r for r in rows}
    source = [d for d in paired if d['model']=='flux' and d['protocol']==PANEL]
    plot.require(len(arms)==len(rows)==4 and set(arms)==set(DISPLAY) and len(source)==len(controls)
                 and {d['baseline'] for d in source}==set(controls)
                 and all(d['candidate']=='adaptive' and d['source_sha256']==arms['adaptive']['score_sha256'] for d in source),
                 'Incomplete canonical T5 ordinary endpoints or contrasts')
    src = {json.loads(r['parameters_json'])['reference_array_sha256'] for r in rows}
    plot.require(len(src)==1,'T5 points use different original references')
    if src=={canonical_sha}:
        result = [dict(d,reference='same_array') for d in source]
    else:
        labels = final.terminal.groups(cohort)
        key = '/'.join(('schnell-context-final-paired',canonical_sha,final.terminal.objhash(labels.tolist()),
                        *(arms[a]['feature_sha256'] for a in final.ARMS)))
        if key not in metrics.values:
            ids = [r['id'] for r in cohort]
            banks = {a:read_bank(plot,r['feature_path'],r['feature_sha256'],ids)[1] for a,r in arms.items()}
            metrics.values[key] = final.estimates(banks,reference,labels)['paired']
        result = []
        for d in source:
            new = metrics.values[key][d['contrast']]
            result.append(dict(d,difference=new['delta'],approximate_t95=new['approximate_t95'],reference='common_array_recomputed'))
    plot.require(all(abs(d['difference']-(arms['adaptive']['fid']-arms[d['baseline']]['fid']))<1e-6 for d in result),
                 'Canonical T5 paired differences disagree with canonical absolute FIDs')
    return result
