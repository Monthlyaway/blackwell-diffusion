"""Compare ordinary repeat-mean FID with FID of the mean pass moments on three fixed SANA heads."""
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
from time import sleep

import numpy as np

from atomic_metadata import atomic_write_text
import sana_repeated_fid_math as math
from sana_repeated_fid_register import ARMS,DONOR,OUT,PAIRS,ROOT,TARGET,read,register,sha
import sana_public_velocity_fd_fid as source
import second_order_transport_public as banks

require,freeze=source.require,source.freeze
PASSES=tuple(source.PASSES)
STATS=('mean_fid','moment_fid')


def now():
    return datetime.now(timezone.utc).isoformat()


def chronology():
    """File metadata only. Feature extraction can begin after any complete 400-row generation attempt."""
    state={}
    for root in (DONOR,TARGET):
        folder=root/'confirm'
        row_dirs=list(folder.rglob('rows')) if folder.is_dir() else []
        counts=[len(list(d.glob('*.json'))) for d in row_dirs if d.is_dir()]
        state[root.name]=dict(directory=folder.exists(),largest_attempt=max(counts,default=0),
                              feature_files=len(list(folder.rglob('*.npz'))),
                              completed=any(p.is_file() for p in (folder/'completion.json',root/'confirmation.json',root/'completion.json')))
    return dict(utc=now(),stages=state,demonstrably_before_scoring=all(s['largest_attempt']<400 and not s['feature_files']
                and not s['completed'] for s in state.values()))


def bind():
    reg=register()
    version=OUT/'implementation.json'
    src=[Path(__file__),Path(math.__file__),Path(banks.__file__),Path(source.__file__),Path(__file__).with_name('sana_repeated_fid_pilot.py')]
    code={str(p.resolve().relative_to(ROOT)):sha(p) for p in src}
    if version.is_file():
        old=read(version)
        require(old['protocol_sha256']==sha(OUT/'protocol.json') and old['sources']==code,'Changed registered analysis code')
    else:
        require(not (OUT/'fit.json').exists() and not (OUT/'holdout.json').exists(),'Missing pre-fit implementation')
        freeze(version,dict(protocol_sha256=sha(OUT/'protocol.json'),sources=code,chronology=chronology()))
    return reg


def manifest(reg,stage):
    info=reg['panels'][stage]
    file=ROOT/info['manifest']
    rows=read(file)
    require(len(rows)==len(set(r['id'] for r in rows))==400 and sha(file)==info['manifest_sha256']
            and source.objhash(rows)==info['ordered_rows_sha256'],'Source population changed')
    return rows


def select(scores,arms=ARMS):
    require(set(scores)==set(arms),'Incomplete physical arms')
    for a in arms:
        require(all(np.isfinite(scores[a][k]) for k in STATS),'Nonfinite selector')
    return {k:min(arms,key=lambda a:scores[a][k]) for k in STATS}


def fit(reg):
    rows=manifest(reg,'search')
    gate_file=TARGET/'both_selections.json'
    gate=read(gate_file)
    original=read(TARGET/'selection.json')
    require(gate['static_study']==sha(TARGET/'selection.json') and gate['sibling']==sha(DONOR/'selection.json')
            and original['protocol']==reg['target_protocol']==sha(TARGET/'protocol.json')
            and gate['static_winner']==original['selected'] and original['physical']==reg['physical'][original['selected']],
            'Changed authenticated two-pass search')
    search={}
    reals=[]
    for p in PASSES:
        data,real=banks.search_data(p,rows,np.arange(len(rows)),gate,original)
        search[p]=data
        reals.append(real)
    require(np.array_equal(*reals),'The two real feature matrices differ')
    scores={a:math.score_passes(search[PASSES[0]][a],search[PASSES[1]][a],reals[0]) for a in ARMS}
    for a,v in scores.items():
        expected=[original['fids'][p][a] for p in PASSES]
        require(np.allclose(v['pass_fids'],expected,atol=1e-7,rtol=0)
                and abs(v['mean_fid']-original['fids']['mean'][a])<1e-7,'A failed to reproduce measured image FID')
    picks=select(scores)
    require(picks['mean_fid']==original['selected'],'Original repeated-mean FID picked a different head')
    ex={p:original['sessions'][p] for p in PASSES}
    result=dict(protocol_sha256=sha(OUT/'protocol.json'),implementation_sha256=sha(OUT/'implementation.json'),
                both_selections_sha256=sha(gate_file),source_selection_sha256=sha(TARGET/'selection.json'),
                donor_selection_sha256=sha(DONOR/'selection.json'),panels=ex,processes=original['processes'],
                n_per_pass=len(rows),ids_sha256=source.objhash([r['id'] for r in rows]),physical=reg['physical'],
                scores=scores,selectors=picks,selected_heads={k:reg['physical'][a] for k,a in picks.items()})
    # A canonical, atomically installed receipt, checked within numerical tolerance on later verification.
    path=OUT/'fit.json'
    source.donor.store_result(path,result)
    fit_sha=sha(path)
    stamp=OUT/'fit_chronology.json'
    if not stamp.is_file():
        state=chronology()
        freeze(stamp,dict(fit_sha256=fit_sha,**state,assessment=('prospective' if state['demonstrably_before_scoring']
                    else 'registered analysis; pre-scoring fit timing unverified')))
    require(read(stamp)['fit_sha256']==fit_sha,'Choice changed after timestamp')
    return read(path)


def primary(a,b,fids,terms):
    if a==b:
        return dict(candidate=a,control=b,structural_zero=True,value=0.,se=0.,deleted=[0.]*10,t95=[0.,0.])
    name=a+'_minus_'+b
    sign=1. if name in terms else -1.
    term=terms[name if sign>0 else b+'_minus_'+a]
    delta=sign*term['value']
    require(abs(delta-(fids[a]-fids[b]))<1e-7,'Wrong paired contrast orientation')
    return dict(candidate=a,control=b,structural_zero=False,value=delta,se=term['se'],
                deleted=[sign*x for x in term['deleted']],t95=sorted(sign*x for x in term['t95']))


def compare(decision,fids,terms):
    picks=decision['selectors']
    best=min(ARMS,key=fids.__getitem__)
    margins={}
    for key in STATS:
        edges={}
        for a,b in PAIRS:
            pred=decision['scores'][a][key]-decision['scores'][b][key]
            obs=fids[a]-fids[b]
            edges[a+'_minus_'+b]=dict(predicted=pred,actual=obs,error=pred-obs,absolute_error=abs(pred-obs))
        margins[key]=dict(edges=edges,mae=float(np.mean([v['absolute_error'] for v in edges.values()])))
    return dict(best=best,selectors=picks,choice_fids={k:fids[a] for k,a in picks.items()},
                regret={k:fids[a]-fids[best] for k,a in picks.items()},pairwise_margin_error=margins,
                primary=primary(picks['moment_fid'],picks['mean_fid'],fids,terms))


def holdout(reg):
    decision_path=OUT/'fit.json'
    require(decision_path.is_file() and (OUT/'fit_chronology.json').is_file(),'Freeze both local choices before reading confirmation')
    decision=read(decision_path)
    timing=read(OUT/'fit_chronology.json')
    require(timing['fit_sha256']==sha(decision_path) and decision['protocol_sha256']==sha(OUT/'protocol.json')
            and decision['implementation_sha256']==sha(OUT/'implementation.json')
            and decision['source_selection_sha256']==sha(TARGET/'selection.json')
            and decision['donor_selection_sha256']==sha(DONOR/'selection.json')
            and decision['selected_heads']=={k:reg['physical'][a] for k,a in decision['selectors'].items()},
            'Different frozen choices')
    marker=TARGET/'completion.json'
    require((TARGET/'verified.sha256').read_text().strip()==sha(marker)+'  '+str(marker.relative_to(ROOT)),'Await verified three-arm source')
    end=read(marker)
    report=read(TARGET/'confirmation.json')
    native=read(TARGET/'confirm/completion.json')
    folder=banks.moment_folder('confirm',native)
    ex=read(folder/'execution.json')
    rows=manifest(reg,'confirm')
    require(end['status']=='measured' and end['n']==report['n']==len(rows) and end['confirmation_sha256']==sha(TARGET/'confirmation.json')
            and end['both_selections']==report['both_selections_sha256']==ex['gate']==decision['both_selections_sha256']==sha(TARGET/'both_selections.json')
            and report['holdout_completion_sha256']==sha(TARGET/'confirm/completion.json')
            and report['protocol']==ex['protocol']==reg['target_protocol'] and ex['stage']=='confirm'
            and ex['scorer']==reg['scorer'] and ex['arms']==ARMS and ex['physical']==reg['physical']==report['physical']
            and native['run']==native['ordinary']['run']==sha(folder/'execution.json') and report['features']==native['ordinary']['feature_sha256']
            and ex['cohort']==reg['panels']['confirm'],'Unmatched independent confirmation receipts')
    ix=np.arange(len(rows))
    matrices={a:banks.checked_bank(folder,rows,a,native['ordinary'],reg['scorer'],ix) for a in ['reference',*ARMS]}
    labels=source.study.groups(rows)
    require(source.objhash(labels.tolist())==report['groups_sha256']==reg['panels']['confirm']['groups_sha256'],'Different delete groups')
    stats=source.statistics({'confirm':matrices},labels)
    fids=stats['fids']['confirm']
    terms={k.split('/',1)[1]:v for k,v in stats['contrasts'].items() if k.startswith('confirm/')}
    source.donor.verify_numbers(report['fids'],fids)
    source.donor.verify_numbers(report['contrasts'],terms)
    result=dict(fit_sha256=sha(decision_path),fit_chronology_sha256=sha(OUT/'fit_chronology.json'),
                assessment=timing['assessment'],completion_sha256=sha(marker),verification_sha256=sha(TARGET/'verified.sha256'),
                source_confirmation_sha256=end['confirmation_sha256'],n=len(rows),physical=reg['physical'],
                feature_sha256=report['features'],source_median_seconds=report['seconds'],fids=fids,
                **compare(decision,fids,terms))
    source.donor.store_result(OUT/'holdout.json',result)
    saved=read(OUT/'holdout.json')
    delta=saved['primary']
    lo,hi=delta['t95']
    lines=['# Repeated-pass FID selection on independent SANA generations','',
           f"The two scores were frozen with timing classified as **{saved['assessment']}**. "
           f"On 400 independent prompts, selector B minus A was **{delta['value']:+.4f} FID** "
           f"(paired ten-group 95% interval [{lo:+.4f}, {hi:+.4f}]).",'']
    if delta['structural_zero']:
        lines+=['Both criteria chose the same physical head. Their held-out difference is zero by construction.','']
    lines+=['| Physical head | Search A | Search B | Held-out FID400 | Median s/image |','|---|---:|---:|---:|---:|']
    for arm in ARMS:
        a=decision['scores'][arm]
        lines.append(f"| {arm} | {a['mean_fid']:.4f} | {a['moment_fid']:.4f} | {fids[arm]:.4f} | {report['seconds'][arm]:.4f} |")
    lines+=['','| Selector | Choice | Regret vs measured best | Three-margin MAE |','|---|---|---:|---:|']
    for key in STATS:
        lines.append(f"| {key} | {saved['selectors'][key]} | {saved['regret'][key]:.4f} | {saved['pairwise_margin_error'][key]['mae']:.4f} |")
    lines+=['','The three pairwise margins share arms. Their errors are descriptive. The interval conditions on the measured generation seeds.',
            '','[Frozen choices and Jensen decomposition](fit.json) · [Fit timing](fit_chronology.json) · [All held-out contrasts](holdout.json)','']
    atomic_write_text(OUT/'result.md','\n'.join(lines))
    return saved


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('bind','fit','holdout','watch'))
    action=cli.parse_args().action
    # The optional observer only polls for immutable upstream markers and exits after the independent evaluation.
    while True:
        with (OUT/'.analysis.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            reg=bind()
            if action=='bind':
                break
            if action=='fit' or (action=='watch' and not (OUT/'fit_chronology.json').is_file() and (TARGET/'both_selections.json').is_file()):
                fit(reg)
            if action=='holdout' or (action=='watch' and (TARGET/'verified.sha256').is_file()):
                holdout(reg)
                break
        if action!='watch':
            break
        sleep(30)


if __name__=='__main__':
    main()
