"""Common MJHQ5000 comparison of released SANA and the same-backend zero/half self-attention biases."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
from scipy.stats import t

import sana_exact_bias_fid as exact
import sana_public_bias_final5000 as public
from pixart_kv_final5000 import gaussian_scores
from sana_depth_confirm import verify_numbers

ROOT,stock,study=exact.ROOT,exact.stock,exact.study
require,read,freeze,digest=exact.require,exact.read,exact.freeze,exact.digest
OUT=exact.OUT.parent/'exact_bias_final5000_v1'
ARMS=['zero','half']
# The measured FID400 completion is the only admitted development source.
DEV='b3794d49244096a178d85caccda6b078d095de2319f5509d2e0d999a5d71ba6f'


def verified(folder,marker):
    path=folder/'completion.json'
    require((folder/marker).read_text().split()==[digest(path),str(path.relative_to(ROOT))], 'Different verified completion')
    return digest(path)


def prepare():
    # Final measurements are opened only after this protocol is written.
    future=OUT/'protocol.json'
    if not future.is_file():
        require(not any(p.exists() for p in (OUT/'execution.json',OUT/'confirmation.json',public.OUT/'confirmation.json')),
                'Register the comparison before either final measurement is published')
    rows,_,_,common=public.prepare()
    _,_,banks,_,design=exact.prepare()
    bound=exact.bind(design)
    hd=verified(exact.OUT,'completion.verified.sha256')
    end,dev,choice=[read(exact.OUT/n) for n in ('completion.json','confirmation.json','selection.json')]
    require(hd==DEV and end['n']==dev['n']==400 and end['status']=='measured' and end['selected']==dev['selected']==choice['selected']=='half'
            and end['selection_sha256']==dev['selection_sha256']==digest(exact.OUT/'selection.json')
            and end['confirmation_sha256']==digest(exact.OUT/'confirmation.json')
            and end['binding_sha256']==dev['binding_sha256']==choice['binding_sha256']==digest(exact.OUT/'binding.json')
            and dev['physical']=={a:bound['physical'][a] for a in ARMS} and choice['physical']==bound['physical']['half']
            and choice['gain']==.5 and not dev['zero_and_selected_same'] and
            choice['checkpoint_sha256']==digest(exact.OUT/'selected_biases.safetensors')
            and end['rebuilt_latency_sha256']==dev['rebuilt_timing']['sha256']==digest(exact.OUT/'confirm400/latency.json'),
            'Wrong development decision or physical bias')
    banks['half']=exact.export(exact.OUT/'selected_biases.safetensors',banks['half'],replay=True)
    decision=read(public.OUT/'decision.json')
    require(decision['arms']==['stock'] and not decision['advance'] and decision['physical']=={'stock':design['stock_physical']}
            and decision['protocol_sha256']==digest(public.OUT/'protocol.json') and common['scorer']==design['scorer']
            and common['n']==len(rows)==5000 and common['reference_sha256']==read(public.COMMON/'reference_inputs.json')['ordered_jpeg_sha256'],
            'Different common reference panel, release identity or source scorer')
    plan=dict(n=5000,model='SANA-1.6B',arms=ARMS,external='released',physical=dict(released=design['stock_physical'],**dev['physical']),
          selected_biases_sha256=choice['checkpoint_sha256'],development_completed_sha256=hd,selection_sha256=end['selection_sha256'],
          development_result_sha256=end['confirmation_sha256'],design_sha256=digest(exact.OUT/'design.json'),
          binding_sha256=digest(exact.OUT/'binding.json'),build_sha256=bound['build_sha256'],extension_sha256=bound['extension_sha256'],
          wrapper_sha256=bound['transformer_sha256'],stock_protocol_sha256=digest(public.OUT/'protocol.json'),
          stock_decision_sha256=digest(public.OUT/'decision.json'),source_sha256={p.name:digest(p) for p in (
          Path(__file__),Path(exact.__file__),Path(public.__file__),Path(__file__).with_name('pixart_kv_final5000.py'))},
          settings=design['settings'],scorer=design['scorer'],common_protocol_sha256=common['common_protocol_sha256'],
          manifest_sha256=common['manifest_sha256'],ordered_rows_sha256=common['ordered_rows_sha256'],reference_sha256=common['reference_sha256'],
          group_assignments_sha256=common['group_assignments_sha256'],gen_tf32=design['gen_tf32'],gpu=common['gpu'],
          decision='After the FID400 development result, freeze zero and the selected half gain for common FID5000. Reuse a separately measured release; final scores never choose any gain.',
          primary='Half minus zero on the same rebuilt backend. Secondary half minus released, plus zero minus released to quantify backend change. Ten paired balanced delete groups and t(9) intervals.',
          timing='One interleaved synchronized 3+10 session per rebuilt arm. The original wheel uses its own measured stock clock.',
          new_images=10000,reused_images=5000)
    freeze(future,plan)
    return rows,{a:banks[a] for a in ARMS},plan


def released(rows,plan):
    hd=verified(public.OUT,'verified.sha256')
    root=public.OUT
    end,score,ex=[read(root/n) for n in ('completion.json','confirmation.json','execution.json')]
    run=digest(root/'execution.json')
    require(end['confirmation_sha256']==digest(root/'confirmation.json') and end['n']==score['n']==len(rows)==5000
            and end['status']=='measured' and end['unique_arms']==1 and score['run']==end['run']==run
            and ex['protocol_sha256']==plan['stock_protocol_sha256'] and score['decision_sha256']==ex['decision_sha256']==plan['stock_decision_sha256']
            and score['arms']==ex['arms']==['stock'] and score['physical']==ex['physical']=={'stock':plan['physical']['released']}
            and score['latency_sha256']==end['latency_sha256']==digest(root/'latency.json')
            and ex['references_sha256']==plan['reference_sha256'] and ex['gpu']==plan['gpu'],'Mismatched measured external stock donor')
    banks,rep=study.measure(root/'ordinary',rows,['stock'],run,plan['scorer'])
    require(rep['feature_sha256']==score['feature_sha256'] and rep['order_sha256']==score['order_sha256']
            and rep['ordered_receipts_sha256']==score['rows_sha256']
            and abs(rep['scores']['stock']['fid']-score['statistics']['scores']['stock']['fid'])<1e-5,
            'Unmatched stock feature bank, ordering, PNGs or FID')
    times=study.benchmark(root,None,rows,['stock'],run)
    require(times==score['median_seconds'],'Changed original wheel timing')
    return banks['stock'],banks['reference'],dict(stock_completion_sha256=hd,run=run,embeddings_sha256=ex['embeddings_sha256'],
           feature_sha256=score['feature_sha256'],score=score['statistics']['scores']['stock'],seconds=times['stock'],
           clock=str((root/'latency.json').relative_to(ROOT)),latency_sha256=end['latency_sha256'])


def statistics(banks,real,labels):
    require(set(banks)=={'half','zero','released'} and set(labels)==set(range(10)) and
            all(len(x)==len(labels)==len(real) and x.shape==real.shape and np.isfinite(x).all() for x in banks.values())
            and len(set(np.bincount(labels).tolist()))==1,'Incomplete common cohorts or delete groups')
    scores=gaussian_scores(banks,real,slice(None))
    omitted=[gaussian_scores(banks,real,labels!=i) for i in range(10)]
    contrasts={}
    for a,b in [('half','zero'),('half','released'),('zero','released')]:
        value=scores[a]['fid']-scores[b]['fid']
        d=np.array([v[a]['fid']-v[b]['fid'] for v in omitted])
        se=float(3*np.std(d)); margin=float(t.ppf(.975,9))*se
        contrasts[a+'_minus_'+b]=dict(delta=value,deleted=d.tolist(),se=se,approximate_t95=[value-margin,value+margin])
    return dict(scores=scores,deleted_scores=omitted,contrasts=contrasts)


def execute(stage):
    rows,banks,plan=prepare()
    if stage=='prepare':
        return
    original,real,donor=released(rows,plan)
    path,end=OUT/'confirmation.json',OUT/'completion.json'
    replay=stage=='verify' or path.is_file()
    require(stage!='verify' or path.is_file() and end.is_file(),'Missing FID5000 completion')
    binding=dict(gpu=plan['gpu'],references_sha256=plan['reference_sha256'],embeddings_sha256=exact.masked.embedding_hash(rows))
    require(binding['embeddings_sha256']==donor['embeddings_sha256'],'Cross-engine prompt embeddings differ')
    require(not replay or (OUT/'execution.json').is_file(),'Missing frozen ordinary execution')
    freeze(OUT/'execution.json',dict(protocol_sha256=digest(OUT/'protocol.json'),donor_completion_sha256=donor['stock_completion_sha256'],
           arms=ARMS,physical={a:plan['physical'][a] for a in ARMS},**binding))
    live=None
    if not replay:
        stock.joint.shared.device_binding('exact public FID5000',rows,binding)
        live=exact.Deployment(banks)
    run=digest(OUT/'execution.json')
    features,rep=study.measure(OUT/'ordinary',rows,ARMS,run,plan['scorer'],live)
    require(np.array_equal(real,features.pop('reference')),'Different realized reference features across engines')
    require(not replay or (OUT/'latency.json').exists(),'Missing rebuilt clock')
    times=study.benchmark(OUT,live,rows,ARMS,run)
    labels=study.groups(rows)
    require(study.objhash(labels.tolist())==plan['group_assignments_sha256'],'Different paired deletes')
    stats=statistics(dict(released=original,**features),real,labels)
    require(all(abs(stats['scores'][a]['fid']-rep['scores'][a]['fid'])<1e-5 for a in ARMS),
            'Projected FID disagrees with sample-space FID')
    verify_numbers(stats['scores']['released'],donor['score'])
    result=dict(n=5000,run=run,physical=plan['physical'],manifest_sha256=plan['manifest_sha256'],external=donor,
          rebuilt_timing=dict(seconds=times,clock=str((OUT/'latency.json').relative_to(ROOT)),sha256=digest(OUT/'latency.json')),
          ordinary=rep,new_images=plan['new_images'],groups_sha256=plan['group_assignments_sha256'],statistics=stats)
    if replay:
        archived=read(path)
        verify_numbers(stats,archived['statistics'])
        require(exact.masked.same_report(rep,archived['ordinary']),'Changed rebuilt ordinary FID5000 banks')
        result.update(statistics=archived['statistics'],ordinary=archived['ordinary'])
    freeze(path,result)
    freeze(end,dict(status='measured',n=5000,run=run,confirmation_sha256=digest(path),
                    latency_sha256=result['rebuilt_timing']['sha256'],stock_completion_sha256=donor['stock_completion_sha256']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','run','verify'))
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(cli.parse_args().stage)
