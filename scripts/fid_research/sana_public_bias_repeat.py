"""Repeat the frozen public SANA early bias overlay versus stock on identical FID80 prompts and seeds."""
import argparse
from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from atomic_metadata import atomic_write_text
from pixart_fid_kid_panel400 import orders
from sana_depth_confirm import verify_numbers
from sana_null_value_factorial import balanced
from sana_null_value_repeat import TracedDeployment, confidence
import sana_public_bias_fid as fold

stock, study = fold.stock, fold.study
ROOT, OUT = fold.ROOT, fold.OUT/'repeat80'
read, digest, freeze, require = fold.read, fold.digest, stock.freeze, fold.require
ARMS = ['stock','early']


def wheel():
    import nunchaku._C as binary
    import nunchaku.models.transformers.transformer_sana as wrapper
    installed = distribution('nunchaku')
    require(installed.version=='1.0.2+torch2.7','Unmatched installed wheel version')
    wheel_hashes=read(stock.OUT/'execution.json')['wheel_files']
    loaded = {}
    for module in (binary,wrapper):
        path = Path(module.__file__).resolve()
        matches=[k for k,v in wheel_hashes.items() if Path(installed.locate_file(k)).resolve()==path and digest(path)==v]
        require(len(matches)==1, 'Loaded SANA modules must resolve to the original installed wheel')
        loaded[matches[0]]=wheel_hashes[matches[0]]
    return loaded


def authenticated_marker(folder, item, marker):
    path=folder/item
    require((folder/marker).read_text().strip().split()==[digest(path),str(path.relative_to(ROOT))], 'Wrong source verification marker')
    return digest(path)


def register():
    rows,_,overlay,spec,real=fold.register()
    selection=read(fold.OUT/'selection.json')
    source=authenticated_marker(fold.OUT,'selection.json','search_verified.sha256')
    confirm=authenticated_marker(fold.OUT,'completion.json','verified.sha256')
    require(selection['selected']=='early' and selection['configuration']=={'alpha':1.,'blocks':list(range(10))}
            and selection['protocol_sha256']==digest(fold.OUT/'protocol.json')
            and selection['physical']==spec['physical']['early']
            and selection['packed_biases_sha256']==digest(fold.OUT/'selected_biases.safetensors'), 'Physical FID80 winner changed')
    olddir=fold.OUT/'search80'
    old_run=digest(olddir/'execution.json')
    ex=read(olddir/'execution.json')
    require(ex['physical']==spec['physical'] and ex['arms']==list(fold.ARMS) and ex['scorer']==spec['scorer']
            and all(ex[k]==v for k,v in spec['binding']['search'].items()) and ex['ordered_rows_sha256']==study.objhash(rows),
            'Search provenance differs')
    first,old=study.measure(olddir,rows,list(fold.ARMS),old_run,spec['scorer'])
    require(fold.masked.same_report(selection['ordinary'],old) and np.array_equal(first['reference'],real),
            'Original ordinary features, arm order or score changed')
    order=orders(rows,ARMS,'masked-kv/'+OUT.name)
    oldorder=orders(rows,list(fold.ARMS),'masked-kv/'+olddir.name)
    require(old['order_sha256']==study.objhash(oldorder),'Wrong initial four-way arm order')
    changed=sum([a for a in oldorder[key] if a in ARMS]!=seq for key,seq in order.items())
    labels=balanced(rows,count=8)
    require(len(rows)==80 and 0<changed<80 and all(sorted(Counter(r['category'] for r,g in zip(rows,labels,strict=True)
            if g==i).values())==[1]*10 for i in range(8)), 'Expected a new arm order and eight category-balanced deletes')
    prior_confirm=read(fold.OUT/'confirmation.json')
    require(read(fold.OUT/'completion.json')['confirmation_sha256']==digest(fold.OUT/'confirmation.json') and
            prior_confirm['selected']=='early','Unmatched prior FID400 interpretation')
    plan=dict(model='SANA-1.6B',n=80,arms=ARMS,new_ordinary_images=160, physical={a:spec['physical'][a] for a in ARMS},
              original_wheel=wheel(), settings=spec['settings'],gen_tf32=spec['gen_tf32'],scorer=spec['scorer'],
              binding=spec['binding']['search'], source_selection_sha256=source, source_completion_sha256=confirm,
              source_run=old_run, source_ordinary=old, source_export_sha256=selection['packed_biases_sha256'],
              source_fid400_delta=prior_confirm['selected_minus_stock']['full']['delta']['fid'],
              manifest_sha256=spec['search_manifest_sha256'], ordered_rows_sha256=study.objhash(rows),
              first_order_sha256=old['order_sha256'], repeat_order=order, changed_pair_orders=changed,
              delete_group_by_id={r['id']:int(g) for r,g in zip(rows,labels,strict=True)},
              code={p.name:digest(p) for p in (Path(__file__),Path(fold.__file__),Path(__file__).with_name('sana_null_value_repeat.py'),
                                                Path(__file__).with_name('sana_null_value_factorial.py'))},
              objective='Repeatability of the published FID80 result conditioned on the original four-arm selection. '
                        'Load a fresh original-wheel pipeline and identical physical stock/early weights. Keep prompts and diffusion seeds fixed. '
                        'The original session interleaved four arms; the repeat alternates two arms in new category-balanced orders. '
                        'No kernel-level random seed or deterministic accumulation is applied.',
              contrasts='Candidate minus stock on both draws, crossed-session candidate minus control, per-arm repeat minus first, '
                        'and change in the within-draw contrasts. Eight paired deletes omit one prompt from each category, t(7) sensitivity intervals. '
                        'Two observed ordinary realizations do not determine the distribution over sessions.',
              features='Per-ID mean squared feature displacement over the 2048 Inception coordinates. Report the cosine between '
                       'the first and repeat early-minus-stock feature vectors as an aggregate and per prompt. Compare decoded RGB SHA-256 per arm and prompt.')
    path=OUT/'protocol.json'
    if not path.is_file():
        require(not any((OUT/p).exists() for p in ('results.json','execution.json','completion.json','rows','images','features')),
                'Register the repeat before any new output')
    freeze(path,plan)
    return rows,labels,overlay,spec,plan,{a:first[a] for a in ARMS},real


def matched_statistics(first,repeat,real,labels):
    require(set(first)==set(repeat)==set(ARMS) and set(labels)==set(range(8)) and
            np.array_equal(np.bincount(labels),np.full(8,len(real)//8)) and all(x.shape==real.shape
            and np.isfinite(x).all() for x in [real,*first.values(),*repeat.values()]),'Unmatched repeat or delete groups')
    def scores(keep):
        return {phase:{a:study.fid_terms(b[a][keep],real[keep])['fid'] for a in ARMS}
                for phase,b in [('first',first),('repeat',repeat)]}
    def contrasts(s):
        cuts={f'{p}_early_minus_{q}_stock':s[p]['early']-s[q]['stock'] for p in s for q in s}
        cuts.update({a+'_repeat_minus_first':s['repeat'][a]-s['first'][a] for a in ARMS})
        cuts['change_in_early_minus_stock']=cuts['repeat_early_minus_repeat_stock']-cuts['first_early_minus_first_stock']
        return cuts
    full=scores(slice(None))
    center=contrasts(full)
    deleted=[contrasts(scores(labels!=i)) for i in range(8)]
    return full,{k:confidence(value,[d[k] for d in deleted]) for k,value in center.items()}


def feature_changes(rows,first,repeat):
    old,new=[{a:np.asarray(x[a],dtype=np.float64) for a in ARMS} for x in [first,repeat]]
    require(all(x.shape==old['stock'].shape and x.ndim==2 and x.shape[0]==len(rows) and np.isfinite(x).all()
                for x in [*old.values(),*new.values()]),'Different row or feature dimensions')
    d1=old['early']-old['stock']; d2=new['early']-new['stock']
    mags={a:np.square(new[a]-old[a]).mean(1) for a in ARMS}
    dot=(d1*d2).mean(1); e1=np.square(d1).mean(1); e2=np.square(d2).mean(1)
    def cosine(c,x,y):
        return float(c/np.sqrt(x*y)) if x>0 and y>0 else None
    individual={r['id']:dict(mse={a:float(x[i]) for a,x in mags.items()},first_effect_mse=float(e1[i]),
                             repeat_effect_mse=float(e2[i]),effect_cross_dot=float(dot[i]),effect_cosine=cosine(dot[i],e1[i],e2[i]))
                for i,r in enumerate(rows)}
    return dict(per_id=individual,mean_repeat_mse={a:float(x.mean()) for a,x in mags.items()},
                mean_first_effect_mse=float(e1.mean()),mean_repeat_effect_mse=float(e2.mean()),
                effect_cross_dot=float(dot.mean()),effect_cosine=cosine(dot.mean(),e1.mean(),e2.mean()))


def pixels_and_calls(rows,run):
    logs={}
    attempts=0
    logged=defaultdict(set)
    valid={(r['id'],r['seed'],a) for r in rows for a in ARMS}
    for path in sorted((OUT/'sessions').glob('*.json')):
        session=read(path)
        require(session['run']==run and isinstance(session['pid'],int),'Wrong ordinary process trace')
        logs[path.name]=digest(path)
        for entry in session['attempts']:
            key=entry['id'],entry['seed'],entry['arm']
            require(key in valid,'Unexpected fresh ordinary attempt')
            attempts+=1
            if 'rgb_sha256' in entry:
                logged[key].add(entry['rgb_sha256'])
    require(set(logged)==valid,'Missing independently generated ordinary attempt')
    by_id={}
    counts={a:0 for a in ARMS}
    for r in rows:
        item={}
        for a in ARMS:
            hashes=[]
            for folder in [fold.OUT/'search80',OUT]:
                with Image.open(folder/'images'/a/(r['filename']+'.png')) as image:
                    require(image.mode=='RGB' and image.size==(1024,1024),'Invalid RGB image')
                    hashes.append(sha256(image.tobytes()).hexdigest())
            require(hashes[1] in logged[r['id'],r['seed'],a],'Repeat RGB differs from freshly observed pixels')
            equal=hashes[0]==hashes[1]
            counts[a]+=int(equal)
            item[a]=dict(first=hashes[0],repeat=hashes[1],equal=equal)
        by_id[r['id']]=item
    return dict(per_id=by_id,identical_images=counts,fresh_calls=attempts,unique_calls=len(valid),sessions=logs)


def report(result):
    c=result['contrasts']
    lines=['# SANA 公开模型早层偏置的相同种子重复实验','',
           '两次普通推理使用相同 80 个提示、扩散种子、真实图像与权重。第一次在四个候选中按 FID80 选中早层偏置，第二次只重跑该候选与原始权重。','',
           '| 配置 | 首次 FID80 | 重复 FID80 | 两次逐像素相同图数 | 两次同图特征 MSE |',
           '| --- | ---: | ---: | ---: | ---: |']
    for arm in ARMS:
        lines.append(f"| {arm} | {result['fids']['first'][arm]:.4f} | {result['fids']['repeat'][arm]:.4f} | {result['pixels']['identical_images'][arm]}/80 | {result['features']['mean_repeat_mse'][arm]:.6f} |")
    lines += ['', '| FID 对比 | 差值 | 八组配对删组 95% 区间 |','| --- | ---: | ---: |']
    for key,val in c.items():
        lo,hi=val['t95']
        lines.append(f"| {key} | {val['value']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    cosine=result['features']['effect_cosine']
    lines+=['', '前十层偏置相对原始权重的 Inception 特征位移，在两次运行之间的整体余弦相似度为 '
            +(f'{cosine:.4f}。' if cosine is not None else '未定义，其中一次位移为零。'),'',
            '区间按提示分组，固定了本次观察到的两个运行实例。扩散采样种子一致，原生算子没有独立设置确定性归约顺序；两次运行的候选加载顺序也不同。此诊断沿用先前已选的权重。[逐图 RGB、特征与样本来源](results.json) · [原始搜索](../selection.json) · [独立 FID400](../confirmation.json)','']
    return '\n'.join(lines)


def execute(stage):
    rows,labels,overlay,spec,plan,old,real=register()
    if stage=='prepare':
        return
    path,complete=OUT/'results.json',OUT/'completion.json'
    replay=path.exists() or stage=='verify'
    require(stage!='verify' or path.exists() and complete.exists(),'No completed repeat available')
    ex=OUT/'execution.json'
    if replay:
        require(ex.is_file(),'Missing ordinary execution')
    freeze(ex,dict(protocol_sha256=digest(OUT/'protocol.json'),physical=plan['physical'],source_run=plan['source_run'],
                   reference_sha256=plan['source_ordinary']['feature_sha256']['reference'],
                   binding=plan['binding'],order_sha256=study.objhash(plan['repeat_order'])))
    run=digest(ex)
    live=None
    if not replay:
        stock.joint.shared.device_binding('repeat',rows,plan['binding'])
        live=TracedDeployment(fold.Deployment(overlay,spec,'early'),OUT,run)
    second,measured=study.measure(OUT,rows,ARMS,run,spec['scorer'],live)
    require(np.array_equal(second.pop('reference'),real) and measured['order_sha256']==study.objhash(plan['repeat_order']),
            'Repeat used other reference features or arm order')
    fids,contrasts=matched_statistics(old,second,real,labels)
    for phase,score in [('first',plan['source_ordinary']['scores']),('repeat',measured['scores'])]:
        verify_numbers(fids[phase],{a:score[a]['fid'] for a in ARMS})
    result=dict(n=80,run=run,source_selection_sha256=plan['source_selection_sha256'],source_run=plan['source_run'],
                ordinary=measured,fids=fids,contrasts=contrasts,features=feature_changes(rows,old,second),
                pixels=pixels_and_calls(rows,run))
    if replay:
        archived=read(path)
        require(fold.masked.same_report(archived['ordinary'],measured),'Changed repeat image evidence')
        result['ordinary']=archived['ordinary']
        for k in ['fids','contrasts']:
            verify_numbers(result[k],archived[k]); result[k]=archived[k]
    freeze(path,result)
    note=OUT/'report.md'
    body=report(result)
    if stage=='verify':
        require(note.read_text()==body,'Changed diagnostic report')
    else:
        atomic_write_text(note,body)
    freeze(complete,dict(n=80,status='measured',run=run,new_images=result['pixels']['unique_calls'],
          source_selection_sha256=plan['source_selection_sha256'],results_sha256=digest(path),report_sha256=digest(note)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','run','verify'))
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(parser.parse_args().stage)
