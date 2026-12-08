"""Choose a physical four-call Euler grid by image FID, then verify its native/BF16 holdout."""
import argparse
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from blackwell_quant.evaluation import DEFAULT_ASSETS, ImageEvaluator
import flux_error_grid_protocol as design
from flux_vae_contrast_score import factorial, image_fids, large_reference, SEED
from pixart_poll_winner import store_result
from sana_budget_fid_math import FixedReference
from search_fid_features import cache_features
from verify_deployment_table import gaussian_fid

ROOT,OUT,read,digest,require,seal = design.ROOT,design.OUT,design.read,design.digest,design.require,design.seal
LABELS = ('stock','half','full')
PRECISIONS = ('native','bf16')
MATCHED_PROTOCOL = ROOT/'results/flux/terminal_quadrature_fid_v1/protocol.json'


def rel(path):
    return str(Path(path).relative_to(ROOT))


def aliases(grids):
    from flux_error_grid_render import physical_grids
    physical={k:np.asarray(v,dtype=np.float32).tolist() for k,v in grids.items()}
    _,roles=physical_grids(physical)
    return roles


def context(*,deep=False):
    proto=design.register()
    geom=OUT/'geometry.json'
    record=read(geom)
    plan=read(OUT/'protocol.json')
    require(record['protocol']==proto and plan['tie_order']==list(LABELS) and
            (plan['train'],plan['holdout'],plan['fit_real'],plan['delete_groups'],plan['deletion_seed'])==(128,256,2500,8,SEED),
            'Different grid geometry or preregistered FID protocol')
    for name in ('native','repeat','bf16'):
        require(record['complete'][name]==digest(OUT/'calibration'/name/'complete.json'),'Wrong geometry source')
    if deep:
        # Validate calibration tensors/receipts, rebuild the Gram and compare the original immutable grids.
        from flux_error_grid_capture import aggregate
        aggregate()
    grids=record['grids']
    return dict(protocol=proto,geometry=digest(geom)),grids,aliases(grids),plan


def scoring_policy():
    policy=read(design.REAL/'protocol.json')['scoring']
    require((policy['device'],policy['threads'],policy['batch_size'])==('cpu',3,8)
            and all(version(k)==v for k,v in policy['packages'].items())
            and digest(DEFAULT_ASSETS/'inception-2015-12-05.pt')==policy['weights_sha256']
            and digest(ROOT/'src/blackwell_quant/evaluation.py')==policy['evaluation_source_sha256'],
            'Different CPU Inception implementation, packages or weights')
    return policy


def role_table(stage,precision,roles,selected):
    if stage=='fit':
        return {arm:arm for arm in dict.fromkeys(roles.values())}
    require(selected in ('half','full') and roles[selected]==selected,'Invalid promoted physical winner')
    return {'stock':precision+'_stock',selected:precision+'_selected'}


def image_sources(stage,roots,grids,roles,selection):
    import flux_error_grid_render as render
    held=stage=='holdout'
    require(stage in ('fit','holdout') and (selection is not None)==held,'Wrong grid stage or missing selection')
    rows=design.quality_rows('holdout' if held else 'train')
    select_hash=digest(OUT/'selection.json') if held else None
    prior=read(MATCHED_PROTOCOL)
    reference=[Path(r['reference_image']) for r in rows]
    refs=[digest(p) for p in reference]
    require(refs==prior['real_holdout_sha256' if held else 'real_train_sha256'],'Different matched real JPEGs')
    records={}
    paths={'real':reference}
    used=set()
    for precision in PRECISIONS if held else ('native',):
        folder=OUT/stage/precision
        generated=folder/'generated.json'
        require(generated.is_file(),'Await completed ordinary image generation')
        validated=render.verify_generated(stage,precision)
        labels=role_table(stage,precision,roles,selection['winner'] if held else None)
        ex=folder/'execution.json'
        require(validated==read(generated) and validated['run']==digest(ex) and validated['selection']==select_hash
                and all(validated[k]==v for k,v in roots.items()) and validated['arms']==list(labels)
                and (held or validated['aliases']==roles) and read(ex)['grids']=={k:grids[k] for k in labels},
                'Physical generation, source grid, roles or selection changed')
        row_sha=validated['row_sha256']
        require(len(row_sha)==len(rows),'Incomplete generated prompt receipts')
        records[precision]=dict(generated=rel(generated),sha256=digest(generated),execution=rel(ex),run=digest(ex))
        for role in labels.values():
            paths[role]=[]
        for row,sha in zip(rows,row_sha,strict=True):
            marker=folder/'rows'/(row['filename']+'.json')
            info=read(marker)
            require(digest(marker)==sha and (info['id'],info['seed'])==(row['id'],row['seed']) and set(info['images'])==set(labels),
                    'Foreign prompt, seed or grid-image assignment')
            for label,role in labels.items():
                item=info['images'][label]
                path=(ROOT/item['path']).resolve()
                require(not Path(item['path']).is_absolute() and path.is_relative_to(design.LOCAL) and path.suffix=='.png'
                        and path not in used and digest(path)==item['sha256'],'Different or aliased ordinary PNG')
                used.add(path)
                paths[role].append(path)
    return rows,paths,refs,dict(**roots,selection=select_hash,generated=records)


def archive(stage,roots,grids,roles,selection,*,extract=False):
    rows,paths,refs,binding=image_sources(stage,roots,grids,roles,selection)
    folder=OUT/stage
    marker=folder/'banks.json'
    verify=marker.exists() or not extract
    sealed=read(marker) if verify else None
    policy=scoring_policy()
    manifest=design.HOLD if stage=='holdout' else design.TRAIN
    torch.set_num_threads(policy['threads'])
    evaluator=None
    ids=[r['id'] for r in rows]
    require(len(set(ids))==len(ids),'Duplicated score prompt')
    files,bank={},{}
    for role,images in paths.items():
        path=folder/'features'/(role+'.npz')
        meta=dict(role=role,**binding,grid_manifest_sha256=digest(manifest))
        if not verify:
            if evaluator is None:
                evaluator=ImageEvaluator(device='cpu',batch_size=policy['batch_size'])
            cache_features(path,evaluator,rows,images,policy,meta)
        sha=digest(path)
        if verify:
            require(sealed['features'][role]==dict(path=rel(path),sha256=sha),'Changed sealed grid Inception bank '+role)
        expected=dict(**policy,**meta,image_hashes=[digest(p) for p in images])
        with np.load(path,allow_pickle=False) as f:
            x=f['features']
            require(f['ids'].tolist()==ids and x.shape==(len(rows),2048) and x.dtype==np.float32 and np.isfinite(x).all()
                    and json.loads(f['provenance'].item())==expected,'Wrong grid feature provenance, order or precision')
        bank[role]=x
        files[role]=dict(path=rel(path),sha256=sha)
    receipt=dict(**binding,manifest=rel(manifest),manifest_sha256=digest(manifest),n=len(ids),ids=ids,scorer=policy,
                 sources={rel(p):digest(p) for p in (Path(__file__),Path(cache_features.__code__.co_filename),
                          Path(image_fids.__code__.co_filename),Path(gaussian_fid.__code__.co_filename),
                          Path(FixedReference.bind.__code__.co_filename))},features=files)
    seal(marker,receipt)
    return rows,bank,refs,dict(path=rel(marker),sha256=digest(marker))


def fit_scores(bank,large,roles):
    real=bank['real']
    original={k:bank[k] for k in dict.fromkeys(roles.values())}
    require(set(bank)=={'real',*original},'Incomplete or duplicated physical grid fit arms')
    primary_unique,matched_unique=image_fids(original,large),image_fids(original,real)
    primary={k:primary_unique[roles[k]] for k in LABELS}
    secondary={k:matched_unique[roles[k]] for k in LABELS}
    return min(LABELS,key=primary.__getitem__),primary,secondary


def fit(roots,grids,roles,plan):
    rows,bank,refs,receipt=archive('fit',roots,grids,roles,None)
    policy=scoring_policy()
    real=large_reference(design,dict(sources=plan['assets'],scorer=policy),rows,refs)
    winner,primary,secondary=fit_scores(bank,real,roles)
    require(roles[winner]==winner,'Tie must select the first physical grid name')
    full=dict(**roots,winner=winner,grid=grids[winner],aliases=roles,grids=grids,primary_fid=primary,secondary_fid=secondary,
              n=len(rows),primary_real_n=len(real),secondary_real_n=len(bank['real']),fit_banks=receipt,
              large_reference=dict(path=rel(design.REAL/'features.npz'),sha256=plan['assets'][rel(design.REAL/'features.npz')]))
    return full,rows,refs


def close(roots,selection):
    require(selection['winner']=='stock','Only stock may close without holdout')
    for name in ('holdout','clock'):
        require(not (OUT/name).exists() and not (design.LOCAL/name).exists(),'Holdout render/clock state after stock closure')
    require(not (OUT/'holdout_fid.json').exists(),'Observed holdout after stock closure')
    seal(OUT/'completion.json',dict(**roots,selection=digest(OUT/'selection.json'),winner='stock',grid=selection['grid'],
                                  status='closed_stock',new_holdout_images=0,new_warmup_calls=0,new_timed_calls=0,latency=None))


def holdout(roots,grids,roles,selection,train,fit_refs):
    rows,bank,refs,receipt=archive('holdout',roots,grids,roles,selection)
    require(all({r[k] for r in rows}.isdisjoint(r[k] for r in train) for k in ('id','filename','prompt')) and
            set(refs).isdisjoint(fit_refs),'Fit/holdout physical samples overlap')
    real=bank.pop('real')
    stats=factorial(bank,real)
    result=dict(**roots,winner=selection['winner'],grid=selection['grid'],selection=digest(OUT/'selection.json'),n=len(rows),
                reference_n=len(real),holdout_banks=receipt,statistics=stats)
    store_result(OUT/'holdout_fid.json',result)
    return result


def clocks(roots,grids,selection):
    import flux_error_grid_render as render
    winner=selection['winner']
    proofs={}
    for precision in PRECISIONS:
        path=OUT/'clock'/precision/'timing.json'
        require(path.is_file(),'Await complete '+precision+' ordinary clock')
        clock=render.verify_clock(precision)
        arms={'stock',winner}
        require(clock==read(path) and all(clock[k]==v for k,v in roots.items())
                and clock['selection']==digest(OUT/'selection.json') and clock['grids']=={k:grids[k] for k in arms}
                and set(clock['seconds'])==set(clock['warmup_seconds'])==arms and len(clock['orders'])==13,
                'Timing does not bind the selected grid and precision')
        for key,n in [('warmup_seconds',3),('seconds',10)]:
            require(all(len(v)==n and np.isfinite(v).all() and min(v)>0 for v in clock[key].values()),'Invalid clock samples')
        medians={k:median(v) for k,v in clock['seconds'].items()}
        proofs[precision]=dict(path=rel(path),sha256=digest(path),median_seconds=medians,
                               selected_to_stock_ratio=medians[winner]/medians['stock'])
    return proofs


def run(stage):
    roots,grids,roles,plan=context(deep=stage in ('select','finish'))
    if stage=='feature-fit':
        archive('fit',roots,grids,roles,None,extract=True)
        return
    selection_path=OUT/'selection.json'
    if stage!='select':
        require(selection_path.exists(),'Missing previously frozen fit selection')
    selection,train,fit_refs=fit(roots,grids,roles,plan)
    store_result(selection_path,selection)
    if selection['winner']=='stock':
        close(roots,selection)
        return
    if stage=='feature-holdout':
        archive('holdout',roots,grids,roles,selection,extract=True)
    elif stage in ('holdout','finish'):
        score=OUT/'holdout_fid.json'
        if stage=='finish':
            require(score.exists(),'Await a measured four-arm holdout')
        val=holdout(roots,grids,roles,selection,train,fit_refs)
        if stage=='finish':
            timing=clocks(roots,grids,selection)
            seal(OUT/'completion.json',dict(**roots,winner=selection['winner'],grid=selection['grid'],selection=digest(selection_path),
                        status='measured',n=val['n'],new_holdout_images=4*val['n'],new_warmup_calls=12,new_timed_calls=40,
                        holdout_fid=digest(score),latency=timing))
    print(stage,selection['winner'],selection['primary_fid'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['feature-fit','select','feature-holdout','holdout','finish'])
    stage=p.parse_args().stage
    with (OUT/'.score.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        run(stage)
