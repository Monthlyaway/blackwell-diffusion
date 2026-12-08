"""Freeze two forecasts of finite-sample PixArt FID5000 differences using 1,200 held-out image pairs."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np

import pixart_kv_pooled_holdout as pool
from search_gains import record
from search_fid_features import fid_terms

ROOT, GRID, TRAJ = pool.ROOT, pool.GRID, pool.TRAJECTORY
OUT = pool.PIX / 'masked_kv_forecast5000_v1'
FINAL = pool.PIX / 'masked_kv_final5000_v1'
PARENT = pool.OUT / 'result.json'
MANIFEST = ROOT / 'results/fid_protocol/final5000.json'
BASE, HALF, MIXED = pool.ARMS
PAIRS = ((HALF,BASE),(HALF,MIXED),(BASE,MIXED))
ROLES = {BASE:BASE, 'fid':HALF, MIXED:MIXED}
SALT = 'pixart-ordinary-kv-fid1200-to-5000-v1'
REPEATS = 16
require, read, digest = pool.require, pool.read, pool.digest
objhash = pool.objhash


def check_unscored(folder):
    features = folder/'ordinary/features'
    require(not (folder/'confirmation.json').exists() and not (folder/'completion.json').exists()
            and not (features.is_dir() and any(features.iterdir())), 'Final feature extraction or scoring already started')


def splits(rows, sessions):
    """Every source/category cell contributes equally to the two complementary halves of a split."""
    require(len(rows) == len(sessions) and len({r['id'] for r in rows}) == len(rows), 'Unaligned or duplicate split rows')
    cells = defaultdict(list)
    for index, (row, session) in enumerate(zip(rows,sessions,strict=True)):
        cells[(session, row['category'])].append(index)
    require(cells and all(len(ix)>=2 and len(ix)%2==0 for ix in cells.values()), 'Uneven source/category cell')
    pairs = []
    for repeat in range(REPEATS):
        prefix=f'{SALT}/{repeat}/'.encode()
        first, second = [], []
        for cell in cells.values():
            ordered = sorted(cell,key=lambda i:hashlib.sha256(prefix+rows[i]['id'].encode()).digest())
            cut = len(cell)//2
            first.extend(ordered[:cut])
            second.extend(ordered[cut:])
        pairs.append((sorted(first),sorted(second)))
    return pairs


def forecasts(delta1200, delta600):
    require(np.isfinite([delta1200,delta600]).all(), 'Nonfinite FID difference')
    # Evaluate the line through (1/600, delta600) and (1/1200, delta1200) at 1/5000.
    weight = (1/5000-1/1200)/(1/1200-1/600)
    return dict(carry=float(delta1200),inverse_n=float(delta1200+weight*(delta1200-delta600)))


def comparison(predictions, actual):
    require(set(predictions)=={'carry','inverse_n'} and np.isfinite([actual,*predictions.values()]).all(),
            'Incomplete predictions or nonfinite outcome')
    return {k:dict(prediction=v,abs_error=float(abs(v-actual)),sign_match=bool(np.sign(v)==np.sign(actual))) for k,v in predictions.items()}


def bound_sources():
    source=read(PARENT)
    protocol,selection,execution=[read(FINAL/(name+'.json')) for name in ('protocol','selection','execution')]
    require(source['n_generated_per_arm']==source['n_reference']==1200 and source['candidates']==list(pool.ARMS)
            and protocol['n']==5000 and protocol['model']=='PixArt-Σ' and protocol['settings']==source['settings']
            and protocol['scorer']==source['scorer'] and protocol['final_manifest_sha256']==digest(MANIFEST),
            'Mismatch in source or target FID cohort and execution settings')
    require(selection['advance'] and selection['winner']==HALF and selection['gains']==[.5,.5]
            and selection['roles']==execution['roles']==ROLES and selection['weights_sha256']==execution['weights_sha256']==source['physical']
            and execution['arms']==list(pool.ARMS) and execution['gpu']=='NVIDIA GeForce RTX 5090'
            and selection['protocol_sha256']==execution['protocol_sha256']==digest(FINAL/'protocol.json')
            and execution['selection_sha256']==digest(FINAL/'selection.json'), 'Different frozen final K/V deployment')
    for path,h in source['sources'].items():
        require(digest(ROOT/path)==h, 'Changed parent evidence '+path)
    return source, protocol


def immutable(path,data):
    if path.exists():
        pool.verify_result(read(path),data)
    else:
        record(path,data,immutable=True)


def register():
    if not (OUT/'forecast.json').exists():
        check_unscored(FINAL)
    source, final = bound_sources()
    cohorts=[(GRID,GRID/'confirm800.json',GRID/'confirmation.json',HALF),
             (TRAJ,TRAJ/'confirm.json',TRAJ/'confirm/completion.json','grid_center')]
    rows, sessions = [], []
    parent_reports = {}
    for folder,manifest,report,half in cohorts:
        part=read(manifest)
        require(len(part)==(800 if folder==GRID else 400) and len(set(r['category'] for r in part))==10
                and set(Counter(r['category'] for r in part).values())=={len(part)//10}, 'Unbalanced source panel')
        rows.extend(part)
        sessions.extend([folder.name]*len(part))
        parent_reports[folder.name]=dict(manifest_sha256=digest(manifest),quality_sha256=digest(report),
                                        feature_sha256={k:v for k,v in read(report)['feature_sha256'].items()
                                                        if k in ('reference',BASE,half,MIXED)})
    target=read(MANIFEST)
    require(len(target)==5000 and final['ordered_ids_sha256']==objhash([r['id'] for r in target]),
            'Different registered final rows')
    pool.distinct_panels({'development':rows,'target':target})
    require(set(r['seed'] for r in rows).isdisjoint(r['seed'] for r in target),'Overlapping development and final seeds')
    sliced=splits(rows,sessions)
    registration=dict(model='PixArt-Σ', primary=HALF+'_minus_'+BASE, comparisons=[a+'_minus_'+b for a,b in PAIRS],
        source=source['physical'], source_result_sha256=digest(PARENT), source_scoring_banks=parent_reports,
        target_registry={p.name:digest(p) for p in (FINAL/'protocol.json',FINAL/'execution.json',FINAL/'selection.json',MANIFEST)},
        target_roles=ROLES, scoring=source['scorer'], deployment=source['settings'], n_target=5000, n_full=1200, n_half=600,
        num_complementary_pairs=REPEATS, hash_salt=SALT, ordered_source_ids=objhash([r['id'] for r in rows]),
        split_recipe='Sort SHA256(salt + "/" + decimal zero-based repeat + "/" + MJHQ ID) independently within each original '
                    'generation session and category. Divide each cell in half. Retain source row ordering in each half, '
                    'for all arms and real features. Each session contributes 400 or 200 rows per half; each category contributes 60.',
        method='Carry the source difference. For the second forecast, average the 32 half-panel FID differences equally, '
               'then fit delta(n)=a+b/n to the mean at 600 and observed 1200, and evaluate at finite n=5000. '
               'Freeze all contrasts; no search-bank FIDs enter estimation.',
        interpretation='Tests finite-sample transfer for three fixed deployments between two previously published development '
                       'sessions and one new holdout. The 32 halves reuse the same images; differences are linked and describe one endpoint.',
        driver_sha256=digest(Path(__file__)),source_reader_sha256=digest(Path(pool.__file__)),
        fid_terms_sha256=digest(ROOT/'scripts/search_fid_features.py'))
    path=OUT/'protocol.json'
    if path.exists():
        registration['registered_utc']=read(path)['registered_utc']
    else:
        check_unscored(FINAL)
        registration['registered_utc']=datetime.now(timezone.utc).isoformat()
    immutable(path,registration)
    return rows,cohorts,sliced,source


def fit_forecast(verify=False):
    lock=OUT/'forecast.json'
    if verify:
        require(lock.is_file(),'No frozen forecast to verify')
    rows,cohorts,sliced,source=register()
    pieces=[]
    for folder,manifest,report,half in cohorts:
        _, banks, _, _=pool.read_cohort(folder/'confirm',manifest,read(report),source['scorer'],half,False)
        pieces.append(banks)
    all_banks={a:np.concatenate([p[a] for p in pieces]) for a in pieces[0]}
    def compute(ix):
        r=all_banks['reference'][ix]
        return {a:fid_terms(all_banks[a][ix],r)['fid'] for a in pool.ARMS}
    full=compute(slice(None))
    for arm in pool.ARMS:
        require(abs(full[arm]-source['scores'][arm]['fid'])<1e-7,'Published pooled FID does not reproduce')
    halves=[]
    for i, pair in enumerate(sliced):
        for j, ix in enumerate(pair):
            require(len(ix)==600,'Different registered half size')
            halves.append(dict(repeat=i,half=j,ordered_ids=objhash([rows[k]['id'] for k in ix]),scores=compute(ix)))
    predictions={}
    for a,b in PAIRS:
        avg=float(np.mean([h['scores'][a]-h['scores'][b] for h in halves]))
        name=a+'_minus_'+b
        predictions[name]=dict(candidate=a,control=b,mean_delta600=avg,**forecasts(full[a]-full[b],avg))
    data=dict(protocol_sha256=digest(OUT/'protocol.json'), source_sha256=digest(PARENT), pooled_scores=full,
              half_panels=halves, predictions=predictions)
    if lock.exists():
        data['frozen_utc']=read(lock)['frozen_utc']
    else:
        check_unscored(FINAL)
        data['frozen_utc']=datetime.now(timezone.utc).isoformat()
    immutable(lock,data)
    return read(lock)


def compare_final():
    lock=OUT/'forecast.json'
    require(lock.exists(),'Freeze forecasts before comparing')
    end_file=FINAL/'completion.json'
    if not end_file.exists():
        print('Pending completed official 5000-image receipt.')
        return
    _,_,_,source=register()
    forecast=read(lock)
    require(forecast['protocol_sha256']==digest(OUT/'protocol.json') and forecast['source_sha256']==digest(PARENT),
            'Forecast registration or source changed')
    end=read(end_file)
    require(end['status']=='measured' and end['n']==5000 and end['run']==digest(FINAL/'execution.json')
            and end['selection_sha256']==digest(FINAL/'selection.json') and end['protocol_sha256']==digest(FINAL/'protocol.json')
            and end['confirmation_sha256']==digest(FINAL/'confirmation.json') and end['latency_sha256']==digest(FINAL/'latency.json'),
            'Incomplete or incompatible final receipt')
    score=read(FINAL/'confirmation.json')
    require(score['n']==5000 and score['roles']==ROLES and set(score['scores'])==set(pool.ARMS)
            and score['run']==end['run'] and score['latency_sha256']==end['latency_sha256']
            and score['selection_sha256']==end['selection_sha256'] and set(score['feature_sha256'])=={'reference',*pool.ARMS},
            'Inconsistent published FID5000 roles or scores')
    for k,h in score['feature_sha256'].items():
        require(digest(FINAL/'ordinary/features'/(k+'.npz'))==h,'Changed final feature source')
    source_role={value:key for key,value in ROLES.items()}
    results={}
    for a,b in PAIRS:
        name=a+'_minus_'+b
        row=forecast['predictions'][name]
        require(row['candidate']==a and row['control']==b, 'Forecast assigned to a different deployment')
        require(abs(row['carry']-(source['scores'][a]['fid']-source['scores'][b]['fid']))<1e-7
                and abs(row['inverse_n']-forecasts(row['carry'],row['mean_delta600'])['inverse_n'])<1e-7,
                'Changed frozen forecast equation')
        official=score['contrasts'][source_role[a]+'_minus_'+source_role[b]]
        actual=score['scores'][a]['fid']-score['scores'][b]['fid']
        require((official['candidate'],official['control'])==(a,b) and abs(actual-official['delta'])<1e-7,
                'Published final contrast does not reproduce from per-arm FIDs')
        results[name]=dict(actual=actual, actual_sign=int(np.sign(actual)),paired_t95=official['approximate_t95'],
                           methods=comparison({k:row[k] for k in ('carry','inverse_n')},actual))
    outcome=dict(forecast_sha256=digest(lock), completion_sha256=digest(end_file), confirmation_sha256=end['confirmation_sha256'],
                 final_scores={a:score['scores'][a]['fid'] for a in pool.ARMS}, contrasts=results)
    immutable(OUT/'outcome.json',outcome)
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze','verify','compare'])
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if args.stage=='compare':
            compare_final()
        else:
            print(json.dumps(fit_forecast(verify=args.stage=='verify')['predictions'],indent=2))
