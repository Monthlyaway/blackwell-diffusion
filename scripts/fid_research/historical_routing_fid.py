"""Select a deployed distribution of three native checkpoints by ordinary FID over hard routes."""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import svdvals

from atomic_metadata import atomic_write_text
from audit_next_round_data import lexical
from fit_prompt_policy import hash_number, split_rows
from paired_fid_sensitivity import feature_data, paired_difference, paired_sensitivity
from search_fid_features import digest, fid_terms

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/reports/historical_routing_fid'
HISTORY = ROOT / 'results/reports/historical5000_fid_sensitivity'
OLD_POLICY = ROOT / 'results/reports/prompt_policy_historical'
MANIFEST = ROOT / 'artifacts/data/test5000.json'
MODELS = {'sana': ('svd_iter_r32', 'i3_output_mse', 'naive'),
          'flux': ('custom_svd_iter_r32', 'custom_i3_output_mse', 'official_native_v2')}
TRAIN_N = 512
DENOMINATOR = 4
TRAIN_SALTS = tuple(f'nvfp4-routing-fid-fit-v1-{i:02d}' for i in range(16))
TEST_SALTS = tuple(f'nvfp4-routing-fid-deploy-v1-{i:02d}' for i in range(8))
TEST_GROUP_SEED = 4728063


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def freeze(path, obj):
    if path.exists():
        require(read(path) == obj, f'Changed immutable result at {path}')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def simplex(denominator=DENOMINATOR):
    """Three-arm integer counts; prefer static arms, then earlier arm mass on ties."""
    require(isinstance(denominator, int) and denominator > 0, 'Invalid simplex denominator')
    grid = [(a, b, denominator-a-b) for a in range(denominator+1) for b in range(denominator-a+1)]
    return sorted(grid, key=lambda w: (sum(v>0 for v in w), tuple(-v for v in w)))


def route_indices(prompts, salt, counts):
    """Choose one checkpoint using exact integer thresholds on an unsigned SHA-256 prefix."""
    w = np.asarray(counts)
    require(w.shape == (3,) and np.issubdtype(w.dtype, np.integer) and (w>=0).all() and w.sum()>0,
            'Expected three nonnegative integer counts of positive total')
    cuts = np.cumsum(w[:-1]).tolist()
    den = int(w.sum())
    buckets = [hash_number(salt, p)*den // (1 << 64) for p in prompts]
    return np.searchsorted(cuts, buckets, side='right')


def mixture_terms(endpoints, real, probabilities):
    """Compute n/(n−1)-corrected FID of the population of weighted empirical endpoints."""
    x = np.asarray(endpoints, dtype=np.float64)
    real = np.asarray(real, dtype=np.float64)
    p = np.asarray(probabilities, dtype=np.float64)
    require(x.ndim == 3 and x.shape[1:]==real.shape and len(real)>1 and p.shape==(len(x),)
            and np.isfinite(x).all() and np.isfinite(real).all() and np.isfinite(p).all()
            and (p>=0).all() and abs(p.sum()-1)<1.e-12, 'Invalid paired endpoints, reference or probabilities')
    mu = p @ x.mean(axis=1)
    ry = real.mean(axis=0)
    fac = ((x[p>0]-mu)*np.sqrt(p[p>0,None,None]/(len(real)-1))).reshape(-1,real.shape[1])
    ref = (real-ry)/np.sqrt(len(real)-1)
    cross = float(svdvals(fac @ ref.T, check_finite=False).sum())
    trace = float(np.vdot(fac,fac))
    rtrace = float(np.vdot(ref,ref))
    delta = mu-ry
    mean = float(delta @ delta)
    covariance = trace+rtrace-2*cross
    return dict(fid=mean+covariance, mean_squared_distance=mean, covariance_distance=covariance,
                generated_trace=trace, reference_trace=rtrace, cross_root_trace=cross)


def route_key(w):
    return '-'.join(map(str,w))


def data_roles(rows):
    splits = split_rows(rows)
    require(len(rows)==5000 and tuple(map(len, (splits['fit'],splits['rerank'],splits['holdout'])))==(1600,1400,1998),
            'Historical prompt-policy split changed')
    for model in MODELS:
        registered = read(OLD_POLICY/model/'design.json')['partitions']
        require(registered=={role:[rows[i]['id'] for i in ix] for role,ix in splits.items()}, 'Changed historical ID order')
    train,test = splits['fit'][:TRAIN_N],splits['holdout']
    for key in ('id','prompt'):
        extract = (lambda i: rows[i]['id']) if key=='id' else (lambda i: lexical(rows[i]['prompt']))
        require(len({extract(i) for i in [*train,*test]})==len(train)+len(test), 'Train/assessment overlap')
    return train,test


def receipt_path(model, name):
    label = f'{model}_{name}' if model else name
    base = HISTORY/(label+'.json')
    return base if base.exists() else ROOT/'results/reports/selector_controls'/(label+'.json')


def feature(model, name, rows):
    item = read(receipt_path(model, name))
    file = ROOT/item['cache']
    ids,x,provenance = feature_data(file)
    require(digest(file)==item['sha256'] and ids.tolist()==[r['id'] for r in rows] and len(x)==item['count']==5000
            and all(provenance.get(k)==v for k,v in item['source'].items())
            and provenance['manifest_sha256']==digest(MANIFEST), f'Changed feature provenance at {file}')
    return x


@lru_cache
def checkpoint_hash(path):
    return digest(path)


def state_hash(path):
    files = sorted(path.glob('*.pt'))
    require(files, f'Missing calibrated layers at {path}')
    hashes = {f.name:digest(f) for f in files}
    return hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()


def source_proof(model, name):
    item = read(receipt_path(model,name))
    run = ROOT/'results'/model/'test5000'/name
    cfg = read(run/'config.json')
    require(cfg['model']==model and cfg['backend']==cfg['execution_kind']=='native'
            and cfg['resolution']==1024 and cfg['denoising_steps']=={'sana':20,'flux':4}[model]
            and cfg['manifest_sha256']==digest(MANIFEST), f'Unexpected native configuration {run}')
    for path,key in [(run/'config.json','config_sha256'),(run/'metrics.json','metrics_sha256'),
                     (run.parent/'frozen_plan.json','plan_sha256')]:
        require(digest(path)==item['source'][key], f'Changed archived source at {path}')
    state = state_hash(ROOT/cfg['state_dir']) if cfg['state_dir'] else None
    base = checkpoint_hash(ROOT/cfg['native_checkpoint']) if cfg['native_checkpoint'] else None
    require(state==cfg['state_fingerprint'] and base==cfg['native_checkpoint_sha256'] and (state or base),
            f'Physical checkpoint changed for {name}')
    return dict(feature_sha256=item['sha256'],feature_receipt_sha256=digest(receipt_path(model,name)),
                state_fingerprint=state,native_checkpoint_sha256=base,**item['source'])


def protocol(rows):
    train,test = data_roles(rows)
    dep = [Path(__file__), Path(__file__).with_name('fit_prompt_policy.py'), ROOT/'scripts/search_fid_features.py',
           ROOT/'scripts/paired_fid_sensitivity.py', ROOT/'scripts/audit_next_round_data.py']
    return dict(
        archive='Previously published native MJHQ5000 outputs. No unified final inputs. This is retrospective within the archive.',
        manifest_sha256=digest(MANIFEST),original_design_sha256={m:digest(OLD_POLICY/m/'design.json') for m in MODELS},
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in dep},
        reference_feature_receipt=read(receipt_path(None,'mjhq')),
        endpoints={m:{name:read(receipt_path(m,name)) for name in names} for m,names in MODELS.items()},
        method_order=list(MODELS),endpoint_order={m:list(n) for m,n in MODELS.items()},
        fit_ids=[rows[i]['id'] for i in train],assessment_ids=[rows[i]['id'] for i in test],
        split='First 512 IDs in existing prompt-policy fit order. Existing full 1998 holdout. Rerank and remaining fit rows unused for selection.',
        query_budget='Each selector receives the same 512 real features and 512 generated features from each of three physical arms per model (1536 unique generated); all route evaluations reuse these cached images.',
        family=simplex_as_lists(),selection_order='Fewest active arms, then descending mass on earlier arms, first exact minimum.',
        route='SHA256(salt + NUL + exact UTF-8 prompt), first 8 bytes little endian; floor(uint64 * 4 / 2^64), successive endpoint mass bins. Same uniform shared across candidates, one native arm for each prompt.',
        fit_salts=list(TRAIN_SALTS),deployment_salts=list(TEST_SALTS),primary_deployment_salt=TEST_SALTS[0],
        selectors={'multi':'Minimize mean of 16 ordinary 2048D FID512 values from hard-routed images.',
                   'single':'Minimize first fit salt ordinary FID512.',
                   'static':'Minimum ordinary FID512 of the three static checkpoints.',
                   'moment':'Minimize Gaussian FID of weighted endpoint first and second raw moments with n/(n-1) covariance correction.'},
        rank_diagnostic='Numerical rank of pooled centered generated features for each positive support by SVD at eps*max(matrix.shape)*largest singular value, equivalent to covariance rank; ordinary hard routes have rank at most n-1. Report mean routed FID minus moment FID and decompose every score.',
        freeze='Hash and seal both model choices, all train scores and all checkpoint source proofs in selection.json before reading any assessment score.',
        assessment='Ordinary empirical clean FID1998 for all choices on the fixed primary salt and seven additional precommitted salts. Also evaluate the three pure endpoints. Changes vs selected static and single on primary and across salts, shared prompts and seeds. Six equal random delete groups t interval on primary multi minus selected static; salt variation is descriptive.',
        endpoint_check='Both historical prompt-policy pure-arm FID1998 must reproduce within 1e-6; all six re-extracted native FID5000 must agree with original published GPU score within 0.002. These checks run only after both decisions are sealed.',
        promotion='Further prospective work only if multi strictly beats both static and single on the primary and on mean across all eight assessment salts for each model. Checkpoint loading, grouping and end-to-end latency unmeasured.',
        jackknife_seed=TEST_GROUP_SEED)


def simplex_as_lists():
    return [list(w) for w in simplex()]


def rank_for_support(x, support):
    stacked = x[list(support)].reshape(-1,x.shape[-1])
    centered = stacked-stacked.mean(0)
    s = svdvals(centered,check_finite=False)
    tolerance = float(np.finfo(s.dtype).eps*max(centered.shape)*s[0])
    return dict(rank=int((s>tolerance).sum()),upper_bound=min(len(stacked)-1,x.shape[-1]),
                tolerance=tolerance,sigma_min=float(s[-1]),sigma_max=float(s[0]))


def hard_sample(x, prompts, salt, w):
    chosen = route_indices(prompts,salt,w)
    return x[chosen,np.arange(len(chosen))],np.bincount(chosen,minlength=len(w)).tolist()


def fit_model(model, rows, ix):
    names = MODELS[model]
    source = {k:source_proof(model,k) for k in names}
    x = np.asarray([feature(model,n,rows)[ix] for n in names],dtype=np.float64)
    real = feature(None,'mjhq',rows)[ix].astype(np.float64)
    prompts = [rows[i]['prompt'] for i in ix]
    ranks, scores = {}, {}
    for w in simplex():
        key = route_key(w)
        support = tuple(np.flatnonzero(w).tolist())
        support_key = route_key(support)
        if support_key not in ranks:
            ranks[support_key] = rank_for_support(x,support)
        p = np.asarray(w)/sum(w)
        moment = mixture_terms(x,real,p)
        unique = 1 if len(support)==1 else len(TRAIN_SALTS)
        routed = []
        for salt in TRAIN_SALTS[:unique]:
            sample,counts = hard_sample(x,prompts,salt,w)
            routed.append(dict(terms=fid_terms(sample,real),counts=counts))
        first = routed[0]['terms']['fid']
        if len(support)==1:
            require(abs(first-moment['fid'])<1.e-8,'Pure-endpoint moment normalization changed')
            routed *= len(TRAIN_SALTS)
        mean = {k:float(np.mean([v['terms'][k] for v in routed])) for k in moment}
        scores[key] = dict(weights=list(w),multi=mean['fid'],single=first,moment=moment['fid'],
                           support=support_key,mean_hard_terms=mean,moment_terms=moment,
                           mean_hard_minus_moment=mean['fid']-moment['fid'],routes=routed)
    static = [route_key(w) for w in simplex() if max(w)==DENOMINATOR]
    selected = {k:min(scores,key=lambda w:scores[w][k]) for k in ('multi','single','moment')}
    selected['static'] = min(static,key=lambda w:scores[w]['single'])
    return dict(ordered_endpoints=list(names),sources=source,choices=selected,scores=scores,
                pooled_ranks=ranks,ordinary_rank_upper_bound=len(ix)-1,
                unique_train_hard_FIDs=len(static)+(len(scores)-len(static))*len(TRAIN_SALTS),
                unique_train_moment_FIDs=len(scores))


def verify_5000(model, data, real):
    names = MODELS[model]
    direct = {}
    for name in names[1:]:
        pair = paired_difference(data[name],data[names[0]],real)
        direct[name],direct[names[0]] = pair['candidate'],pair['control']
    result = {}
    for name,score in direct.items():
        published = read(ROOT/'results'/model/'test5000'/name/'metrics.json')['metrics']['fid']
        require(published['status']=='ok' and published['count']==5000 and abs(published['mean']-score)<.002,
                f'Published endpoint FID5000 changed for {model} {name}')
        result[name] = dict(cpu_clean_features=score,published=published['mean'],difference=score-published['mean'])
    return result


def evaluate_model(model, rows, ix, frozen):
    names = MODELS[model]
    data = {name:feature(model,name,rows) for name in names}
    reference = feature(None,'mjhq',rows)
    archived_5000 = verify_5000(model,data,reference)
    x = np.asarray([data[name][ix] for name in names])
    real = reference[ix]
    prompts = [rows[i]['prompt'] for i in ix]
    picks = frozen['choices']
    static_keys = [route_key(w) for w in simplex() if max(w)==DENOMINATOR]
    candidates = list(dict.fromkeys([*static_keys,*picks.values()]))
    salts, static = [], {}
    first_sample = {}
    for salt in TEST_SALTS:
        scores = {}
        for key in candidates:
            w = frozen['scores'][key]['weights']
            if key in static:
                scores[key] = static[key]
                continue
            sample,counts = hard_sample(x,prompts,salt,w)
            if salt==TEST_SALTS[0]:
                first_sample[key] = sample
            scores[key] = dict(fid=fid_terms(sample,real)['fid'],counts=counts)
            if max(w)==sum(w):
                static[key] = scores[key]
        salts.append(dict(salt=salt,scores=scores))
    pure_old = read(OLD_POLICY/model/'holdout.json')['realized_fids']
    require(all(abs(static[key]['fid']-pure_old[code])<1.e-6 for key,code in zip(static_keys[:2],('cluster_00','cluster_15'))),
            f'Previous two-arm assessment FID failed to reproduce for {model}')
    method = {}
    for label,key in picks.items():
        fids = [s['scores'][key]['fid'] for s in salts]
        method[label] = dict(choice=key,primary=fids[0],mean=float(np.mean(fids)),salt_sd=float(np.std(fids,ddof=1)),
                             minimum=min(fids),maximum=max(fids))
    pairs = {}
    for control in ('static','single','moment'):
        deltas = [r['scores'][picks['multi']]['fid']-r['scores'][picks[control]]['fid'] for r in salts]
        pairs[control] = dict(differences=deltas,mean=float(np.mean(deltas)),primary=deltas[0],wins=sum(v<0 for v in deltas))
    if picks['multi']==picks['static']:
        ci = dict(groups=6,seed=TEST_GROUP_SEED,group_size=len(ix)//6,count=len(ix),approximate_t95=[0.,0.],
                  delete_group_se=0.,leave_group_out_delta=[0.]*6,identical=True)
    else:
        ci = paired_sensitivity(first_sample[picks['multi']],first_sample[picks['static']],real,6,TEST_GROUP_SEED)
        ci.pop('omitted_indices')
        require(abs(ci['full']['difference']-pairs['static']['primary'])<1.e-8,'Paired interval primary mismatch')
    passed = all(pairs[k][stat]<0 for k in ('static','single') for stat in ('primary','mean'))
    return dict(methods=method,primary_salt=TEST_SALTS[0],per_salt=salts,primary_multi_minus_static_jackknife=ci,
                multi_minus=pairs,static_endpoints=static,historical_FID5000_check=archived_5000,promotion=passed)


def run(stage, output):
    rows = read(MANIFEST)
    train,test = data_roles(rows)
    registration = output/'protocol.json'
    protocol_data = protocol(rows)
    if stage=='register':
        freeze(registration,protocol_data)
        return
    require(read(registration)==protocol_data,'Unregistered or changed plan')
    selection = output/'selection.json'
    if stage=='fit':
        choices = {}
        for model in MODELS:
            choices[model] = fit_model(model,rows,train)
            print('fit',model,choices[model]['choices'],flush=True)
        freeze(selection,dict(protocol_sha256=digest(registration),models=choices))
        return
    sealed = read(selection)
    require(sealed['protocol_sha256']==digest(registration) and set(sealed['models'])==set(MODELS),
            'Both choices must be frozen before evaluation')
    results = {}
    for model in MODELS:
        results[model] = evaluate_model(model,rows,test,sealed['models'][model])
        print('assessed',model,results[model]['methods'],flush=True)
    freeze(output/'results.json',dict(selection_sha256=digest(selection),protocol_sha256=digest(registration),
                                      models=results,promotion=all(z['promotion'] for z in results.values())))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','fit','evaluate'))
    parser.add_argument('--output',type=Path,default=OUT)
    args = parser.parse_args()
    run(args.stage,args.output)
