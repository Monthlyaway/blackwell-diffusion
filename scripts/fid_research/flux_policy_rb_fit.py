"""On-policy expected empirical image FID for original FLUX.1-schnell custom rank32 gain routes."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import flux_context_gain as ctx
import flux_gain_permutation_fid as archive
from flux_context_evaluate import paired_panels
from flux_prompt_response import folds, predict, response
from flux_policy_rb_math import mc_expected, optimize, routed, switch_costs
from sana_budget_fid_math import FixedReference
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import digest, read, require

ROOT = ctx.ROOT
OUT = ROOT/'results/flux/policy_expected_fid_v1'
DONOR = ctx.DONOR['schnell']
SEED = 2026120807
OPTIONS = dict(steps=40,contexts=4,coordinates=12,dims=6,penalty=.04,rate=.06)


def register():
    p = OUT/'protocol.json'
    files = [Path(__file__),Path(__file__).with_name('flux_policy_rb_math.py'),Path(archive.__file__),
             Path(__file__).with_name('flux_prompt_response.py'),Path(__file__).with_name('sana_budget_fid_math.py'),
             ctx.REAL,ctx.REAL.parent/'manifest.json',ctx.TRAIN,ctx.PANELS['schnell'],
             ctx.OUT/'selection.json', ctx.OUT/'schnell_train_projected.npz',ctx.OUT/'portable_schnell_train.json',
             DONOR/'train_features.npz',DONOR/'train_sources.json',DONOR/'selection.json',
             ROOT/'results/fid_protocol/verification2000.json']
    if not p.exists():
        require(not any((ROOT/'results/flux'/folder/'confirmation.json').exists()
                        for folder in ('extended_supervisor_holdout','prospective_supervisors_v1')),
                '2000 outcome available before preregistration')
    ctx.timestamp(p,'registered_utc',dict(sources={str(f.relative_to(ROOT)):digest(f) for f in files},
        model='FLUX.1-schnell original Nunchaku runtime, custom SVD32 unit vs feedforward UP gain 1.0625',
        training='128 archived paired 1024x1024 ordinary native PNGs per endpoint and 2500 disjoint old real images. '
                 'Actual full-bank Gaussian image FID forms every policy query. Fresh GPU renders are unnecessary. '
                 'Use the previously verified fixed-real Gram and independently check complete scores by factor SVD.',
        diagnostic='Before fitting measure signed F(high,m_-i)-F(unit,m_-i) for every prompt with other rows fixed '
                   'to all-unit, all-high, existing full-fit T5 route and eight random routes half-high within category '
                   '(nearest integer with odd counts rounded up). Preserve individual signatures. Fit only if at least '
                   '8% of prompts change preference between T5 and one static context, or mean T5 vs random flip rate '
                   'reaches 8%. Continuous directional cost and rank correlations are also reported.',
        method='Minimize E_m[FID(one realized endpoint image per prompt; fixed real bank)] plus .04/2 squared '
               'distance to baseline weights. Use independent Bernoulli draws from the current text policy. For each '
               'random coordinate and sampled context, exactly integrate that coordinate using its measured full-bank '
               'high-minus-unit FID times p*(1-p)*text. Average independently sampled contexts, scale by N/K for '
               'uniform coordinates without replacement. No weighted image covariance or regression target in the updates.',
        fit='Fit only each training subset: 6 centered, unit-RMS T5 projection principal components and an additional '
            'direction initialized from the previous endpoint-credit ridge refit on those same rows. At initialization '
            'logit=-prior_cost/std(prior_cost). Adam 40 steps at .06, four independent masks and 12 coordinates '
            'per mask, fixed .04 proximal penalty to the warm start on slopes and intercept. No hyperparameter grid. '
            'Four folds of 96 fit/32 validation for OOF hard decisions, plus one fit on 128 for deployment. '
            'Always freeze final (40th) step. Strictly positive logit chooses high, zero chooses unit.',
        selection='Prospective policy is the single final all-128 head if the prespecified training diagnostic qualifies. '
                  'OOF and reused 256 are development, no tuning or selection on 256. Report all hard FIDs and '
                  'separate common-random-number Monte Carlo expectations of the fit-only stochastic policy with 128 draws.',
        confirmation='Freeze final policy before any new 2000 FID. Apply to verification2000 conditioning, score actual '
                     'routed paired donor ordinary images against its 2000 matched real JPEGs. Compare unit, high, '
                     'old T5 and CLIP, report paired t95 with 10 equal deletion groups (seed 20261207). Trigger optional '
                     'fresh timed ordinary implementation only if routed FID2000 strictly improves on both static gain '
                     'endpoints and old T5. This CPU route analysis has no measured deployment latency.',
        options=OPTIONS,seed=SEED,confirmation_panel='results/fid_protocol/verification2000.json'))


def originals(split):
    ids,bank = archive.input_bank('schnell',split)
    sources = read(DONOR/(split+'_sources.json'))
    for row in sources['rows']:
        require(all(digest(ROOT/img['image']) == img['image_sha256'] for img in row['images'].values()),
                'Changed underlying native PNG or reference JPEG')
    x = archive.text_matrix('schnell',split,ids,bank)
    return ids,bank,x


def training():
    ids,bank,x = originals('train')
    with np.load(ctx.REAL,allow_pickle=False) as z:
        real = z['features']
    require(real.shape == (2500,2048) and np.isfinite(real).all(), 'Wrong large real reference')
    op = FixedReference(real).bind(np.vstack((bank['unit'],bank['challenger'])))
    t5 = read(ctx.OUT/'selection.json')['models']['schnell']
    require(t5['fit']['folds'] == folds(ids).tolist(), 'Different T5 control folds')
    return ids,bank,x,real,op,t5


def routes_from_categories(categories):
    rng = np.random.default_rng(SEED)
    for _ in range(8):
        mask = np.zeros(len(categories),bool)
        for cat in sorted(set(categories)):
            indices = np.flatnonzero(np.asarray(categories)==cat)
            mask[rng.permutation(indices)[:(len(indices)+1)//2]] = True
        yield mask


def diagnostic():
    register()
    ids,images,x,real,bank,old = training()
    prompt_rows = read(ctx.TRAIN)
    require(ids == [r['id'] for r in prompt_rows], 'Wrong training row ordering')
    low = np.arange(len(ids))
    high = low+len(ids)
    contexts = dict(unit=np.zeros(len(ids),bool),high=np.ones(len(ids),bool),t5=predict(old['fit']['model'],x))
    for i,m in enumerate(routes_from_categories([r['category'] for r in prompt_rows])):
        contexts['balanced_'+str(i)] = m
    values = {}
    for key,mask in contexts.items():
        score,cost = switch_costs(bank,low,high,mask)
        require(abs(score-gaussian_fid(np.where(mask[:,None],images['challenger'],images['unit']),real))<1e-7,
                'Independent Gaussian FID disagrees with physical switch-cost base')
        values[key] = dict(fid=score,high=int(mask.sum()),mask=mask.tolist(),cost=cost.tolist(),high_preferred=int((cost<0).sum()))
    t5cost = np.array(values['t5']['cost'])
    for k,r in values.items():
        c = np.array(r['cost'])
        r['spearman_vs_t5'] = float(spearmanr(c,t5cost).statistic)
        r['preference_flips_vs_t5'] = int(((c<0)!=(t5cost<0)).sum())
        r['mean_abs_change_vs_t5'] = float(np.abs(c-t5cost).mean())
    balance = [v['preference_flips_vs_t5']/len(ids) for k,v in values.items() if k.startswith('balanced_')]
    flips = [values[k]['preference_flips_vs_t5']/len(ids) for k in ('unit','high')]
    eligible = bool(max(*flips,np.mean(balance)) >= .08)
    ctx.save(OUT/'diagnostic.json',dict(protocol=digest(OUT/'protocol.json'),ids=ids,n=len(ids),reference_n=len(real),
             decision=eligible,balanced_mean_preference_flip_fraction=float(np.mean(balance)),contexts=values))
    print('Context high-minus-unit image FID costs', {k:(v['fid'],v['preference_flips_vs_t5']) for k,v in values.items()},
          'fit eligible',eligible,flush=True)


def mixed_scores(bank,low,high,routes):
    return {k:routed(bank,low,high,mask) for k,mask in routes.items()}


def fit():
    register()
    obs = read(OUT/'diagnostic.json')
    root = dict(protocol=digest(OUT/'protocol.json'),diagnostic=digest(OUT/'diagnostic.json'))
    require(obs['protocol'] == root['protocol'], 'Unbound diagnostic')
    if not obs['decision']:
        ctx.save(OUT/'selection.json',dict(**root,eligible=False))
        return
    if not (OUT/'selection.json').exists():
        require(not any((ROOT/'results/flux'/folder/'confirmation.json').exists()
                        for folder in ('extended_supervisor_holdout','prospective_supervisors_v1')), '2000 already scored')
    ids,images,x,real,bank,old = training()
    n = len(ids)
    lo = np.arange(n)
    hi = lo+n
    groups = folds(ids)
    oof = np.empty(n)
    diagnostics = []
    for k in range(4):
        take = groups!=k
        head,stats = optimize(bank,lo[take],hi[take],x[take],SEED+1+k,**OPTIONS)
        oof[~take] = response(x[~take],head)
        diagnostics.append(dict(fold=k,train_indices=lo[take].tolist(),parameters=stats['final'],trace=stats['trace']))
    head,stats = optimize(bank,lo,hi,x,SEED+5,**OPTIONS)
    expected = mc_expected(bank,lo,hi,{a:np.asarray(stats[k]) for a,k in
            [('initial','initial_probability'),('learned','final_probability')]},SEED+6)
    w,b,info = ctx.read_weights('schnell',full=False)
    require(info == old['checkpoint'], 'Changed native shared text projection')
    folded = ctx.fold_model(w.double().numpy(),b.double().numpy(),head)
    clip = read(DONOR/'selection.json')['local']
    routes = dict(unit=np.zeros(n,bool),high=np.ones(n,bool),prior_t5_oof=np.array(old['fit']['oof_predicted_cost'])<0,
                  prior_clip_oof=np.array(clip['oof_predicted_cost'])<0,rb_oof=oof>0,
                  prior_t5_full=predict(old['fit']['model'],x),rb_full=response(x,head)>0)
    scores = mixed_scores(bank,lo,hi,routes)
    for name,mask in routes.items():
        require(abs(scores[name]-gaussian_fid(np.where(mask[:,None],images['challenger'],images['unit']),real))<1e-7,
                'Different independent hard-routing FID')
    require(abs(scores['prior_t5_oof']-old['fit']['oof_scores']['adaptive'])<1e-7 and
            abs(scores['prior_t5_full']-obs['contexts']['t5']['fid'])<1e-7,'Different T5 geometry/labels')
    result = dict(**root,eligible=True,ids=ids,projected=head,folded=folded,checkpoint=info,folds=groups.tolist(),
                  scores_against_real2500=scores,high_counts={k:int(v.sum()) for k,v in routes.items()},
                  routes={k:v.tolist() for k,v in routes.items()},oof_logits=oof.tolist(),fullfit=stats,
                  fold_fits=diagnostics,fit_expected_fid=expected,options=OPTIONS,seed=SEED)
    ctx.save(OUT/'selection.json',result)
    print('Development FID128/real2500',scores,'training stochastic MC',expected,flush=True)


def development():
    register()
    selection = read(OUT/'selection.json')
    require(selection['protocol']==digest(OUT/'protocol.json') and selection['diagnostic']==digest(OUT/'diagnostic.json'),
            'Unbound hard policy')
    if not selection['eligible']:
        return
    ids,bank,mean = originals('holdout')
    require(set(ids).isdisjoint(selection['ids']), 'Development prompt overlap')
    past = read(ctx.OUT/'routes_schnell.json')
    require(past['ids'] == ids and past['selection'] == digest(ctx.OUT/'selection.json'), 'Changed archived T5 decisions')
    mask = response(mean,selection['folded'])>0
    routes = dict(rb=mask,t5=np.array(past['adaptive']),clip=np.array(past['clip_adaptive']))
    arrays = {k:bank[a] for k,a in [('unit','unit'),('high','challenger'),('official','official')]}
    arrays.update({k:np.where(m[:,None],bank['challenger'],bank['unit']) for k,m in routes.items()})
    from paired_fid_sensitivity import paired_sensitivity
    scores = {k:gaussian_fid(v,bank['reference']) for k,v in arrays.items()}
    pairs = {a:paired_sensitivity(arrays['rb'],v,bank['reference'],groups=8,seed=20261206) for a,v in arrays.items() if a!='rb'}
    require(all(abs(val['full']['difference']-(scores['rb']-scores[k]))<1.e-7 for k,val in pairs.items()),
            'Wrong paired development direction')
    ctx.save(OUT/'development256.json',dict(selection=digest(OUT/'selection.json'),n=len(ids),source=digest(DONOR/'holdout_sources.json'),
             text=digest(ctx.OUT/'portable_schnell_holdout.json'),ids=ids,rb_high=mask.tolist(),scores=scores,
             high_counts={k:int(r.sum()) for k,r in routes.items()},rb_vs_t5_disagreements=int((mask!=routes['t5']).sum()),
             paired_rb_minus_comparators=pairs,role='Historical development, matched real256, fixed fit parameters'))
    print('Historical development FID256',scores,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('register','diagnostic','fit','development'))
    args=parser.parse_args()
    {'register':register,'diagnostic':diagnostic,'fit':fit,'development':development}[args.stage]()
