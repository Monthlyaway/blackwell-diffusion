"""Paired, stratified descriptive photometry statistics for the two original native FLUX runs."""
import numpy as np


ARMS = ('bf16','real','unit1','unit2','high1','high2')
COLUMNS = ('muR','muG','muB','varR','varG','varB','covRG','covRB','covGB',
           'clip0R','clip0G','clip0B','clip255R','clip255G','clip255B','sdR','sdG','sdB')
BLOCKS = {'mean3':slice(0,3),'contrast3':slice(15,18)}
DRAWS = 4096
SEED = 2026120811


def stratified_weights(categories, seed):
    """Give every category its observed count in every paired resampling of held prompts."""
    n = len(categories)
    rng = np.random.Generator(np.random.PCG64(seed))
    counts = np.empty((DRAWS,n),dtype=np.float64)
    for name in np.unique(categories):
        ix = np.flatnonzero(categories == name)
        m = len(ix)
        draws = rng.integers(m,size=(DRAWS,m))
        offsets = np.arange(DRAWS)[:,None]*m
        counts[:,ix] = np.bincount((draws+offsets).ravel(),minlength=DRAWS*m).reshape(DRAWS,m)
    return counts/n


def direction(mean):
    norm = np.linalg.norm(mean)
    return None if norm == 0 else mean/norm


def cosine(a,b):
    u,v = direction(a.ravel()), direction(b.ravel())
    return None if u is None or v is None else float(np.clip(np.dot(u,v),-1,1))


def geometry(delta, block):
    x,y = (delta[k][:,block] for k in ('unit1_minus_bf16','unit2_minus_bf16'))
    other = delta['avg_unit_minus_real'][:,block]
    rms = {k:float(np.sqrt(np.mean(np.sum(v[:,block]**2,axis=1)))) for k,v in delta.items()}
    per_row = [c for a,b in zip(x,y,strict=True) if (c := cosine(a,b)) is not None]
    repeat_rms = rms['unit2_minus_unit1']
    return dict(rms_l2=rms,teacher_to_repeat_rms_ratio={k:(rms[k]/repeat_rms if repeat_rms else None)
                for k in ('unit1_minus_bf16','unit2_minus_bf16','avg_unit_minus_bf16')},
                two_run_mean_bias_cosine=cosine(x.mean(0),y.mean(0)),two_run_stacked_cosine=cosine(x,y),
                two_run_within_prompt_cosine_mean=float(np.mean(per_row)) if per_row else None,
                two_run_within_prompt_cosine_n=len(per_row),
                avg_teacher_bias_to_real_bias_cosine=cosine((x+y).mean(0)/2,other.mean(0)))


def project(values, axis, categories, weights):
    if axis is None:
        return dict(mean=None,percentile95=None,omission_range=None,omit_category={})
    values = values@axis
    omit = {str(c):float(values[categories != c].mean()) for c in np.unique(categories) if np.any(categories != c)}
    return dict(mean=float(values.mean()),percentile95=np.quantile(weights@values,[.025,.975]).tolist(),
                omission_range=[min(omit.values()),max(omit.values())] if omit else None,omit_category=omit)


def held_geometry(delta, block, train, held, categories, weights):
    observed = {name:values[held,block] for name,values in delta.items()}
    train_mean = delta['avg_unit_minus_bf16'][train,block].mean(0)
    axis = direction(train_mean)
    describe = lambda u:None if u is None else u.tolist()
    controls = {}
    for first, second in [('unit1','unit2'),('unit2','unit1')]:
        v = direction(delta[first+'_minus_bf16'][train,block].mean(0))
        heldout = observed[second+'_minus_bf16']
        controls[first+'_to_'+second] = dict(direction=describe(v),
                 held_mean_projection=project(heldout,v,categories,weights),
                 cosine_to_held_mean=None if v is None else cosine(v,heldout.mean(0)))
    return dict(train_mean=train_mean.tolist(),train_norm=float(np.linalg.norm(train_mean)),direction=describe(axis),
                held_projections={k:project(v,axis,categories,weights) for k,v in observed.items()},
                held_cosines={k:(cosine(axis,v.mean(0)) if axis is not None else None) for k,v in observed.items()},
                single_run_controls=controls)


def summarize(banks, categories, split):
    """Fit each oriented unit-minus-BF16 direction on one split and evaluate only on its opposite."""
    if set(banks) != set(ARMS):
        raise ValueError('Expected BF16, real and both independently rendered unit and high arms')
    values = {k:np.asarray(banks[k]) for k in ARMS}
    cats, split = np.asarray(categories), np.asarray(split)
    n = len(cats)
    if (any(x.shape != (n,18) or x.dtype != np.float64 or not np.isfinite(x).all() for x in values.values())
            or n != 128 or cats.shape != (n,) or not all(isinstance(c,str) and c for c in cats)
            or split.shape != (n,) or split.dtype.kind not in 'iu' or set(split.tolist()) != {0,1}):
        raise ValueError('Use aligned finite 128x18 FP64 arrays, category labels and two integer split labels')
    x,y,teacher = (values[k] for k in ('unit1','unit2','bf16'))
    avg = (x+y)/2
    delta = dict(unit1_minus_bf16=x-teacher,unit2_minus_bf16=y-teacher,unit2_minus_unit1=y-x,
                 avg_unit_minus_bf16=avg-teacher,avg_unit_minus_real=avg-values['real'],
                 high1_minus_unit1=values['high1']-x,high2_minus_unit2=values['high2']-y)
    weights = stratified_weights(cats,SEED)
    whole = {}
    for k,v in delta.items():
        bounds = np.quantile(weights@v,[.025,.975],axis=0)
        whole[k] = dict(mean=v.mean(0).tolist(),lower95=bounds[0].tolist(),upper95=bounds[1].tolist(),
                        rms=np.sqrt(np.mean(v**2,axis=0)).tolist())
    by_cat = {}
    for c in np.unique(cats):
        ix = cats==c
        by_cat[str(c)] = dict(n=int(ix.sum()),mean={k:v[ix].mean(0).tolist() for k,v in delta.items()})
    crossfit = []
    for hold in (0,1):
        held = split==hold
        hcat = cats[held]
        w = stratified_weights(hcat,SEED+hold)
        entry = dict(train_half=1-hold,held_half=hold,seed=SEED+hold,n_train=int((~held).sum()),n_held=int(held.sum()),
                     held_category_counts={str(c):int((hcat==c).sum()) for c in np.unique(hcat)})
        for key,block in BLOCKS.items():
            entry[key] = held_geometry(delta,block,~held,held,hcat,w)
        crossfit.append(entry)
    return dict(n=n,columns=list(COLUMNS),whole18=whole,category_means=by_cat,
                geometry={key:geometry(delta,block) for key,block in BLOCKS.items()},crossfit=crossfit,
                uncertainty=dict(draws=DRAWS,whole_seed=SEED,method='NumPy PCG64 paired prompt resampling within '
                  'each observed category, keeping category counts fixed; linear 2.5/97.5 percentile intervals. '
                  'Within each panel all features, arms, projections and controls share the same resampled rows. '
                  'Omissions remove one category entirely; directions stay fixed. The two main axes are specified '
                  'in advance. Each held projection uses only the opposite half to choose direction, with a '
                  'null axis if its training mean vector is exactly zero. These are descriptive, pointwise '
                  'intervals conditional on the observed categories, training directions and rendering runs, '
                  'without multiplicity correction. The BF16 arm has a single realization.'),
                units='Mean3 uses normalized RGB channel means; contrast3 uses within-image channel SD. RMS L2 '
                      'is sqrt(mean over prompts of the squared three-channel Euclidean norm). Native increments '
                      'are oriented quantized minus BF16. A positive held avg-unit-minus-real projection means '
                      'a sufficiently small move opposite the trained axis would reduce the corresponding '
                      'projected mean discrepancy from real images. No image transformation or FID is evaluated.')
