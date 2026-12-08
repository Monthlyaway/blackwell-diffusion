"""Apply the frozen two-run FID policy on two disjoint, previously studied native image panels."""
from pathlib import Path

import numpy as np

import flux_repeat_expected_fid_fit as study
from flux_prompt_response import response
from paired_fid_sensitivity import paired_sensitivity
from search_fid_features import fid_terms
from verify_deployment_table import gaussian_fid

prior, ctx, repeat = study.prior, study.ctx, study.repeat
read, require, digest = study.read, study.require, study.digest


def measure(ids, images, text, old_t5_mask, two, one, seed):
    require(text.shape==(len(ids),4096) and len(set(ids))==len(ids),'Unpaired text')
    masks = dict(one=response(text,one['folded'])>0,two=response(text,two['folded'])>0,t5=np.array(old_t5_mask))
    arrays = dict(unit=images['unit'],high=images['challenger'])
    for name, mask in masks.items():
        require(mask.dtype==bool and mask.shape==(len(ids),),'Invalid mask')
        arrays[name] = np.where(mask[:,None],arrays['high'],arrays['unit'])
    real = images['reference']
    scores = {name:gaussian_fid(x,real) for name,x in arrays.items()}
    require(all(abs(fid_terms(x,real)['fid'] - scores[name])<1e-7 for name,x in arrays.items()),
            'Row kernel FID and unsquared SVD disagree')
    pairs = {name:paired_sensitivity(arrays['two'],x,real,groups=8,seed=seed)
             for name,x in arrays.items() if name!='two'}
    require(all(abs(r['full']['difference']-(scores['two']-scores[name]))<1e-7 for name,r in pairs.items()),
            'Differences changed')
    return dict(ids=ids,real_n=len(real),scores=scores,paired=pairs,
                masks={k:m.tolist() for k,m in masks.items()},high_count={k:int(m.sum()) for k,m in masks.items()},
                changes_vs_single=int((masks['two']!=masks['one']).sum()))


def main():
    two=read(study.OUT/'fit.json')
    one=read(study.single.OUT/'selection.json')
    require(two['protocol']==study.register() and one['ids']==two['ids'],'Wrong fit')
    rows,bank=repeat.generate('holdout',False)
    w,b,source=ctx.read_weights('schnell',full=False)
    require(source==two['checkpoint']==one['checkpoint'],'Wrong text projection')
    mean,projected,_,proof=ctx.gather('schnell',rows,w,b,source)
    origin=read(repeat.OUT/'holdout_routes.json')
    require(proof==origin['conditions'] and origin['ids']==[r['id'] for r in rows],'Different repeat holdout text')
    for head in (one,two):
        folded = response(mean,head['folded'])
        original = response(projected,head['projected'])
        require(np.allclose(folded,original,atol=1e-8,rtol=0) and np.array_equal(folded>0,original>0),
                'Native text folding changed hard routes')
    primary=measure(origin['ids'],bank,mean,origin['decisions']['prior_adaptive'],two,one,20261208)
    ids,bank,mean=prior.originals('holdout')
    previous=read(study.single.OUT/'development256.json')
    context=read(ctx.OUT/'routes_schnell.json')
    require(previous['ids']==context['ids']==ids and previous['selection']==digest(study.single.OUT/'selection.json'),
            'Wrong historical 256 panel')
    secondary=measure(ids,bank,mean,context['adaptive'],two,one,20261206)
    require(set(ids).isdisjoint(origin['ids']) and set(ids+origin['ids']).isdisjoint(two['ids']),
            'Repeated training or evaluation IDs')
    expected=read(repeat.OUT/'outcome.json')['scores']
    for key,upstream in [('unit','unit'),('high','challenger'),('t5','prior_adaptive')]:
        require(abs(primary['scores'][key]-expected[upstream])<1e-7,'Wrong primary donor FID')
    for key,upstream in [('unit','unit'),('high','high'),('one','rb'),('t5','t5')]:
        require(abs(secondary['scores'][key]-previous['scores'][upstream])<1e-7,'Wrong secondary donor FID')
    ctx.save(study.OUT/'development.json',dict(protocol=two['protocol'],fit=digest(study.OUT/'fit.json'),
             scoring=digest(Path(__file__)),primary128=primary,secondary256=secondary,
             native_generation_calls=0,latency=None))
    for res in (primary,secondary):
        print(len(res['ids']),res['scores'],res['changes_vs_single'],res['paired']['one']['approximate_t95'])


if __name__=='__main__':
    main()
