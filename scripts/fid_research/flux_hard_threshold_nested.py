"""Nested training-only sensitivity of a deterministic expected-FID gain threshold."""
from pathlib import Path

import numpy as np

from flux_policy_rb_math import optimize, routed
from flux_prompt_response import folds, response
from pixart_poll_winner import store_result
from sana_budget_fid_math import FixedReference
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import digest, read, require


def subset(images, take):
    return {k:images[k][take] for k in ('unit','challenger')}


def bound(reference, images):
    return reference.bind(np.vstack((images['unit'],images['challenger'])))


def calibrate(images, text, labels, outer, reference, seed, options, cut):
    """Fit three inner heads, then tune on their out-of-fold scores within this outer training set."""
    n = len(text)
    inner_labels = sorted(set(range(4)) - {outer})
    require(sorted(set(labels.tolist())) == inner_labels and len(labels) == n
            and all(np.sum(labels == k) == n//3 for k in inner_labels)
            and len(images) == 2 and all(len(data[k]) == n for data in images for k in ('unit','challenger')),
            'Outer training subset must contain three equal inner groups and two paired native runs')
    inner_logits = np.full(n,np.nan)
    audit = []
    for inner in inner_labels:
        train = labels != inner
        test = labels == inner
        lo = np.arange(train.sum())
        physical = bound(reference,subset(images[0],train))
        run_seed = seed+100+4*outer+inner
        head, stats = optimize(physical,lo,lo+len(lo),text[train],run_seed,**options)
        inner_logits[test] = response(text[test],head)
        audit.append(dict(inner=inner,seed=run_seed,train=np.flatnonzero(train).tolist(),test=np.flatnonzero(test).tolist(),
                          final=stats['final'],trace=stats['trace']))
    require(np.isfinite(inner_logits).all(), 'Missing inner cross-fitted logits')
    lo = np.arange(n)
    banks = [bound(reference,data) for data in images]
    choice = cut(inner_logits,lo,lo+n,banks)
    mask = inner_logits > choice['threshold']
    scores = [routed(bank,lo,lo+n,mask) for bank in banks]
    return dict(threshold=choice['threshold'],inner_search=choice,inner_logits=inner_logits.tolist(),
                inner_mask=mask.tolist(),inner_fit=audit,inner_selected_scores=scores)


def evaluate(mask, models, images, real):
    lo = np.arange(len(mask))
    first = [routed(bank,lo,lo+len(lo),mask) for bank in models]
    independent = [gaussian_fid(np.where(mask[:,None],data['challenger'],data['unit']),real) for data in images]
    require(np.allclose(first,independent,atol=1e-7,rtol=0), 'Full bank Gaussian FID disagrees with Gram FID')
    return dict(per_run=first,mean=float(np.mean(first)),independent_svd=independent,high_count=int(mask.sum()))


def main():
    import flux_hard_threshold as fit
    protocol, selection = fit.OUT/'protocol.json', fit.OUT/'selection.json'
    require(protocol.is_file() and selection.is_file(), 'Wait for the frozen training protocol and calibrated threshold')
    protoc_sha = digest(protocol)
    reg, selected = read(protocol), read(selection)
    require(selected['protocol'] == protoc_sha, 'Changed frozen threshold or fit protocol')
    sources = reg['sources']
    original = fit.single.OUT/'selection.json'
    checked = [Path(fit.__file__),Path(fit.prior.__file__),Path(optimize.__code__.co_filename),
               Path(gaussian_fid.__code__.co_filename),fit.ctx.REAL,fit.ctx.TRAIN,
               fit.ctx.OUT/'portable_schnell_train.json',fit.repeat.OUT/'train_generation.json',fit.prior.DONOR/'train_sources.json']
    require(reg['nesting'] and sources[str(original.relative_to(fit.ROOT))] == selected['source'] == digest(original)
            and all(sources[str(p.resolve().relative_to(fit.ROOT))] == digest(p) for p in checked),
            'Different registered one-run slope, physical training sources or threshold search')
    ids, text, images, real, models, one = fit.data()
    n = len(ids)
    labels = folds(ids)
    logits = np.asarray(one['oof_logits'],np.float64)
    require(one['ids'] == ids and one['folds'] == labels.tolist() and n == 128 and logits.shape == (128,)
            and selected['ids'] == ids and selected['oof_logits'] == logits.tolist()
            and np.isfinite(logits).all() and len(real) == 2500, 'Different one-run inner source, outer folds or real set')
    # Each calibrate call receives only its 96 outer training images/texts. The 64-row fit
    # constructs its own run-one Gram matrices and recomputes the warm-start FID credits and PCA.
    mask = np.empty(n,dtype=bool)
    reference = FixedReference(real)
    foldwise = []
    for outer in range(4):
        train, test = np.flatnonzero(labels != outer), np.flatnonzero(labels == outer)
        prev = one['fold_fits'][outer]
        require(prev['fold'] == outer and prev['train_indices'] == train.tolist() and len(train) == 96 and len(test) == 32,
                'Stored outer-held logits were not fitted on the complementary 96')
        spec = calibrate([subset(data,train) for data in images],text[train],labels[train],outer,reference,
                         fit.prior.SEED,fit.prior.OPTIONS,fit.cut)
        mask[test] = logits[test] > spec['threshold']
        foldwise.append(dict(outer=outer,train_indices=train.tolist(),test_indices=test.tolist(),**spec))
        print('Nested fold',outer,'threshold',spec['threshold'],'high',int(mask[test].sum()),flush=True)
    naive = logits > selected['threshold']
    zero = logits > 0
    require(selected['oof_mask'] == naive.tolist() and one['masks']['rb_oof'] == zero.tolist(),
            'Naive or original zero threshold selected different rows')
    measured = {k:evaluate(m,models,images,real) for k,m in [('nested',mask),('naive',naive),('zero',zero)]}
    for name,key in [('naive','oof_scores'),('zero','zero_oof_scores')]:
        require(np.allclose(measured[name]['per_run'],selected[key],atol=1e-7,rtol=0),'Different measured '+name+' route')
    comparisons = {}
    for control in ('naive','zero'):
        differences = np.subtract(measured['nested']['per_run'],measured[control]['per_run'])
        comparisons['nested_minus_'+control] = dict(per_run=differences.tolist(),mean=float(differences.mean()))
    store_result(fit.OUT/'nested.json',dict(protocol=protoc_sha,selection=digest(selection),single=digest(original),
                 implementation=digest(Path(__file__)),
                 n=n,real_n=len(real),ids=ids,folds=labels.tolist(),outer_oof_logits=logits.tolist(),foldwise=foldwise,
                 scores=measured,comparisons=comparisons,masks=dict(nested=mask.tolist(),naive=naive.tolist(),zero=zero.tolist()),
                 scope='Each outer group reuses its frozen original one-run 96-row slope. Its threshold is calibrated '
                       'on three 64-row slopes, predicted out of fold within those 96, on both physical runs. The decision '
                       'uses raw logits with no centering on outer rows. Nested minus naive includes threshold-selection '
                       'optimism, reduced sample size and the 64/96-row margin-scale change. Each reported FID uses all '
                       '128 routed physical features of one run against the same disjoint real2500.'))
    print('Nested hard-route image FIDs',measured,'contrasts',comparisons,flush=True)


if __name__ == '__main__':
    main()
