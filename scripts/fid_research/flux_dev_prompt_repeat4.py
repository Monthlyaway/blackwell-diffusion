"""Measure how four actual same-seed native FLUX-dev repeat images perturb FID supervision."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from blackwell_quant.evaluation import ImageEvaluator
import flux_dev_repeat_features as repeats
from flux_dev_prompt_repeat4_register import BASE, DONOR, OUT, PRIOR, REAL, ROOT, SEARCH, SHARED, TRAIN, VALID, register
import flux_prompt_response as policy
from flux_schnell_prompt_verify import fit_check
from pixart_poll_winner import store_result
from sana_mjhq_channel_optimizer import save_bank
from verify_flux_prompt_gain import digest, open_bank, read, require


def array_hash(x):
    return sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def compare_fit(actual,other):
    require(actual['winner']==other['winner'] and actual['folds']==other['folds'] and
            actual['oof_challenger_count']==other['oof_challenger_count'],'Different reconstructed decisions')
    pairs = [(actual[k],other[k]) for k in ('oof_predicted_cost','symmetrized_cost','forward_delta','reverse_delta')]
    pairs += [(actual['model'][k],other['model'][k]) for k in ('weights','intercept')]
    pairs += [(actual['oof_scores'][k],other['oof_scores'][k]) for k in ('unit','challenger','adaptive')]
    error = max(np.max(np.abs(np.asarray(a)-b)) for a,b in pairs)
    require(error < 1e-7 and np.array_equal(np.asarray(actual['oof_predicted_cost'])<0,
            np.asarray(other['oof_predicted_cost'])<0),'Original native fit differs from published')
    return float(error)


def physical_rows(ids,bank):
    rows = read(TRAIN)
    design = read(SEARCH/'design.json')
    subset = rows[:4]
    historical = read(PRIOR/'result.json')
    audit = read(PRIOR/'input_audit.json')
    require([r['id'] for r in rows] == ids and historical['manifest_ids'] == ids[:4]
            and digest(TRAIN)==design['search']['sha256'] and historical['seeds']==[r['seed'] for r in subset]
            and audit['original_repeat_measurement']==digest(PRIOR/'result.json')
            and audit['two_entrypoints_verified_against_recorded_source'] and not audit['stochastic_sampling']
            and audit['official_unit_weights_cpu']['tensors']==304
            and audit['official_unit_weights_cpu']['bitwise_changed_elements']==0,
            'Different recorded native model, settings, seeds or weights')
    origin = SEARCH/'official/search/a1.000000000_f1.000000000'
    smoke = repeats.native_inputs('native',subset,design)
    require(read(origin/'manifest.json')==rows and read(origin/'config.json')['gains']==[1.,1.]
            and read(origin/'config.json')['control']=='official' and digest(smoke/'config.json')==historical['native_smoke_config'],
            'Different historical native panels or gains')
    for r,record in zip(subset,audit['rows'],strict=True):
        require((record['id'],record['seed'])==(r['id'],r['seed']) and record['noise_equal'] and
                record['embedding_predates_both'] and digest(ROOT/record['embedding_file'])==record['embedding_sha256']
                and record['prompt_utf8_sha256']==sha256(r['prompt'].encode()).hexdigest(), 'Different input provenance')
    donor_rows=read(DONOR/'train_sources.json')['rows']
    ev=ImageEvaluator(device='cpu',batch_size=4)
    asset=digest(ev.assets/'inception-2015-12-05.pt')
    require(asset==design['feature_policy']['extractor_sha256'],'Inception checkpoint differs')
    proof, extracted={},{}
    for name, folder, historical_arm in [('original',origin,'center'),('repeat',smoke,'native_smoke')]:
        paths=repeats.paths(folder,subset)
        hashes=[digest(p) for p in paths]
        require(hashes==historical['arms'][historical_arm]['image_hashes'],'PNG hashes differ')
        if name=='original':
            require(hashes==[r['images']['unit']['image_sha256'] for r in donor_rows[:4]]
                    and all(Path(r['images']['unit']['image'])==p.relative_to(ROOT)
                        for r,p in zip(donor_rows[:4],paths,strict=True)), 'Donor unit images differ')
        features=ev.fid_features(paths)
        require(features.shape==(4,2048) and features.dtype==bank['unit'].dtype and np.isfinite(features).all(),
                'Different CPU feature layout')
        extracted[name]=features
        proof[name]=[dict(id=r['id'],seed=r['seed'],path=str(p.relative_to(ROOT)),image_sha256=sha,
                          feature_sha256=array_hash(x)) for r,p,sha,x in zip(subset,paths,hashes,features,strict=True)]
    # The upstream extractor used batches of eight for full-bank originals and four for smoke.
    # Record that numerical bridge without constraining this paired same-batch-size experiment.
    differences=extracted['repeat'].astype(float)-extracted['original']
    observed=np.linalg.norm(differences,axis=1)
    info=dict(inception_checkpoint=asset,extractor_device='cpu',batch=4,torch_threads=torch.get_num_threads(),
              arm_rows=proof,prior_audit=digest(PRIOR/'input_audit.json'),prior_repeat=digest(PRIOR/'result.json'),
              repeat_l2=observed.tolist(),previous_repeat_l2=historical['arms']['native_smoke']['inception_l2_by_row'],
              original_gpu_cpu_four_max_abs=float(np.max(np.abs(bank['unit'][:4]-extracted['original']))))
    return extracted,info


def common_text(ids):
    routes=read(SHARED/'routes.json')
    # Open only the ID and CLIP fields in the archive. No held-out generated or real image features enter this study.
    with np.load(SHARED/'holdout_features.npz',allow_pickle=False) as f:
        held_ids,clip=f['ids'].tolist(),f['pooled_clip']
    shared=routes['shared_holdout_clip']
    require(len(held_ids)==len(set(held_ids))==len(clip)==shared['exact_rows']==256 and
            held_ids==routes['ids'] and not set(held_ids).intersection(ids)
            and array_hash(clip)==shared['dev_sha256']==shared['schnell_sha256']
            and clip.shape==(256,768) and np.isfinite(clip).all(), 'Changed held-out shared CLIP input')
    return held_ids,clip


def overlay(unit,replacements):
    require(unit.ndim==2 and replacements.shape==(4,unit.shape[1]) and replacements.dtype==unit.dtype
            and len(unit)>4 and np.isfinite(replacements).all(), 'Unexpected native replacement rows')
    result=unit.copy()
    result[:4]=replacements
    return result


def delta_summary(a,b):
    a,b=np.asarray(a),np.asarray(b)
    d=b-a
    return dict(n=len(d),mean=float(d.mean()),mean_absolute=float(np.abs(d).mean()),
                median_absolute=float(np.median(np.abs(d))),max_absolute=float(np.abs(d).max()),
                sign_flips=int(((a<0)!=(b<0)).sum()))


def routed(fit,text):
    adaptive=policy.predict(fit['model'],text)
    if fit['winner']=='adaptive':
        return adaptive,adaptive
    require(fit['winner'] in ('unit','challenger'),'Unknown selected config')
    return adaptive,np.full(len(text),fit['winner']=='challenger',dtype=bool)


def compare_masks(a,b):
    return dict(n=len(a),original_high=int(a.sum()),repeat_high=int(b.sum()),
                unit_to_high=int((~a&b).sum()),high_to_unit=int((a&~b).sum()),
                disagreement=int(np.count_nonzero(a!=b)),changed_indices=np.flatnonzero(a!=b).tolist())


def compare(arms,held):
    a,b=arms['original'],arms['repeat']
    require(a['folds']==b['folds'],'Different cross-fit folds')
    oofa,oofb=(np.asarray(fit['oof_predicted_cost'])<0 for fit in (a,b))
    helda,sela=routed(a,held)
    heldb,selb=routed(b,held)
    result=dict(oof=compare_masks(oofa,oofb),held_adaptive=compare_masks(helda,heldb),
                held_selected=compare_masks(sela,selb),winner=[a['winner'],b['winner']],
                scores={k:dict(original=a['oof_scores'][k],repeat=b['oof_scores'][k],
                                delta=b['oof_scores'][k]-a['oof_scores'][k]) for k in a['oof_scores']})
    for key in ('symmetrized_cost','forward_delta','reverse_delta','oof_predicted_cost'):
        x,y=np.asarray(a[key]),np.asarray(b[key])
        result[key]=dict(first4_original=x[:4].tolist(),first4_repeat=y[:4].tolist(),
                         first4_delta=(y-x)[:4].tolist(),first4=delta_summary(x[:4],y[:4]),
                         remaining124=delta_summary(x[4:],y[4:]))
    return result


def inputs():
    original=read(DONOR/'selection.json')
    require(original['protocol']==digest(DONOR/'protocol.json') and read(DONOR/'protocol.json')['plan']['real2500']==digest(REAL),
            'Different original real reference or fitting protocol')
    ids,bank=open_bank('train',original['sources'])
    with np.load(REAL,allow_pickle=False) as f:
        real=f['features']
    return original,ids,bank,real


def run():
    register()
    require(torch.get_num_threads()<=3,'CPU thread budget exceeded')
    frozen,ids,bank,real=inputs()
    original=policy.fit(bank['pooled_clip'],bank['unit'],bank['challenger'],real,ids)
    bridge_error=compare_fit(original,frozen)
    extracted,proof=physical_rows(ids,bank)
    held_ids,held=common_text(ids)
    require(held_ids==[r['id'] for r in read(VALID)] and np.array_equal(
        policy.predict(original['model'],held),read(SHARED/'routes.json')['dev_adaptive']), 'Different text-only panel')
    fits={}
    identities={}
    for name,values in extracted.items():
        unit=overlay(bank['unit'],values)
        identities[name]=dict(four_unit=array_hash(unit[:4]),unit_remainder=array_hash(unit[4:]),
                              challenger=array_hash(bank['challenger']),clip=array_hash(bank['pooled_clip']),
                              fixed_real=array_hash(real))
        fits[name]=policy.fit(bank['pooled_clip'],unit,bank['challenger'],real,ids)
    require(all(identities['original'][k]==identities['repeat'][k] for k in ('unit_remainder','challenger','clip','fixed_real')),
            'Matched bank identity failure')
    archive=OUT/'cpu_four_features.npz'
    save_bank(archive,ids=np.array(ids[:4]),**extracted)
    report=dict(protocol=digest(OUT/'protocol.json'),implementation=digest(Path(__file__)),original_selection=digest(DONOR/'selection.json'),
                features=digest(archive),physical=proof,bank_identity=identities,held_text_sha256=array_hash(held),
                held_ids_sha256=sha256('\n'.join(held_ids).encode()).hexdigest(),folds=original['folds'],
                original_reconstruction_maximum_error=bridge_error,fits=fits,
                original_gpu_scores=original['oof_scores'],comparison=compare(fits,held))
    store_result(OUT/'result.json',report)
    print(json.dumps(report['comparison'],indent=2))


def verify():
    data=read(OUT/'result.json')
    p=OUT/'protocol.json'
    require(data['protocol']==digest(p) and data['implementation']==digest(Path(__file__))
            and data['features']==digest(OUT/'cpu_four_features.npz'), 'Changed repeat experiment inputs')
    for path,sha in read(p)['plan']['sources'].items():
        require(digest(ROOT/path)==sha,'Changed registered source '+path)
    original,ids,bank,real=inputs()
    held_ids,held=common_text(ids)
    require(read(p)['plan']['first_four']==ids[:4] and data['held_text_sha256']==array_hash(held)
            and data['held_ids_sha256']==sha256('\n'.join(held_ids).encode()).hexdigest(),'Different split')
    audit={'published':fit_check(original,ids,bank,real)}
    with np.load(OUT/'cpu_four_features.npz',allow_pickle=False) as f:
        require(f['ids'].tolist()==ids[:4] and set(f.files)=={'ids','original','repeat'},'Different four native examples')
        for name,arm in data['fits'].items():
            x=f[name]
            require([array_hash(v) for v in x]==[r['feature_sha256'] for r in data['physical']['arm_rows'][name]],
                    'Changed re-extracted image features')
            unit=np.vstack([x,bank['unit'][4:]])
            require(array_hash(unit[:4])==data['bank_identity'][name]['four_unit'] and
                    array_hash(unit[4:])==data['bank_identity'][name]['unit_remainder'],'Different bank overlay')
            audit[name]=fit_check(arm,ids,{**bank,'unit':unit},real)
    rep=compare(data['fits'],held)
    require(rep==data['comparison'],'Route or label comparison changed')
    result=dict(result=digest(OUT/'result.json'),checks=audit,held_text_count=len(held_ids),
                independent_svd_scorer=digest(Path(__file__).with_name('flux_schnell_prompt_verify.py')))
    store_result(OUT/'verification.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('measure','verify'))
    stage=cli.parse_args().stage
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if stage=='measure':
        run()
    else:
        verify()
