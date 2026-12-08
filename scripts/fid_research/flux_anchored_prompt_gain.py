"""Learn native schnell routing from FID changes when one generated image joins 4,000 background images."""
import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from audit_next_round_data import lexical
from fid_append_one import AppendOneFID
import flux_context_gain as ctx
from flux_context_evaluate import paired_panels
import flux_gain_permutation_fid as previous
from sana_mjhq_channel_optimizer import save_bank
from verify_deployment_table import gaussian_fid
from verify_flux_prompt_gain import digest, read, require

ROOT = ctx.ROOT
OUT = ROOT/'results/flux/anchored_prompt_gain_fid_v1'
REPEAT = ROOT/'results/flux/repeated_prompt_gain_fid_v1'
SOURCE = ROOT/'results/reports/historical5000_fid_sensitivity/flux_custom_svd_iter_r32.json'
HISTORY = ROOT/'artifacts/data/test5000.json'
HIST_MODEL = ROOT/'results/flux/test5000/custom_svd_iter_r32'
SEARCH_CFG = ROOT/'results/flux/search1024/custom_svd_iter_r32/config.json'
EXCLUDED = [ctx.TRAIN,ctx.PANELS['schnell'],ctx.PANELS['dev'],ROOT/'results/fid_protocol/verification2000.json',
            ROOT/'results/fid_protocol/final5000.json',ctx.REAL.parent/'manifest.json']


def filemap(paths):
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def register():
    proto = OUT/'protocol.json'
    if proto.is_file():
        registered = read(proto)
        require(all(digest(ROOT/p)==h for p,h in registered['files'].items()), 'Changed anchored study')
        return
    require(not (REPEAT/'holdout_generation.json').exists() and not (OUT/'selection.json').exists(),
            'Register before the independent native schnell evaluation')
    hist = read(HISTORY)
    meta = read(SOURCE)
    path = ROOT/meta['cache']
    old,new = read(HIST_MODEL/'config.json'),read(SEARCH_CFG)
    physical = ['model','denoising_steps','resolution','execution_kind','state_fingerprint','encoder_provenance',
                'native_checkpoint_sha256','runtime_sha256']
    require(all(old[k]==new[k] for k in physical) and old['denoising_steps']==4 and old['resolution']==1024
            and meta['sha256']==digest(path) and digest(HIST_MODEL/'config.json')==meta['source']['config_sha256'],
            'Historical background is from a different physical generator')
    excluded = [r for p in EXCLUDED for r in read(p)]
    hash_cache = {}
    def jpeg(row):
        filename = row['reference_image']
        if filename not in hash_cache:
            hash_cache[filename] = digest(Path(filename))
        return hash_cache[filename]
    ids, prompts, jpegs = {r['id'] for r in excluded},{lexical(r['prompt']) for r in excluded},{jpeg(r) for r in excluded}
    ranked = sorted(range(len(hist)),key=lambda i:sha256(('schnell-anchored-fid-v1/'+hist[i]['id']).encode()).digest())
    counts, chosen = Counter(), []
    for i in ranked:
        row = hist[i]
        text, cat, rid = lexical(row['prompt']),row['category'],row['id']
        if counts[cat]<400 and rid not in ids and text not in prompts and jpeg(row) not in jpegs:
            counts[cat]+=1
            chosen.append(i)
            ids.add(rid)
            prompts.add(text)
            jpegs.add(jpeg(row))
    require(len(chosen)==4000 and sorted(counts.values())==[400]*10, 'Short historical panel')
    with np.load(ctx.REAL,allow_pickle=False) as f:
        reference_info = json.loads(str(f['provenance'].item()))
    with np.load(path,allow_pickle=False) as f:
        provenance = json.loads(f['provenance'].item())
        require(f['ids'].tolist()==[r['id'] for r in hist] and provenance['manifest_sha256']==digest(HISTORY)
                and provenance['config_sha256']==digest(HIST_MODEL/'config.json') and
                provenance['weights_sha256']==reference_info['weights_sha256'] and
                provenance['evaluation_source_sha256']==reference_info['evaluation_source_sha256'] and
                provenance['device']==reference_info['device']=='cpu' and provenance['batch_size']==8, 'Mismatched background extraction')
        images = [HIST_MODEL/'images'/(hist[i]['filename']+'.png') for i in chosen]
        require(all(digest(p)==provenance['image_hashes'][i] for p,i in zip(images,chosen,strict=True)),
                'An original native PNG does not match')
        features = f['features'][chosen]
    require(features.shape==(4000,2048) and features.dtype==np.float32, 'Invalid background features')
    save_bank(OUT/'background.npz',ids=np.array([hist[i]['id'] for i in chosen]),features=features)
    ctx.save(OUT/'background.json',dict(source_archive=meta['cache'],source_sha256=meta['sha256'],
             provenance=provenance['weights_sha256'],config=digest(HIST_MODEL/'config.json'),categories=dict(counts),
             rows=[dict(id=hist[i]['id'],source_row=i,reference_sha256=jpeg(hist[i]),image_sha256=provenance['image_hashes'][i])
                   for i in chosen]))
    files = [Path(__file__).resolve(),Path(__file__).with_name('fid_append_one.py'),OUT/'design.md',OUT/'background.npz',
             OUT/'background.json',ctx.REAL,SOURCE,HISTORY,ctx.OUT/'selection.json',ctx.OUT/'schnell_train_projected.npz',
             ctx.OUT/'portable_schnell_train.json',ctx.DONOR['schnell']/'train_sources.json',
             ctx.DONOR['schnell']/'train_features.npz',REPEAT/'protocol.json',*EXCLUDED]
    ctx.timestamp(proto,'registered_utc',dict(files=filemap(files),background=4000,real=2500))


def train():
    register()
    ids, images = previous.input_bank('schnell','train')
    x = previous.text_matrix('schnell','train',ids,images)
    with np.load(OUT/'background.npz',allow_pickle=False) as f:
        anchor = f['features']
    with np.load(ctx.REAL,allow_pickle=False) as f:
        real = f['features']
    operator = AppendOneFID(anchor,real)
    scores = {a:operator.score(images[a]) for a in ('unit','challenger')}
    stable = {a:operator.score(images[a],quadrature_step=.125) for a in scores}
    qerr = max(np.max(abs(scores[a]-stable[a])) for a in scores)
    require(qerr<1e-8, 'Quadrature refinement changes FID')
    labels = (len(anchor)+1)*(scores['challenger']-scores['unit'])
    checks = [dict(arm=a,index=i,direct=gaussian_fid(np.vstack((anchor,images[a][i])),real),
                   update=float(scores[a][i])) for a in scores for i in (0,63,127)]
    require(all(abs(c['direct']-c['update'])<1e-7 for c in checks),'Rank-one and independent full FID differ')
    old = read(ctx.OUT/'selection.json')['models']['schnell']['fit']
    folds = ctx.policy.folds(ids)
    require(folds.tolist()==old['folds'],'Different folds')
    oof = np.empty(len(ids))
    for i in range(4):
        train,valid = folds!=i,folds==i
        # Each training label was measured against the same disjoint, fixed background.
        oof[valid] = ctx.policy.response(x[valid],ctx.policy.fit_linear(x[train],labels[train]))
    mask, prior = oof<0,np.asarray(old['oof_predicted_cost'])<0
    banks = {a:images[a] for a in scores}
    banks.update(adaptive=np.where(mask[:,None],images['challenger'],images['unit']),
                 endpoint_rule=np.where(prior[:,None],images['challenger'],images['unit']))
    anchored = {a:gaussian_fid(np.vstack((anchor,v)),real) for a,v in banks.items()}
    ordinary = {a:gaussian_fid(v,real) for a,v in banks.items()}
    require(abs(ordinary['endpoint_rule']-old['oof_scores']['adaptive'])<1e-7,
            'Previous route no longer reproduces')
    winner = min(('unit','challenger','adaptive'),key=anchored.get)
    model = ctx.policy.fit_linear(x,labels)
    w,b,info = ctx.read_weights('schnell',full=False)
    require(info==read(ctx.OUT/'selection.json')['models']['schnell']['checkpoint'],'Wrong context projection')
    result = dict(protocol=digest(OUT/'protocol.json'),ids=ids,appended_scores={a:v.tolist() for a,v in scores.items()},
                  labels=labels.tolist(),checks=checks,quadrature_error=float(qerr),folds=folds.tolist(),oof=oof.tolist(),
                  prior_oof=old['oof_predicted_cost'],oof_changes=int(np.sum(mask!=prior)),oof_high=int(mask.sum()),
                  cost_corr=float(spearmanr(labels,old['symmetrized_cost']).statistic),
                  cost_sign_changes=int(np.sum((labels<0)!=(np.asarray(old['symmetrized_cost'])<0))),
                  scores_4128=anchored,ordinary_scores_128=ordinary,winner=winner,head=model,
                  folded=ctx.fold_model(w.double().numpy(),b.double().numpy(),model))
    ctx.save(OUT/'selection.json',result)


def evaluate(stage):
    register()
    fit=read(OUT/'selection.json')
    require(fit['protocol']==digest(OUT/'protocol.json'),'Changed selection')
    if stage=='historical':
        ids,images=previous.input_bank('schnell','holdout')
        x=previous.text_matrix('schnell','holdout',ids,images)
        original=read(ctx.OUT/'routes_schnell.json')['adaptive']
        source_file=ctx.DONOR['schnell']/'holdout_sources.json'
    else:
        import flux_schnell_repeat_fid as repeat
        rows,images=repeat.generate('holdout',False)
        ids=[r['id'] for r in rows]
        prior_route=read(REPEAT/'holdout_routes.json')
        selection=read(ctx.OUT/'selection.json')['models']['schnell']
        w,b,info=ctx.read_weights('schnell',full=False)
        require(info==selection['checkpoint'],'Wrong live projection')
        x,h,_,proof=ctx.gather('schnell',rows,w,b,info)
        require(prior_route['conditions']==proof and ids==prior_route['ids'],'Different input on shared extra128')
        ctx.check_fold(x,h,fit['head'],fit['folded'])
        original=prior_route['decisions']['prior_adaptive']
        source_file=REPEAT/'holdout_generation.json'
    require(set(ids).isdisjoint(fit['ids']),'Training overlap')
    predicted=ctx.policy.response(x,fit['folded'])
    high=predicted<0
    chosen=high if fit['winner']=='adaptive' else np.full(len(high),fit['winner']=='challenger')
    arms={a:images[a] for a in ('unit','challenger','official') if a in images}
    for a,mask in [('adaptive',high),('selected',chosen),('endpoint_rule',np.asarray(original))]:
        arms[a]=np.where(mask[:,None],images['challenger'],images['unit'])
    stats=paired_panels(arms,images['reference'],20261206 if stage=='historical' else 20261208)
    ctx.save(OUT/(stage+'.json'),dict(selection=digest(OUT/'selection.json'),source=digest(source_file),ids=ids,
             high=high.tolist(),prediction=predicted.tolist(),winner=fit['winner'],selected=chosen.tolist(),
             adaptive_changes=int(np.sum(high!=np.asarray(original))),statistics=stats))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('register','train','historical','prospective'))
    stage=cli.parse_args().stage
    if stage=='register':
        register()
    elif stage=='train':
        train()
    else:
        evaluate(stage)
